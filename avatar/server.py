"""Live avatar service: SoulX-FlashHead Lite as a real-time 25 fps talking-head stream.

Protocol (one WebSocket per call, path /ws):
  client -> server  text   {"type": "start", "image": "/data/faces/<profile>/<file>.png"}   (first message)
  client -> server  bytes  speech audio, PCM16 mono 16 kHz, any size
  client -> server  text   {"type": "flush", "epoch": N}   (user interrupted: drop queued speech)
  server -> client  text   {"type": "ready"}               (image prepared, chunks follow)
  server -> client  bytes  one chunk = 24 frames (0.96 s):
        uint32 LE header length | header JSON | PCM16 audio (only if voice) | JPEG frames back to back
        header = {"seq", "epoch", "voice", "audio_len", "frame_lens": [...], "gen_ms"}

On demand: nothing is loaded at startup (no VRAM used). The first call's connection starts the
load (~1 min, the caller keeps ringing and retries); after the last call ends the model stays
warm for AVATAR_IDLE_UNLOAD_SECS (default 10 min) for quick re-calls, then the process exits so
Docker restarts it empty, which returns all of its GPU and RAM memory.

The server is the clock: it emits one chunk per 0.96 s, generating idle (silent) chunks when no
speech is queued, so the face never freezes. Speech is taken from the queue at the next chunk slot,
so it reaches the screen ~0.5-1.5 s after it arrives; the caller plays each chunk's audio together
with its frames, which keeps lips and voice in sync.
"""

from __future__ import annotations

import asyncio
import json
import os
import struct
import threading
import time
from collections import deque

import cv2
import numpy as np
import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from loguru import logger

import restore
from flash_head.inference import get_audio_embedding, get_base_data, get_infer_params, get_pipeline, run_pipeline

CKPT = os.environ.get("FLASHHEAD_CKPT", "/models/flashhead/SoulX-FlashHead-1_3B")
W2V = os.environ.get("FLASHHEAD_W2V", "/models/flashhead/wav2vec2-base-960h")
MODEL = os.environ.get("FLASHHEAD_MODEL", "lite")
WARMUP_IMAGE = os.environ.get("AVATAR_WARMUP_IMAGE", "/fh/examples/girl.png")
JPEG_QUALITY = int(os.environ.get("AVATAR_JPEG_QUALITY", "92"))
# Each chunk starts from the last frames it generated, so framing drifts (slow zoom-in).
# Pull that starting point a little toward the reference photo after every chunk.
ANCHOR = float(os.environ.get("AVATAR_ANCHOR", "0.15"))
IDLE_UNLOAD_SECS = float(os.environ.get("AVATAR_IDLE_UNLOAD_SECS", "600"))
NEED_VRAM_GB = float(os.environ.get("AVATAR_NEED_VRAM_GB", "5.6"))

app = FastAPI(title="Live avatar (FlashHead)")
_gpu = threading.Lock()  # one generation at a time on the GPU
S: dict = {"pipeline": None, "params": None, "image": None, "ready": False, "busy": False,
           "state": "unloaded", "detail": "", "last_used": time.time()}
_load_lock = threading.Lock()


def _ensure_loading(image: str) -> None:
    """Start loading in the background (once). States: unloaded -> loading -> ready | no_vram | error."""
    with _load_lock:
        if S["state"] in ("loading", "ready"):
            return
        S["state"], S["detail"] = "loading", ""
    threading.Thread(target=_load_safe, args=(image,), daemon=True).start()


def _load_safe(image: str) -> None:
    try:
        free = torch.cuda.mem_get_info()[0] / 2**30
        if free < NEED_VRAM_GB:
            S["state"] = "no_vram"
            S["detail"] = f"solo hay {free:.1f} GB libres en la tarjeta de video; el avatar necesita ~{NEED_VRAM_GB:.0f} GB"
            logger.warning(S["detail"])
            return
        _load(image)
        S["state"] = "ready"
    except Exception as e:
        logger.exception("avatar load failed")
        S["state"], S["detail"] = "error", f"{type(e).__name__}: {e}"[:200]


def _load(image: str = WARMUP_IMAGE) -> None:
    t0 = time.time()
    pipeline = get_pipeline(world_size=1, ckpt_dir=CKPT, model_type=MODEL, wav2vec_dir=W2V)
    p = get_infer_params()
    p["slice_len"] = p["frame_num"] - p["motion_frames_num"]  # 24 new frames per chunk (Lite)
    p["slice_samples"] = p["slice_len"] * p["sample_rate"] // p["tgt_fps"]
    p["cache_samples"] = p["sample_rate"] * p["cached_audio_duration"]
    p["audio_end_idx"] = p["cached_audio_duration"] * p["tgt_fps"]
    p["audio_start_idx"] = p["audio_end_idx"] - p["frame_num"]
    S["pipeline"], S["params"] = pipeline, p
    _prepare(image)
    if restore.STRENGTH > 0:
        try:
            S["restorer"] = restore.Restorer()
        except Exception as e:  # never block the avatar on the restorer
            logger.warning(f"Face restorer disabled: {e}")
    # First chunk triggers torch.compile (~2 min): pay it at startup, not in the first call.
    dq = deque([0.0] * p["cache_samples"], maxlen=p["cache_samples"])
    for i in range(2):
        t = time.time()
        _generate(np.array(dq))
        logger.info(f"warm-up chunk {i}: {time.time() - t:.2f}s")
    if S.get("restorer"):
        S["restorer"].reset()
    torch.cuda.empty_cache()
    S["ready"] = True
    S["last_used"] = time.time()
    logger.info(f"FlashHead {MODEL} ready in {time.time() - t0:.0f}s; chunk = {p['slice_len']} frames")


def _prepare(image: str) -> None:
    if image == S["image"]:
        return
    with _gpu:
        get_base_data(S["pipeline"], cond_image_path_or_dir=image, base_seed=42, use_face_crop=False)
        # Preparing a face peaks memory (VAE encode); give the unused cache back to the GPU so the
        # LLM and Whisper keep their room (the card is shared and close to full during a call).
        torch.cuda.empty_cache()
    S["image"] = image
    logger.info(f"avatar image: {image}")


def _anchor(weight: float) -> None:
    """Blend the motion latents (next chunk's start) toward the reference photo's latents."""
    pl = S["pipeline"]
    m = pl.latent_motion_frames
    ref = pl.ref_img_latent[:, : m.shape[1]].to(m.dtype)
    if weight >= 1:
        pl.latent_motion_frames = ref.clone()
    elif weight > 0:
        m.lerp_(ref, weight)


def _generate(audio_window: np.ndarray) -> list[bytes]:
    """One chunk: audio window (last 8 s) -> 24 JPEG frames."""
    p = S["params"]
    t0 = time.time()
    with _gpu, torch.no_grad():
        emb = get_audio_embedding(S["pipeline"], audio_window, p["audio_start_idx"], p["audio_end_idx"])
        torch.cuda.synchronize(); t1 = time.time()
        video = run_pipeline(S["pipeline"], emb)[p["motion_frames_num"]:]
        _anchor(S.get("anchor", ANCHOR))
        if S.get("restorer"):
            video = S["restorer"](video.float())
        frames = video.clamp(0, 255).to(torch.uint8).cpu().numpy()
    t2 = time.time()
    out = []
    for f in frames:
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(f, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        out.append(buf.tobytes())
    if S.get("restorer"):
        S["restorer"].adapt(time.time() - t0)
    S["timing"] = f"stride {S['restorer'].stride if S.get('restorer') else '-'} / audio {1000*(t1-t0):.0f} / dit+vae {1000*(t2-t1):.0f} / jpeg {1000*(time.time()-t2):.0f} ms"
    return out


@app.on_event("startup")
async def _startup() -> None:
    asyncio.create_task(_idle_unloader())


async def _idle_unloader() -> None:
    """Free the GPU after IDLE_UNLOAD_SECS without calls: exit; Docker restarts us empty."""
    while True:
        await asyncio.sleep(15)
        idle = time.time() - S["last_used"]
        if S["state"] == "ready" and not S["busy"] and idle > IDLE_UNLOAD_SECS:
            logger.info(f"No calls for {idle / 60:.0f} min: unloading the avatar (freeing GPU memory)")
            os._exit(0)


@app.post("/preload")
async def preload(body: dict) -> dict:
    """The call page is open: start loading now (or prepare this face) so the call answers fast.
    Counts as activity, so the avatar stays loaded while someone is choosing whom to call."""
    image = body.get("image") or WARMUP_IMAGE
    S["last_used"] = time.time()
    if S["state"] in ("unloaded", "error"):
        _ensure_loading(image)
    elif S["ready"] and not S["busy"] and image != S["image"]:
        await asyncio.to_thread(_prepare, image)
    return {"state": S["state"], "ready": S["ready"]}


@app.get("/health")
def health():
    return {"ready": S["ready"], "state": S["state"], "detail": S["detail"], "busy": S["busy"],
            "model": MODEL, "image": S["image"]}


@app.websocket("/ws")
async def stream(ws: WebSocket) -> None:
    await ws.accept()
    if not S["ready"]:
        # Load on demand with the caller's face; the caller retries until it is ready.
        try:
            start = json.loads(await asyncio.wait_for(ws.receive_text(), timeout=5))
            _ensure_loading(start.get("image") or WARMUP_IMAGE)
        except Exception:
            _ensure_loading(WARMUP_IMAGE)
        reason = "no_vram: " + S["detail"] if S["state"] == "no_vram" else f"avatar {S['state']}"
        await ws.close(code=1013, reason=reason[:120])
        return
    # One call at a time: a new call takes over (the previous one may not have hung up cleanly).
    old = S.get("ws")
    if old is not None:
        try:
            await old.close(code=1012, reason="replaced by a new call")
        except Exception:
            pass
        for _ in range(100):
            if not S["busy"]:
                break
            await asyncio.sleep(0.05)
    S["busy"], S["ws"] = True, ws
    p = S["params"]
    slice_bytes = p["slice_samples"] * 2
    chunk_s = p["slice_len"] / p["tgt_fps"]
    pending = bytearray()
    # hold: the LLM is writing the reply; idle chunks pause so the GPU is all the LLM's
    # (the caller loops the last idle second meanwhile). Speech arriving ends the hold.
    state = {"epoch": 0, "hold_until": 0.0}
    try:
        start = json.loads(await ws.receive_text())
        state["epoch"] = int(start.get("epoch", 0))
        await asyncio.to_thread(_prepare, start["image"])
        _anchor(1.0)  # every call starts from the clean reference framing
        S["anchor"] = float(start.get("anchor", ANCHOR))
        await ws.send_text(json.dumps({"type": "ready", "fps": p["tgt_fps"], "chunk_frames": p["slice_len"]}))

        async def reader():
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    return
                if msg.get("bytes"):
                    pending.extend(msg["bytes"])
                elif msg.get("text"):
                    d = json.loads(msg["text"])
                    if d.get("type") == "hold":
                        state["hold_until"] = time.monotonic() + float(d.get("secs", 8))
                    elif d.get("type") == "flush":
                        pending.clear()
                        state["epoch"] = int(d.get("epoch", state["epoch"] + 1))

        rtask = asyncio.create_task(reader())
        dq = deque([0.0] * p["cache_samples"], maxlen=p["cache_samples"])
        # play_end = when the client will have shown everything sent so far. Speech is generated
        # as soon as it arrives (back to back); idle chunks only just before play_end, so the face
        # never freezes and idle frames never overlap queued speech.
        play_end, k, last_gen = time.monotonic(), 0, 0.6
        while not rtask.done():
            while not pending and not rtask.done() and (
                time.monotonic() < play_end - last_gen - 0.15 or time.monotonic() < state["hold_until"]
            ):
                await asyncio.sleep(0.01)
            state["hold_until"] = 0.0
            if rtask.done():
                break
            n = min(len(pending), slice_bytes)
            voice = n > 0
            audio = bytes(pending[:n]) + b"\0" * (slice_bytes - n)
            del pending[:n]
            epoch = state["epoch"]
            dq.extend((np.frombuffer(audio, np.int16).astype(np.float32) / 32768.0).tolist())
            g0 = time.monotonic()
            frames = await asyncio.to_thread(_generate, np.array(dq, dtype=np.float32))
            last_gen = time.monotonic() - g0
            gen_ms = int(last_gen * 1000)
            if epoch != state["epoch"] and voice:
                continue  # interrupted while generating: drop it
            header = json.dumps(
                {"seq": k, "epoch": epoch, "voice": voice, "audio_len": slice_bytes if voice else 0,
                 "frame_lens": [len(f) for f in frames], "gen_ms": gen_ms, "timing": S.get("timing")}
            ).encode()
            await ws.send_bytes(struct.pack("<I", len(header)) + header + (audio if voice else b"") + b"".join(frames))
            play_end = max(play_end, time.monotonic()) + chunk_s
            k += 1
    except WebSocketDisconnect:
        pass
    except Exception:
        logger.exception("avatar stream failed")
    finally:
        S["last_used"] = time.time()
        if S.get("ws") is ws:
            S["busy"], S["ws"] = False, None
        logger.info("avatar stream closed")
