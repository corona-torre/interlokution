"""Natural voice service for Interlokution: Qwen3-TTS (Alibaba, Apache-2.0).

- Each avatar has a *designed* voice: a ~10 s reference clip created once from a text
  description (VoiceDesign 1.7B) and stored in /data/voices/<id>.wav + <id>.json. No real
  person's voice is cloned.
- In a call the small Base 0.6B model speaks any sentence, in Spanish or English, with that
  voice. fastqwen.py makes it ~3x faster than real time on an RTX 4070.

The model loads on /preload (the call page is open) or on the first /speak, and the process exits
after TTS_IDLE_UNLOAD_SECS without use, freeing the GPU (Docker restarts it empty), like the avatar.

Endpoints: GET /health · POST /preload · POST /speak · POST /design · GET /voices/{id}.wav
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from loguru import logger

VOICES_DIR = Path(os.environ.get("VOICES_DIR", "/data/voices"))
BASE_MODEL = os.environ.get("TTS_MODEL", "Qwen/Qwen3-TTS-12Hz-0.6B-Base")
DESIGN_MODEL = os.environ.get("TTS_DESIGN_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign")
IDLE_UNLOAD_SECS = float(os.environ.get("TTS_IDLE_UNLOAD_SECS", "600"))
MAX_GB = float(os.environ.get("TTS_MAX_GB", "2.6"))
LANGS = {"es": "Spanish", "en": "English"}
_ID = re.compile(r"^[a-z0-9][a-z0-9-]{1,40}$")

# Text read by a new voice when it is designed (it becomes the voice's reference clip).
REF_TEXT = {
    "es": ("Hola, qué gusto saludarte. Mira, hoy vamos a trabajar algo muy práctico: primero te "
           "escucho, luego practicamos juntos, y al final te dejo un reto pequeño para esta semana."),
    "en": ("Hi, it's really nice to see you. So, today we're going to work on something practical: "
           "first I'll listen to you, then we'll practice together, and I'll leave you a small challenge."),
}

app = FastAPI(title="Interlokution natural voice")
S = {"state": "unloaded", "detail": "", "last_used": time.time(), "busy": False}
_model = None
_prompts: dict[str, tuple[float, object]] = {}  # voice id -> (file mtime, clone prompt)
_gpu = threading.Lock()
_load_lock = threading.Lock()


def _local(repo: str) -> str:
    """Local snapshot path (no network round-trips once downloaded)."""
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(repo, local_files_only=True)
    except Exception:
        logger.info(f"Downloading {repo}")
        return snapshot_download(repo)


def _voice_files(vid: str) -> tuple[Path, Path]:
    return VOICES_DIR / f"{vid}.wav", VOICES_DIR / f"{vid}.json"


def _prompt(vid: str):
    wav, meta = _voice_files(vid)
    if not wav.exists():
        raise HTTPException(404, f"voice {vid!r} not designed yet")
    mtime = wav.stat().st_mtime
    cached = _prompts.get(vid)
    if cached and cached[0] == mtime:
        return cached[1]
    info = json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {}
    prompt = _model.create_voice_clone_prompt(ref_audio=str(wav), ref_text=info.get("ref_text") or None,
                                              x_vector_only_mode=not info.get("ref_text"))
    _prompts[vid] = (mtime, prompt)
    return prompt


def _load() -> None:
    global _model
    from fastqwen import accelerate_all, offload_text_embedding
    from qwen_tts import Qwen3TTSModel

    t0 = time.time()
    free = torch.cuda.mem_get_info()[0] / 2**30
    logger.info(f"Loading {BASE_MODEL} ({free:.1f} GB free on the GPU)")
    # Guard rail: never take more than TTS_MAX_GB of the shared card. Past it a sentence fails (the
    # runtime says it with Kokoro) instead of the whole GPU spilling into slow shared memory.
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    torch.cuda.set_per_process_memory_fraction(min(1.0, MAX_GB / total))
    _model = Qwen3TTSModel.from_pretrained(_local(BASE_MODEL), device_map="cuda:0", dtype=torch.bfloat16)
    offload_text_embedding(_model)  # ~600 MB less on the GPU
    accelerate_all(_model)
    voices = sorted(p.stem for p in VOICES_DIR.glob("*.wav"))
    if voices:  # compile the CUDA graphs now, not in the first sentence of a call
        prompt = _prompt(voices[0])
        for text in ("Hola, ¿cómo estás?", "Muy bien, gracias. Empecemos con algo sencillo."):
            _model.generate_voice_clone(text=text, language="Spanish", voice_clone_prompt=prompt)
        for v in voices[1:]:
            _prompt(v)
    torch.cuda.empty_cache()  # give back the warm-up's spare blocks (the GPU is shared)
    logger.info(f"Natural voice ready in {time.time() - t0:.0f}s ({len(voices)} voices)")


def _load_safe() -> None:
    try:
        with _gpu:
            _load()
        S["state"] = "ready"
    except Exception as e:
        logger.exception("TTS load failed")
        S["state"], S["detail"] = "error", str(e)[:200]


def _ensure_loading() -> None:
    with _load_lock:
        if S["state"] in ("loading", "ready"):
            return
        S["state"], S["detail"] = "loading", ""
    threading.Thread(target=_load_safe, daemon=True).start()


@app.on_event("startup")
async def _startup() -> None:
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    asyncio.create_task(_idle_unloader())


async def _idle_unloader() -> None:
    while True:
        await asyncio.sleep(15)
        idle = time.time() - S["last_used"]
        if S["state"] == "ready" and not S["busy"] and idle > IDLE_UNLOAD_SECS:
            logger.info(f"No use for {idle / 60:.0f} min: unloading the voice model (freeing GPU memory)")
            os._exit(0)


@app.get("/health")
async def health() -> dict:
    gpu = {}
    if torch.cuda.is_initialized():
        gpu = {"allocated_mb": torch.cuda.memory_allocated() // 2**20, "reserved_mb": torch.cuda.memory_reserved() // 2**20,
               "peak_mb": torch.cuda.max_memory_allocated() // 2**20}
    return {"state": S["state"], "ready": S["state"] == "ready", "busy": S["busy"], "detail": S["detail"],
            "voices": sorted(p.stem for p in VOICES_DIR.glob("*.wav")), "gpu": gpu}


@app.post("/preload")
async def preload() -> dict:
    S["last_used"] = time.time()
    if S["state"] in ("unloaded", "error"):
        _ensure_loading()
    return {"state": S["state"], "ready": S["state"] == "ready"}


@app.post("/unload")
async def unload() -> dict:
    """The user chose the fast voice: free the GPU now (the process exits; Docker restarts it empty)."""
    if S["busy"] or S["state"] == "unloaded":
        return {"state": S["state"], "unloading": False}
    logger.info("Fast voice chosen: unloading the voice model (freeing GPU memory)")
    asyncio.get_running_loop().call_later(0.3, os._exit, 0)
    return {"state": S["state"], "unloading": True}


def _speak(vid: str, text: str, lang: str) -> tuple[np.ndarray, int]:
    with _gpu:
        S["busy"] = True
        try:
            wavs, sr = _model.generate_voice_clone(text=text, language=LANGS[lang], voice_clone_prompt=_prompt(vid))
            return wavs[0], sr
        finally:
            # Long sentences need more working memory; PyTorch keeps it reserved afterwards. On a
            # full 12 GB card that pushed the LLM into shared memory (a reply took >1 min), so give
            # it back after each sentence (~ms).
            if torch.cuda.memory_reserved() - torch.cuda.memory_allocated() > 200 * 2**20:
                torch.cuda.empty_cache()
            S["busy"] = False
            S["last_used"] = time.time()


@app.post("/speak")
async def speak(body: dict) -> Response:
    """{"voice": id, "text": ..., "lang": "es"|"en"} -> 16-bit mono PCM (X-Sample-Rate header)."""
    S["last_used"] = time.time()
    vid, text, lang = str(body.get("voice", "")), str(body.get("text", "")).strip(), body.get("lang", "es")
    if not _ID.match(vid) or lang not in LANGS or not text:
        raise HTTPException(400, "voice, text and lang (es|en) are required")
    if S["state"] != "ready":
        _ensure_loading()
        raise HTTPException(503, f"voice model {S['state']}")
    t = time.time()
    wav, sr = await asyncio.to_thread(_speak, vid, text, lang)
    dt = time.time() - t
    logger.debug(f"speak {vid}/{lang} {len(text.split())} words: {dt:.2f}s for {len(wav) / sr:.2f}s audio")
    pcm = (np.clip(wav, -1, 1) * 32767).astype(np.int16).tobytes()
    return Response(pcm, media_type="application/octet-stream", headers={"X-Sample-Rate": str(sr)})


def _design(vid: str, description: str, lang: str) -> None:
    """Create (or replace) a voice from its description with the VoiceDesign model."""
    from qwen_tts import Qwen3TTSModel

    with _gpu:
        S["busy"] = True
        try:
            m = Qwen3TTSModel.from_pretrained(_local(DESIGN_MODEL), device_map="cuda:0", dtype=torch.bfloat16)
            wavs, sr = m.generate_voice_design(text=REF_TEXT[lang], language=LANGS[lang], instruct=description)
            del m
            torch.cuda.empty_cache()
            wav, meta = _voice_files(vid)
            sf.write(wav, wavs[0], sr)
            meta.write_text(json.dumps({"description": description, "lang": lang, "ref_text": REF_TEXT[lang]},
                                       ensure_ascii=False, indent=1), encoding="utf-8")
            _prompts.pop(vid, None)
        finally:
            S["busy"] = False
            S["last_used"] = time.time()


@app.post("/design")
async def design(body: dict) -> Response:
    """{"voice": id, "description": "...", "lang": "es"|"en"} -> the new reference clip (wav)."""
    vid, desc, lang = str(body.get("voice", "")), str(body.get("description", "")).strip(), body.get("lang", "es")
    if not _ID.match(vid) or lang not in LANGS or len(desc) < 10:
        raise HTTPException(400, "voice id, a description (10+ chars) and lang (es|en) are required")
    if S["busy"]:
        raise HTTPException(409, "the voice model is busy (a call is speaking); try again in a moment")
    t = time.time()
    await asyncio.to_thread(_design, vid, desc, lang)
    logger.info(f"Designed voice {vid} in {time.time() - t:.0f}s")
    return FileResponse(_voice_files(vid)[0], media_type="audio/wav")


@app.get("/voices/{vid}.wav")
async def voice_file(vid: str):
    wav = _voice_files(vid)[0]
    if not _ID.match(vid) or not wav.exists():
        raise HTTPException(404, "no such voice")
    return FileResponse(wav, media_type="audio/wav")
