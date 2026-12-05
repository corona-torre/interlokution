"""Ditto benchmark: real-time factor, FPS and VRAM on this GPU.

Runs the offline pipeline (whole clip) and the online pipeline (streaming audio
chunks, like a live call). Real time = 25 FPS = one 5-frame chunk every 200 ms.
"""

from __future__ import annotations

import json
import math
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import torch

CKPT = Path(os.environ.get("DITTO_CKPT", "/models/ditto"))
OUT = Path("/bench/output")
INPUTS = Path("/bench/input")


def vram_used_mib() -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True
    ).stdout
    return int(out.strip().splitlines()[0])


def download() -> None:
    from huggingface_hub import snapshot_download

    if not (CKPT / "ditto_pytorch").exists():
        print("Downloading checkpoints...", flush=True)
        snapshot_download(
            "digital-avatar/ditto-talkinghead",
            local_dir=CKPT,
            allow_patterns=["ditto_cfg/*", "ditto_pytorch/*", "ditto_trt_Ampere_Plus/*"],
        )


def run_offline(cfg: Path, data_root: Path, audio: Path, image: Path, out: Path) -> dict:
    sys.path.insert(0, "/ditto")
    from stream_pipeline_offline import StreamSDK

    t0 = time.time()
    sdk = StreamSDK(str(cfg), str(data_root))
    load_s = time.time() - t0
    base = vram_used_mib()

    sdk.setup(str(image), str(out))
    wav, _ = librosa.load(str(audio), sr=16000)
    n = math.ceil(len(wav) / 16000 * 25)
    sdk.setup_Nd(N_d=n)
    t1 = time.time()
    feat = sdk.wav2feat.wav2feat(wav)
    sdk.audio2motion_queue.put(feat)
    sdk.close()
    gen_s = time.time() - t1
    peak = vram_used_mib()
    return {
        "mode": "offline",
        "frames": n,
        "audio_s": round(len(wav) / 16000, 2),
        "gen_s": round(gen_s, 2),
        "fps": round(n / gen_s, 1),
        "realtime_factor": round((len(wav) / 16000) / gen_s, 2),
        "model_load_s": round(load_s, 1),
        "vram_after_load_mib": base,
        "vram_peak_seen_mib": peak,
    }


def run_online(cfg: Path, data_root: Path, audio: Path, image: Path, out: Path) -> dict:
    sys.path.insert(0, "/ditto")
    from stream_pipeline_online import StreamSDK

    sdk = StreamSDK(str(cfg), str(data_root))
    sdk.setup(str(image), str(out))
    wav, _ = librosa.load(str(audio), sr=16000)
    n = math.ceil(len(wav) / 16000 * 25)
    sdk.setup_Nd(N_d=n)
    chunksize = (3, 5, 2)
    wav = np.concatenate([np.zeros((chunksize[0] * 640,), dtype=np.float32), wav], 0)
    split_len = int(sum(chunksize) * 0.04 * 16000) + 80
    per_chunk = []
    t_start = time.time()
    for i in range(0, len(wav), chunksize[1] * 640):
        chunk = wav[i : i + split_len]
        if len(chunk) < split_len:
            chunk = np.pad(chunk, (0, split_len - len(chunk)))
        t = time.time()
        sdk.run_chunk(chunk, chunksize)
        per_chunk.append(time.time() - t)
    sdk.close()
    total = time.time() - t_start
    return {
        "mode": "online",
        "frames": n,
        "audio_s": round(len(wav) / 16000, 2),
        "total_s": round(total, 2),
        "fps": round(n / total, 1),
        "realtime_factor": round((len(wav) / 16000) / total, 2),
        "chunk_ms_avg": round(1000 * float(np.mean(per_chunk)), 1),
        "chunk_ms_p95": round(1000 * float(np.percentile(per_chunk, 95)), 1),
        "chunk_budget_ms": 200,
        "vram_peak_seen_mib": vram_used_mib(),
    }


def main() -> None:
    download()
    OUT.mkdir(parents=True, exist_ok=True)
    image = Path(os.environ.get("BENCH_IMAGE", "/ditto/example/image.png"))
    audios = [INPUTS / "es.wav"] if (INPUTS / "es.wav").exists() else [Path("/ditto/example/audio.wav")]
    print(f"GPU: {torch.cuda.get_device_name(0)}; VRAM used before: {vram_used_mib()} MiB", flush=True)

    results = []
    plans = [
        ("pytorch-offline", run_offline, CKPT / "ditto_cfg/v0.4_hubert_cfg_pytorch.pkl", CKPT / "ditto_pytorch"),
        ("trt-online", run_online, CKPT / "ditto_cfg/v0.4_hubert_cfg_trt_online.pkl", CKPT / "ditto_trt_Ampere_Plus"),
        ("trt-offline", run_offline, CKPT / "ditto_cfg/v0.4_hubert_cfg_trt.pkl", CKPT / "ditto_trt_Ampere_Plus"),
    ]
    only = os.environ.get("BENCH_ONLY")
    for name, fn, cfg, root in plans:
        if only and name not in only.split(","):
            continue
        for audio in audios:
            out = OUT / f"ditto-{name}-{audio.stem}.mp4"
            print(f"\n== {name} on {audio.name}", flush=True)
            try:
                r = fn(cfg, root, audio, image, out)
                subprocess.run(
                    ["ffmpeg", "-loglevel", "error", "-y", "-i", str(out), "-i", str(audio), "-map", "0:v",
                     "-map", "1:a", "-c:v", "copy", "-c:a", "aac", str(out.with_name(out.stem + "-av.mp4"))]
                )
                r["name"] = name
                print(json.dumps(r), flush=True)
                results.append(r)
            except Exception as e:  # keep benchmarking the other modes
                print(f"FAILED {name}: {type(e).__name__}: {e}", flush=True)
                results.append({"name": name, "error": f"{type(e).__name__}: {e}"[:400]})
            torch.cuda.empty_cache()
    (OUT / "ditto-results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
