"""Face forge: generates photorealistic, fictional avatar portraits with FLUX.1-schnell.

Runs offline (never during a call). To fit the 12 GB GPU next to the call stack it:
1. asks Ollama to unload the LLM (frees ~4 GB of VRAM),
2. encodes the prompt with the text encoders on the CPU, then frees them,
3. runs the GGUF-quantised transformer + VAE on the GPU (4 steps),
4. frees everything and reloads the LLM.

Faces are always generated from a text description: never from a photo of a real person.
"""

from __future__ import annotations

import gc
import json
import os
import threading
import time
import urllib.request
import uuid
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from loguru import logger
from pydantic import BaseModel

DATA = Path(os.environ.get("DATA_DIR", "/data"))
FACES = DATA / "faces"
HF_TOKEN = os.environ.get("HF_TOKEN") or None
LLM_URL = os.environ.get("LLM_NATIVE_URL", "http://llm:11434")
LLM_MODEL = os.environ.get("LLM_MODEL", "qwen3:4b-instruct")
BASE_REPO = "black-forest-labs/FLUX.1-schnell"
# Two transformers share the same text encoders and VAE (taken from the schnell repo):
#  - krea:    FLUX.1 Krea [dev], tuned against the plastic "AI look" (non-commercial license)
#  - schnell: FLUX.1 schnell, fast but smooth "video game" skin (Apache-2.0)
ENGINES = {
    "krea": {
        "gguf": "https://huggingface.co/QuantStack/FLUX.1-Krea-dev-GGUF/blob/main/flux1-krea-dev-Q4_K_S.gguf",
        "guidance_embeds": True, "steps": 28, "guidance": 4.0,
    },
    "schnell": {
        "gguf": "https://huggingface.co/city96/FLUX.1-schnell-gguf/blob/main/flux1-schnell-Q4_K_S.gguf",
        "guidance_embeds": False, "steps": 4, "guidance": 0.0,
    },
}
DEFAULT_ENGINE = os.environ.get("FORGE_ENGINE", "krea")
WIDTH, HEIGHT = 768, 1024

app = FastAPI(title="Face forge")
_jobs: dict[str, dict] = {}
_lock = threading.Lock()  # one generation at a time


class ForgeRequest(BaseModel):
    profile_id: str
    prompt_en: str  # already translated/composed by the runtime
    n: int = 4
    seed: int | None = None
    engine: str | None = None  # "krea" | "schnell"


def _ollama(body: dict, path: str = "/api/generate", timeout: int = 300) -> dict:
    req = urllib.request.Request(
        f"{LLM_URL}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode().splitlines()[-1] or "{}")


def _set(job: str, **kw) -> None:
    _jobs[job].update(kw)
    logger.info(f"job {job}: {kw}")


def _transformer_config(guidance_embeds: bool) -> str:
    """Local copy of the FLUX transformer config with the right guidance flag (dev vs schnell)."""
    from huggingface_hub import hf_hub_download

    src = hf_hub_download(BASE_REPO, "transformer/config.json", token=HF_TOKEN)
    cfg = json.loads(Path(src).read_text())
    cfg["guidance_embeds"] = guidance_embeds
    out = DATA / "forge-config" / ("dev" if guidance_embeds else "schnell") / "transformer"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg))
    return str(out.parent)


def _generate(job: str, req: ForgeRequest) -> None:
    from diffusers import FluxPipeline, FluxTransformer2DModel, GGUFQuantizationConfig
    from transformers import BitsAndBytesConfig, T5EncoderModel

    eng = ENGINES.get(req.engine or DEFAULT_ENGINE, ENGINES[DEFAULT_ENGINE])

    with _lock:
        t0 = time.time()
        try:
            _set(job, status="running", step="liberando VRAM (descargando el LLM)")
            try:
                _ollama({"model": LLM_MODEL, "keep_alive": 0})
            except Exception as e:
                logger.warning(f"could not unload LLM: {e}")

            _set(job, step="codificando la descripción")
            # T5-XXL in 8 bits on the GPU (~5 GB): seconds instead of minutes on the CPU.
            t5 = T5EncoderModel.from_pretrained(
                BASE_REPO, subfolder="text_encoder_2", token=HF_TOKEN,
                quantization_config=BitsAndBytesConfig(load_in_8bit=True), torch_dtype=torch.float16,
            )
            text_pipe = FluxPipeline.from_pretrained(
                BASE_REPO, transformer=None, vae=None, text_encoder_2=t5, torch_dtype=torch.bfloat16, token=HF_TOKEN
            )
            text_pipe.text_encoder.to("cuda")
            with torch.no_grad():
                prompt_embeds, pooled, _ = text_pipe.encode_prompt(
                    prompt=req.prompt_en, prompt_2=None, device="cuda", max_sequence_length=256
                )
            prompt_embeds, pooled = prompt_embeds.to(torch.bfloat16), pooled.to(torch.bfloat16)
            del text_pipe, t5
            gc.collect()
            torch.cuda.empty_cache()

            _set(job, step="cargando el generador de imágenes (GPU)")
            transformer = FluxTransformer2DModel.from_single_file(
                eng["gguf"],
                quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
                torch_dtype=torch.bfloat16,
                config=_transformer_config(eng["guidance_embeds"]),
                subfolder="transformer",
                token=HF_TOKEN,
            )
            pipe = FluxPipeline.from_pretrained(
                BASE_REPO,
                transformer=transformer,
                text_encoder=None,
                text_encoder_2=None,
                tokenizer=None,
                tokenizer_2=None,
                torch_dtype=torch.bfloat16,
                token=HF_TOKEN,
            ).to("cuda")

            out_dir = FACES / req.profile_id
            out_dir.mkdir(parents=True, exist_ok=True)
            seed = req.seed if req.seed is not None else int(time.time()) % 1_000_000
            files = []
            for i in range(max(1, min(req.n, 4))):
                _set(job, step=f"generando cara {i + 1} de {req.n}")
                gen = torch.Generator("cuda").manual_seed(seed + i)
                with torch.no_grad():
                    img = pipe(
                        prompt_embeds=prompt_embeds.to("cuda"),
                        pooled_prompt_embeds=pooled.to("cuda"),
                        num_inference_steps=eng["steps"],
                        guidance_scale=eng["guidance"],
                        width=WIDTH,
                        height=HEIGHT,
                        generator=gen,
                    ).images[0]
                name = f"{time.strftime('%Y%m%d-%H%M%S')}-{seed + i}.png"
                img.save(out_dir / name)
                files.append(f"{req.profile_id}/{name}")
            vram_peak = torch.cuda.max_memory_allocated() // 2**20
            del pipe, transformer
            gc.collect()
            torch.cuda.empty_cache()
            _set(job, status="done", step="listo", files=files, seconds=round(time.time() - t0, 1),
                 vram_peak_mib=int(vram_peak))
        except Exception as e:
            logger.exception("forge failed")
            _set(job, status="failed", step="error", error=f"{type(e).__name__}: {e}"[:500])
        finally:
            gc.collect()
            torch.cuda.empty_cache()
            # The LLM is not reloaded here: calls load it on demand (GPU stays free meanwhile).


@app.get("/health")
def health():
    return {"status": "ok", "busy": _lock.locked()}


@app.post("/jobs")
def create_job(req: ForgeRequest):
    if not req.prompt_en.strip():
        raise HTTPException(400, "empty prompt")
    job = uuid.uuid4().hex[:12]
    _jobs[job] = {"id": job, "status": "queued", "step": "en cola", "profile_id": req.profile_id}
    threading.Thread(target=_generate, args=(job, req), daemon=True).start()
    return _jobs[job]


@app.get("/jobs/{job}")
def get_job(job: str):
    if job not in _jobs:
        raise HTTPException(404, "job not found")
    return _jobs[job]
