"""Studio API: create, edit and version avatar profiles; voice catalogue and preview."""

from __future__ import annotations

import asyncio
import re
import io
import time
import wave
from typing import Any

import numpy as np
import yaml
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from app import config
from app.profiles import ProfileError, parse_profile
from app.templates import TEMPLATES
from app.tts_bilingual import get_kokoro, get_piper

router = APIRouter(prefix="/api/studio")

HISTORY_DIR = config.PROFILES_DIR / ".history"

# Kokoro voice ids start with language + gender: a=US English, b=UK English, e=Spanish.
_KOKORO_PREFIX = {"a": ("en", "inglés EE. UU."), "b": ("en", "inglés Reino Unido"), "e": ("es", "español")}
_PIPER_VOICES = [
    {"engine": "piper", "id": "es_MX-claude-high", "lang": "es", "label": "es_MX-claude-high · español de México, hombre"},
    {"engine": "piper", "id": "es_MX-ald-medium", "lang": "es", "label": "es_MX-ald-medium · español de México, hombre"},
]
_SAMPLE = {
    "en": "Hi! This is how I sound. Nice to meet you.",
    "es": "¡Hola! Así suena mi voz. Mucho gusto en conocerte.",
}


def _path(pid: str):
    return config.PROFILES_DIR / f"{pid}.yaml"


def _backup(pid: str) -> None:
    src = _path(pid)
    if src.exists():
        HISTORY_DIR.mkdir(exist_ok=True)
        (HISTORY_DIR / f"{pid}-{time.strftime('%Y%m%d-%H%M%S')}.yaml").write_bytes(src.read_bytes())


@router.get("/templates")
async def templates():
    return TEMPLATES


@router.get("/voices")
async def voices():
    out: dict[str, list[dict[str, str]]] = {"en": [], "es": []}
    for vid in sorted(get_kokoro(config.KOKORO_DIR).voices.keys()):
        lang_info = _KOKORO_PREFIX.get(vid[:1])
        if not lang_info:
            continue
        lang, lang_label = lang_info
        gender = "mujer" if vid[1:2] == "f" else "hombre"
        out[lang].append({"engine": "kokoro", "id": vid, "lang": lang, "label": f"{vid} · {lang_label}, {gender}"})
    for v in _PIPER_VOICES:
        out[v["lang"]].append(v)
    return out


class PreviewRequest(BaseModel):
    engine: str
    id: str
    lang: str  # "en" | "es"
    speed: float = 1.0
    text: str | None = None


def _wav(samples: np.ndarray, rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples.astype(np.int16).tobytes())
    return buf.getvalue()


def _synth(req: PreviewRequest) -> bytes:
    text = (req.text or _SAMPLE.get(req.lang, _SAMPLE["es"]))[:300]
    if req.engine == "kokoro":
        samples, rate = get_kokoro(config.KOKORO_DIR).create(
            text, voice=req.id, lang="en-us" if req.lang == "en" else "es", speed=req.speed
        )
        return _wav(samples * 32767, rate)
    if req.engine == "piper":
        from piper import SynthesisConfig

        voice = get_piper(req.id, config.PIPER_DIR)
        cfg = SynthesisConfig(length_scale=1.0 / max(req.speed, 0.1))
        pcm = b"".join(c.audio_int16_bytes for c in voice.synthesize(text, syn_config=cfg))
        return _wav(np.frombuffer(pcm, dtype=np.int16), voice.config.sample_rate)
    raise HTTPException(400, "engine must be kokoro or piper")


@router.post("/tts-preview")
async def tts_preview(req: PreviewRequest):
    try:
        audio = await asyncio.to_thread(_synth, req)
    except (KeyError, ValueError) as e:
        raise HTTPException(400, f"Voz no disponible: {e}") from e
    return Response(content=audio, media_type="audio/wav")


@router.get("/profiles/{pid}")
async def get_profile(pid: str):
    path = _path(pid)
    if not path.exists():
        raise HTTPException(404, "Perfil no encontrado")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@router.put("/profiles/{pid}")
async def save_profile(pid: str, data: dict[str, Any]):
    data["id"] = pid
    try:
        parse_profile(data, pid)  # same validation the call uses, identity policy included
    except ProfileError as e:
        raise HTTPException(422, str(e)) from e
    _backup(pid)
    text = yaml.safe_dump(data, allow_unicode=True, sort_keys=False, width=100)
    _path(pid).write_text(text, encoding="utf-8")
    return {"status": "saved", "id": pid}


@router.delete("/profiles/{pid}")
async def delete_profile(pid: str):
    path = _path(pid)
    if not path.exists():
        raise HTTPException(404, "Perfil no encontrado")
    _backup(pid)
    path.unlink()
    return {"status": "deleted", "id": pid}


# ---- Face forge (Phase 3) --------------------------------------------------------
# The Studio asks here; the runtime validates the description (no real people),
# turns it into an English photographic prompt and hands it to the forge service.

FORGE_URL = "http://forge:7870"
_GENDER_EN = {"female": "woman", "male": "man", "nonbinary": "person"}


class ForgeStart(BaseModel):
    profile_id: str
    look_prompt: str
    age: int | None = None
    gender: str = "female"
    origin: str = ""


def _http_json(method: str, url: str, body: dict | None = None, timeout: int = 30) -> dict:
    import json as _json
    import urllib.request

    req = urllib.request.Request(
        url,
        data=_json.dumps(body).encode() if body is not None else None,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return _json.loads(r.read())


def _to_english(text: str) -> str:
    """Translate the Spanish look description into a short English description."""
    body = {
        "model": config.LLM_MODEL,
        "temperature": 0.2,
        "max_tokens": 200,
        "messages": [
            {
                "role": "system",
                "content": "Translate the user's description of a person's appearance into concise English "
                "for an image generator. Output only the translated description, no preamble. Do not add "
                "names of real people.",
            },
            {"role": "user", "content": text},
        ],
    }
    out = _http_json("POST", f"{config.LLM_BASE_URL}/chat/completions", body, timeout=120)
    return out["choices"][0]["message"]["content"].strip().replace("\n", " ")


@router.post("/forge")
async def forge_start(req: ForgeStart):
    from app.profiles import check_identity_policy

    look = req.look_prompt.strip()
    if len(look) < 10:
        raise HTTPException(400, "Describe el aspecto con un poco más de detalle.")
    hits = check_identity_policy(look)
    if hits or re.search(r"(?i)\b(parecid[oa]|igual|id[eé]ntic[oa])\s+a\s+[A-ZÁÉÍÓÚÑ]", look):
        raise HTTPException(422, "La cara debe ser inventada: no describas ni compares con personas reales.")
    desc_en = await asyncio.to_thread(_to_english, look)
    who = f"a fictional {req.age}-year-old" if req.age else "a fictional"
    who += f" {_GENDER_EN.get(req.gender, 'person')}"
    if req.origin:
        who += " from Mexico" if "mex" in req.origin.lower() or "," in req.origin else f" from {req.origin}"
    # Realism over beauty, worded only in positive terms: FLUX has no negative prompt, so
    # "no beauty filter" would *add* one. Modern-phone wording (not "ID photo" / "sensor noise",
    # which gave blurry 90s-looking, older faces). The animator keeps the source expression, so the
    # face must be neutral with the mouth closed: a smile here becomes "talking while smiling".
    age_txt = f" who looks exactly {req.age} years old" if req.age else ""
    prompt = (
        f"Sharp, in-focus photo taken with a modern smartphone of {who}{age_txt}. {desc_en}. "
        "Neutral, calm expression, mouth closed and relaxed, relaxed eyelids, eyes looking gently into the camera, "
        "head straight, facing the camera, head and shoulders framing. "
        "Real skin texture with visible pores, light freckles and fine lines, light natural makeup. "
        "Soft natural window light from the side, plain light grey wall behind, true-to-life colors, high resolution."
    )
    try:
        job = await asyncio.to_thread(
            _http_json, "POST", f"{FORGE_URL}/jobs", {"profile_id": req.profile_id, "prompt_en": prompt, "n": 4}
        )
    except Exception as e:
        raise HTTPException(503, f"El servicio de caras no responde: {e}") from e
    return {**job, "prompt_en": prompt}


@router.get("/forge/{job}")
async def forge_status(job: str):
    try:
        return await asyncio.to_thread(_http_json, "GET", f"{FORGE_URL}/jobs/{job}")
    except Exception as e:
        raise HTTPException(404, f"Trabajo no encontrado: {e}") from e


@router.get("/faces/{pid}/{name}")
async def face_image(pid: str, name: str):
    from fastapi.responses import FileResponse

    path = (config.DATA_DIR / "faces" / pid / name).resolve()
    if not str(path).startswith(str((config.DATA_DIR / "faces").resolve())) or not path.exists():
        raise HTTPException(404, "Imagen no encontrada")
    return FileResponse(path, media_type="image/png")


# ---------- natural voices (Qwen3-TTS service) ----------
_VOICE_ID = re.compile(r"^[a-z0-9][a-z0-9-]{1,40}$")


class VoiceDesignRequest(BaseModel):
    profile: str
    description: str
    lang: str = "es"  # language of the reference clip (the voice then speaks es and en)


@router.post("/voice-design")
async def voice_design(req: VoiceDesignRequest):
    """Create the avatar's natural voice from a description (~30 s; loads the 1.7B design model)."""
    if not config.TTS_URL:
        raise HTTPException(400, "El servicio de voz natural no está configurado (TTS_URL).")
    if not _VOICE_ID.match(req.profile):
        raise HTTPException(400, "Guarda primero un identificador válido para el perfil.")
    import aiohttp

    body = {"voice": req.profile, "description": req.description.strip(), "lang": req.lang}
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as s:
            async with s.post(config.TTS_URL.rstrip("/") + "/design", json=body) as r:
                if r.status != 200:
                    raise HTTPException(r.status, (await r.text())[:300])
                return Response(content=await r.read(), media_type="audio/wav")
    except aiohttp.ClientError as e:
        raise HTTPException(503, f"Servicio de voz no disponible: {e}") from e


@router.get("/voices/{vid}.wav")
async def designed_voice_file(vid: str):
    path = config.DATA_DIR / "voices" / f"{vid}.wav"
    if not _VOICE_ID.match(vid) or not path.exists():
        raise HTTPException(404, "Esta voz todavía no se ha creado.")
    return FileResponse(path, media_type="audio/wav")
