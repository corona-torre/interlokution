"""Runtime configuration read from environment variables."""

import os
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


PROFILES_DIR = Path(_env("PROFILES_DIR", "/profiles"))
USER_TZ = _env("USER_TZ", "America/Monterrey")
DATA_DIR = Path(_env("DATA_DIR", "/data"))  # memory database
MODELS_DIR = Path(_env("MODELS_DIR", "/models"))

LLM_BASE_URL = _env("LLM_BASE_URL", "http://llm:11434/v1")
LLM_MODEL = _env("LLM_MODEL", "qwen3:4b-instruct")

WHISPER_MODEL = _env("WHISPER_MODEL", "deepdml/faster-whisper-large-v3-turbo-ct2")
WHISPER_DEVICE = _env("WHISPER_DEVICE", "cuda")
WHISPER_COMPUTE = _env("WHISPER_COMPUTE", "int8_float16")

# ICE: "turn" relays media through the local coturn container (reliable with
# Docker Desktop on Windows); "direct" uses host candidates only.
ICE_MODE = _env("ICE_MODE", "turn")
TURN_USER = _env("TURN_USER", "avatar")
TURN_PASS = _env("TURN_PASS", "avatar-local")
# How the browser reaches coturn (published port on the host).
TURN_URL_BROWSER = _env("TURN_URL_BROWSER", "turn:localhost:3478?transport=udp")
# How this container reaches coturn on the compose network.
TURN_URL_SERVER = _env("TURN_URL_SERVER", "turn:turn:3478?transport=udp")

KOKORO_DIR = MODELS_DIR / "kokoro"
PIPER_DIR = MODELS_DIR / "piper"

# Live avatar service (FlashHead). Empty = voice-only calls.
AVATAR_URL = _env("AVATAR_URL", "ws://avatar:7880/ws")
TTS_URL = _env("TTS_URL", "")  # natural voice service (Qwen3-TTS), e.g. http://tts:7890
