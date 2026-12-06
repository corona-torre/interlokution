"""Loading order for the natural voice (Qwen3-TTS service).

The avatar checks for ~5.6 GB of free GPU memory before it loads, so the voice model (~2.8 GB) is
only loaded once the avatar is up (or cannot load). Used by the lobby preload and by a call whose
voice service is still empty.
"""
from __future__ import annotations

import asyncio
import json
import urllib.request

from loguru import logger

from app import config

_task: asyncio.Task | None = None


def _get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=3) as r:
        return json.loads(r.read())


def _post(url: str) -> None:
    req = urllib.request.Request(url, data=b"{}", headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=10).read()


async def _warm() -> None:
    if config.AVATAR_URL:
        health = config.AVATAR_URL.replace("ws://", "http://").rsplit("/ws", 1)[0] + "/health"
        for _ in range(180):  # up to ~6 min (a cold avatar takes ~1.5 min)
            try:
                if (await asyncio.to_thread(_get, health)).get("state") in ("ready", "no_vram", "error"):
                    break
            except Exception:
                pass
            await asyncio.sleep(2)
    try:
        await asyncio.to_thread(_post, config.TTS_URL.rstrip("/") + "/preload")
        logger.info("Natural voice: loading")
    except Exception as e:
        logger.warning(f"Natural voice preload failed: {e}")


def release_voice() -> None:
    """The fast voice was chosen: free the voice model's GPU memory (the avatar needs the margin)."""
    global _task
    if not config.TTS_URL:
        return
    if _task and not _task.done():
        _task.cancel()
    _task = None

    async def _go() -> None:
        try:
            await asyncio.to_thread(_post, config.TTS_URL.rstrip("/") + "/unload")
        except Exception:
            pass  # already unloaded / restarting

    asyncio.get_running_loop().create_task(_go())


def warm_voice() -> None:
    """Start (once) loading the voice model after the avatar."""
    global _task
    if config.TTS_URL and (_task is None or _task.done()):
        _task = asyncio.get_running_loop().create_task(_warm())
