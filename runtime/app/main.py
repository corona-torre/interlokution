"""HTTP API: profiles, ICE config and WebRTC signalling for the browser."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

from fastapi import BackgroundTasks, FastAPI, HTTPException
from loguru import logger

from app import video_quality  # noqa: F401  (raises WebRTC video bitrate before any call starts)

from pipecat.transports.smallwebrtc.connection import IceServer, SmallWebRTCConnection
from pipecat.transports.smallwebrtc.request_handler import (
    SmallWebRTCPatchRequest,
    SmallWebRTCRequest,
    SmallWebRTCRequestHandler,
)

from app import config
from app.bot import get_whisper_model, run_bot
from app import memory
from app.profiles import load_all
from app.studio import router as studio_router
from app.natural_voice import release_voice, warm_voice
from app.tts_bilingual import preload as preload_tts

profiles = load_all(config.PROFILES_DIR)


def _server_ice() -> list[IceServer]:
    if config.ICE_MODE != "turn":
        return []
    return [IceServer(urls=config.TURN_URL_SERVER, username=config.TURN_USER, credential=config.TURN_PASS)]


handler = SmallWebRTCRequestHandler(ice_servers=_server_ice())


async def _warm_llm():
    import json
    import urllib.request

    body = {"model": config.LLM_MODEL, "messages": [{"role": "user", "content": "ok"}], "max_tokens": 1}
    req = urllib.request.Request(
        f"{config.LLM_BASE_URL}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        await asyncio.to_thread(urllib.request.urlopen, req, timeout=300)
        logger.info("LLM warmed up")
    except Exception as e:
        logger.warning(f"LLM warm-up failed: {e}")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # On demand: Whisper, the LLM and the avatar load when a call starts (the page keeps ringing
    # meanwhile) and are freed ~10 min after the last call, so the GPU is free for other work.
    # Voices (CPU) are light and preload here.
    await asyncio.to_thread(preload_tts, list(profiles.values()), config.KOKORO_DIR, config.PIPER_DIR)
    asyncio.create_task(memory.consolidate_pending({p.id: p.role for p in profiles.values()}))
    yield
    await handler.close()


app = FastAPI(title="Avatar runtime", lifespan=lifespan)
app.include_router(studio_router)


@app.get("/api/health")
async def health():
    return {"status": "ok", "profiles": len(profiles), "llm": config.LLM_MODEL}


@app.get("/api/profiles")
async def list_profiles():
    global profiles
    profiles = load_all(config.PROFILES_DIR)  # pick up YAML edits without restart
    return [p.summary() for p in profiles.values()]


@app.get("/api/avatar/status")
async def avatar_status():
    """Is the live avatar (FlashHead) loaded? After a PC/Docker start it needs ~1 min to warm up."""
    if not config.AVATAR_URL:
        return {"enabled": False, "ready": False, "state": "off"}
    url = config.AVATAR_URL.replace("ws://", "http://").replace("wss://", "https://").rsplit("/ws", 1)[0] + "/health"

    def fetch():
        import json
        import urllib.request

        with urllib.request.urlopen(url, timeout=2) as r:
            return json.loads(r.read())

    try:
        h = await asyncio.to_thread(fetch)
        # unloaded (loads on the next call) | loading | ready | no_vram | error
        return {"enabled": True, "ready": bool(h.get("ready")), "state": h.get("state", "loading"),
                "detail": h.get("detail", "")}
    except Exception:
        return {"enabled": True, "ready": False, "state": "starting"}  # container not up yet


@app.get("/api/voice/status")
async def voice_status():
    if not config.TTS_URL:
        return {"enabled": False}
    import json
    import urllib.request

    def get():
        with urllib.request.urlopen(config.TTS_URL.rstrip("/") + "/health", timeout=3) as r:
            return json.loads(r.read())

    try:
        h = await asyncio.to_thread(get)
        return {"enabled": True, "ready": bool(h.get("ready")), "state": h.get("state"), "voices": h.get("voices", [])}
    except Exception:
        return {"enabled": True, "ready": False, "state": "starting"}


@app.post("/api/avatar/preload")
async def avatar_preload(body: dict):
    """Lobby opened / contact chosen: warm the avatar up before the user presses "Llamar"."""
    p0 = profiles.get(str(body.get("profile", "")))
    # The fast voice (Kokoro/Piper) is the default; the natural one only loads when chosen.
    if p0 and p0.designed_voice and body.get("voice") == "natural":
        warm_voice()
    elif body.get("voice") == "fast":
        release_voice()
    if not config.AVATAR_URL:
        return {"enabled": False}
    p = profiles.get(str(body.get("profile", "")))
    image = f"{config.DATA_DIR}/faces/{p.face}" if p and p.face else ""
    url = config.AVATAR_URL.replace("ws://", "http://").replace("wss://", "https://").rsplit("/ws", 1)[0] + "/preload"

    def post():
        import json
        import urllib.request

        req = urllib.request.Request(url, data=json.dumps({"image": image}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())

    try:
        return await asyncio.to_thread(post)
    except Exception as e:
        return {"error": str(e)[:200]}


@app.get("/api/ice")
async def ice_config():
    if config.ICE_MODE != "turn":
        return {"iceServers": []}
    return {
        "iceServers": [
            {"urls": config.TURN_URL_BROWSER, "username": config.TURN_USER, "credential": config.TURN_PASS}
        ]
    }


@app.post("/api/offer")
async def offer(body: dict, background_tasks: BackgroundTasks):
    # The JS client sends `requestData` (camelCase); from_dict accepts both.
    request = SmallWebRTCRequest.from_dict(body)
    data = request.request_data or {}
    profile = profiles.get(data.get("profile", ""))
    if request.pc_id is None and profile is None:
        raise HTTPException(status_code=400, detail="Unknown or missing profile")

    async def on_connection(connection: SmallWebRTCConnection):
        background_tasks.add_task(run_bot, connection, profile, data.get("memory") == "fresh",
                                  data.get("voice") != "fast")

    return await handler.handle_web_request(request=request, webrtc_connection_callback=on_connection)


@app.get("/api/memory/{avatar_id}")
async def get_memory(avatar_id: str):
    return {**memory.recall(avatar_id), "episodes_all": memory.list_episodes(avatar_id),
            "facts_archived": memory.list_facts(avatar_id, status="archived")}


@app.delete("/api/memory/{avatar_id}")
async def delete_memory(avatar_id: str):
    return {"deleted_episodes": memory.forget_all(avatar_id)}


@app.delete("/api/memory/{avatar_id}/episodes/{episode_id}")
async def delete_episode(avatar_id: str, episode_id: int):
    if not memory.forget_episode(avatar_id, episode_id):
        raise HTTPException(404, "Episodio no encontrado")
    return {"status": "deleted"}


@app.delete("/api/memory/{avatar_id}/facts/{fact_id}")
async def delete_fact(avatar_id: str, fact_id: int):
    if not memory.forget_fact(avatar_id, fact_id):
        raise HTTPException(404, "Dato no encontrado")
    return {"status": "forgotten"}


@app.patch("/api/memory/{avatar_id}/facts/{fact_id}")
async def edit_fact(avatar_id: str, fact_id: int, body: dict):
    if not memory.update_fact(avatar_id, fact_id, body.get("attribute"), body.get("value"), body.get("sensitive")):
        raise HTTPException(404, "Dato no encontrado")
    return {"status": "updated"}


@app.patch("/api/memory/{avatar_id}/procedures/{proc_id}")
async def edit_procedure(avatar_id: str, proc_id: int, body: dict):
    if not memory.update_procedure(avatar_id, proc_id, content=body.get("content"), progress=body.get("progress")):
        raise HTTPException(404, "No encontrado")
    return {"status": "updated"}


@app.delete("/api/memory/{avatar_id}/procedures/{proc_id}")
async def delete_procedure(avatar_id: str, proc_id: int):
    if not memory.forget_procedure(avatar_id, proc_id):
        raise HTTPException(404, "No encontrado")
    return {"status": "forgotten"}


@app.get("/api/memory/{avatar_id}/export")
async def export_memory(avatar_id: str):
    from fastapi.responses import JSONResponse

    return JSONResponse(memory.export(avatar_id), headers={
        "Content-Disposition": f'attachment; filename="memoria-{avatar_id}.json"'})


@app.post("/api/memory/{avatar_id}/threads/{thread_id}/resolve")
async def resolve_thread(avatar_id: str, thread_id: int):
    if not memory.resolve_thread(avatar_id, thread_id):
        raise HTTPException(404, "Tema no encontrado")
    return {"status": "resolved"}


@app.patch("/api/offer")
async def ice_candidate(request: SmallWebRTCPatchRequest):
    await handler.handle_patch_request(request)
    return {"status": "success"}


logger.info(f"ICE mode: {config.ICE_MODE}; LLM: {config.LLM_MODEL} at {config.LLM_BASE_URL}")
