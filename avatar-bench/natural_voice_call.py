"""End-to-end call test with the natural voice (run inside the runtime container).

  cp avatar-bench/natural_voice_call.py data/ && \
  docker compose exec runtime python /data/natural_voice_call.py coach-social

A "user" voice (another designed voice) asks a question 22 s into the call; the script answers the
ringing like the page does and reports when the avatar's speech starts and how many video frames
arrived. Check `docker compose logs runtime tts` for the transcripts and per-sentence timings.
"""
import asyncio
import json
import sys
import time
import urllib.request
import uuid

import aiohttp
import numpy as np
import soundfile as sf
from aiortc import RTCPeerConnection, RTCSessionDescription
from aiortc.contrib.media import MediaPlayer
from aiortc.mediastreams import VideoStreamTrack

PROFILE = sys.argv[1] if len(sys.argv) > 1 else "coach-social"
USER_VOICE = sys.argv[2] if len(sys.argv) > 2 else "profesor-fiscal"
QUESTION = "Hola Ernesto. Me cuesta mucho platicar con desconocidos, por ejemplo en la frutería. ¿Cómo empiezo?"
CLIP = "/data/_user_question.wav"


def make_user_clip() -> None:
    req = urllib.request.Request("http://tts:7890/speak", json.dumps({"voice": USER_VOICE, "lang": "es", "text": QUESTION}).encode(),
                                 {"Content-Type": "application/json"})
    r = urllib.request.urlopen(req, timeout=120)
    sr = int(r.headers["X-Sample-Rate"])
    pcm = np.frombuffer(r.read(), np.int16)
    silence = lambda s: np.zeros(int(sr * s), np.int16)  # noqa: E731
    sf.write(CLIP, np.concatenate([silence(22), pcm, silence(50)]), sr)


async def main() -> None:
    make_user_clip()
    pc = RTCPeerConnection()
    pc.addTrack(MediaPlayer(CLIP).audio)
    pc.addTrack(VideoStreamTrack())
    dc = pc.createDataChannel("chat", ordered=True)
    video, loud, t0 = [0], [], time.time()

    def send(t, d):
        dc.send(json.dumps({"label": "rtvi-ai", "type": t, "id": uuid.uuid4().hex[:8], "data": d}))

    @dc.on("open")
    def _open():
        send("client-ready", {"version": "1.0.0", "about": {"library": "test"}})

    @dc.on("message")
    def _msg(m):
        d = json.loads(m)
        if d.get("type") == "server-message" and (d.get("data") or {}).get("type") == "speech_ready":
            send("client-message", {"t": "call_answered", "d": {}})

    async def eat(track):
        while True:
            try:
                fr = await track.recv()
            except Exception:
                return
            if track.kind == "video":
                video[0] += 1
            elif np.abs(fr.to_ndarray()).max() > 300:
                loud.append(round(time.time() - t0, 1))

    pc.on("track", lambda t: asyncio.ensure_future(eat(t)))
    await pc.setLocalDescription(await pc.createOffer())
    async with aiohttp.ClientSession() as s:
        r = await s.post("http://localhost:7860/api/offer", json={"sdp": pc.localDescription.sdp, "type": "offer",
                         "requestData": {"profile": PROFILE, "memory": "fresh"}})
        ans = await r.json()
    await pc.setRemoteDescription(RTCSessionDescription(sdp=ans["sdp"], type=ans["type"]))
    await asyncio.sleep(80)
    starts = [x for i, x in enumerate(loud) if i == 0 or x - loud[i - 1] > 1.0]
    print(f"video frames {video[0]} | avatar speech starts at {starts} s (user asks at 22 s)")
    await pc.close()


asyncio.run(main())
