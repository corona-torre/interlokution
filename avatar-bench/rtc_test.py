import asyncio, time, json, numpy as np, aiohttp
from aiortc import RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import AudioStreamTrack, VideoStreamTrack
async def main():
    pc = RTCPeerConnection()
    pc.addTrack(AudioStreamTrack()); pc.addTrack(VideoStreamTrack())  # silent mic + blank cam, like the page
    stats = {"video": 0, "video_changes": 0, "audio_loud": 0, "audio": 0, "first_video": None, "first_voice": None}
    t0 = time.time()
    async def eat(track):
        prev = None
        while True:
            try: fr = await track.recv()
            except Exception: return
            if track.kind == "video":
                a = fr.to_ndarray(format="rgb24"); stats["video"] += 1
                stats["first_video"] = stats["first_video"] or round(time.time()-t0, 1)
                if prev is not None and np.abs(a.astype(int)-prev).mean() > 0.5: stats["video_changes"] += 1
                prev = a.astype(int); stats["size"] = a.shape
            else:
                x = fr.to_ndarray(); stats["audio"] += 1
                if np.abs(x).max() > 500:
                    stats["audio_loud"] += 1; stats["first_voice"] = stats["first_voice"] or round(time.time()-t0, 1)
    @pc.on("track")
    def on_track(t): asyncio.ensure_future(eat(t))
    await pc.setLocalDescription(await pc.createOffer())
    async with aiohttp.ClientSession() as s:
        r = await s.post("http://localhost:7860/api/offer", json={"sdp": pc.localDescription.sdp, "type": "offer",
              "requestData": {"profile": "entrevistadora-ti", "memory": "fresh"}})
        ans = await r.json()
    await pc.setRemoteDescription(RTCSessionDescription(sdp=ans["sdp"], type=ans["type"]))
    for i in range(6):
        await asyncio.sleep(5); print(f"t={5*(i+1)}s", stats, flush=True)
    await pc.close()
asyncio.run(main())
