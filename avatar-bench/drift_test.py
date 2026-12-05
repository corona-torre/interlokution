import asyncio, json, struct, wave, websockets, numpy as np, io
from PIL import Image
async def main():
    w = wave.open("/data/_test_es.wav"); sr = w.getframerate(); a = np.frombuffer(w.readframes(w.getnframes()), np.int16)
    if sr != 16000: a = np.interp(np.arange(0, len(a), sr/16000), np.arange(len(a)), a).astype(np.int16)
    a = np.concatenate([a, a, a])  # ~30 s of speech
    async with websockets.connect("ws://avatar:7880/ws", max_size=2**25) as ws:
        await ws.send(json.dumps({"type": "start", "image": "/data/faces/entrevistadora-ti/mariana.png", "anchor": float(__import__("sys").argv[1])}))
        await ws.recv(); await ws.send(a.tobytes())
        shots, voice = [], 0
        while voice < 31:
            m = await ws.recv(); hl = struct.unpack("<I", m[:4])[0]; h = json.loads(m[4:4+hl])
            if not h["voice"]: continue
            voice += 1
            if voice in (1, 10, 20, 31):
                off = 4 + hl + h["audio_len"]
                shots.append(Image.open(io.BytesIO(m[off:off+h["frame_lens"][0]])))
    g = Image.new("RGB", (1024, 1024))
    for i, im in enumerate(shots): g.paste(im, ((i % 2) * 512, (i // 2) * 512))
    g.resize((768, 768)).save("/data/_drift_" + __import__("sys").argv[1] + ".png"); print("saved")
asyncio.run(main())
