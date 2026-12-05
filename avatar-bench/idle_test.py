import asyncio, json, struct, sys, websockets, io
from PIL import Image
async def main(anchor):
    async with websockets.connect("ws://avatar:7880/ws", max_size=2**25) as ws:
        await ws.send(json.dumps({"type": "start", "image": "/data/faces/entrevistadora-ti/mariana.png", "anchor": anchor}))
        await ws.recv(); shots, n = [], 0
        while n < 60:
            m = await ws.recv(); hl = struct.unpack("<I", m[:4])[0]; h = json.loads(m[4:4+hl]); n += 1
            if n in (1, 20, 40, 60):
                off = 4 + hl + h["audio_len"]; shots.append(Image.open(io.BytesIO(m[off:off+h["frame_lens"][0]])))
    g = Image.new("RGB", (1024, 1024))
    for i, im in enumerate(shots): g.paste(im, ((i % 2)*512, (i//2)*512))
    g.resize((768, 768)).save(f"/data/_idle_{anchor}.png")
asyncio.run(main(float(sys.argv[1])))
