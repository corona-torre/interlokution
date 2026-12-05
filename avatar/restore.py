"""Face restoration for the live avatar: GFPGAN v1.4 (Apache-2.0), batched on the GPU.

FlashHead Lite draws the face at ~300 px inside a 512 frame: teeth come out as a white band and the
eyes go soft while talking. GFPGAN restores them. The stock GFPGANer runs per frame on the CPU
(~125 ms/frame), too slow for 25 fps, so here everything stays on the GPU:
  1. 5-point landmarks (RetinaFace) on a few key frames of the chunk, interpolated for the rest;
  2. align each face to the 512 FFHQ template (grid_sample), restore in fp16 batches;
  3. warp back and blend with a soft oval mask, at a partial weight so skin keeps its texture
     (full strength looks like a beauty filter).
"""

from __future__ import annotations

import os
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger

WEIGHTS = os.environ.get("RESTORE_DIR", "/models/gfpgan")
STRENGTH = float(os.environ.get("AVATAR_RESTORE", "0.5"))  # 0 = off, 1 = full GFPGAN
STRIDE = int(os.environ.get("AVATAR_RESTORE_STRIDE", "2"))  # GFPGAN on 1 of every STRIDE frames
KEYS = 3  # landmark detections per chunk (others interpolated)

# FFHQ 5-point template for 512x512 (eyes, nose, mouth corners), as used by GFPGAN/facexlib.
_TEMPLATE = np.array(
    [[192.98138, 239.94708], [318.90277, 240.19366], [256.63416, 314.01935],
     [201.26117, 371.41043], [313.08905, 371.15118]], np.float32,
)


_URLS = {
    "GFPGANv1.4.pth": "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
    "detection_Resnet50_Final.pth": "https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth",
}


def _ensure_weights() -> None:
    import urllib.request

    os.makedirs(WEIGHTS, exist_ok=True)
    for name, url in _URLS.items():
        path = f"{WEIGHTS}/{name}"
        if not os.path.exists(path):
            logger.info(f"downloading {name}")
            urllib.request.urlretrieve(url, path + ".part")
            os.replace(path + ".part", path)


class Restorer:
    def __init__(self, device="cuda"):
        from facexlib.detection import init_detection_model
        _ensure_weights()
        from gfpgan.archs.gfpganv1_clean_arch import GFPGANv1Clean

        t = time.time()
        self.dev = device
        net = GFPGANv1Clean(out_size=512, num_style_feat=512, channel_multiplier=2, decoder_load_path=None,
                            fix_decoder=False, num_mlp=8, input_is_latent=True, different_w=True,
                            narrow=1, sft_half=True)
        sd = torch.load(f"{WEIGHTS}/GFPGANv1.4.pth", map_location="cpu")
        net.load_state_dict(sd.get("params_ema", sd), strict=True)
        # bf16, not fp16: GFPGAN's modulated convs overflow in fp16 (flat brown output).
        self.net = net.eval().to(device, torch.bfloat16)
        self.det = init_detection_model("retinaface_resnet50", half=False, device=device,
                                        model_rootpath=WEIGHTS)
        self.mask = self._oval_mask().to(device)  # (1,1,512,512) in aligned space
        self.prev = None  # smoothed landmarks (EMA across chunks)
        self.stride = STRIDE
        self.ema = None
        logger.info(f"Face restorer ready in {time.time() - t:.1f}s (strength {STRENGTH})")

    @staticmethod
    def _oval_mask() -> torch.Tensor:
        m = np.zeros((512, 512), np.float32)
        cv2.ellipse(m, (256, 282), (172, 196), 0, 0, 360, 1.0, -1)
        m = cv2.GaussianBlur(m, (0, 0), 20)
        r = np.arange(512, dtype=np.float32)
        d = np.minimum(r, 511 - r)
        edge = np.minimum(d[None, :], d[:, None])
        m *= np.clip(edge / 24.0, 0, 1)  # exactly 0 at the crop border: no seam lines
        return torch.from_numpy(m)[None, None]

    def _landmarks(self, frame_rgb: np.ndarray):
        # Half resolution: the face fills most of the frame, and detection gets ~3x cheaper.
        small = cv2.resize(frame_rgb, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        with torch.no_grad():
            faces = self.det.detect_faces(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), 0.6)
        if len(faces) == 0:
            return None
        best = max(faces, key=lambda f: (f[2] - f[0]) * (f[3] - f[1]))
        return np.asarray(best[5:15], np.float32).reshape(5, 2) * 2

    def _grid(self, M: np.ndarray, H: int, W: int, out_h: int, out_w: int) -> torch.Tensor:
        """Sampling grid for warpAffine(src(HxW) -> out, M) where M maps src -> out."""
        Minv = cv2.invertAffineTransform(M)  # out -> src
        ys, xs = torch.meshgrid(torch.arange(out_h, device=self.dev, dtype=torch.float32),
                                torch.arange(out_w, device=self.dev, dtype=torch.float32), indexing="ij")
        A = torch.tensor(Minv, device=self.dev, dtype=torch.float32)
        sx = A[0, 0] * xs + A[0, 1] * ys + A[0, 2]
        sy = A[1, 0] * xs + A[1, 1] * ys + A[1, 2]
        return torch.stack([sx / (W - 1) * 2 - 1, sy / (H - 1) * 2 - 1], -1)

    def adapt(self, chunk_secs: float, budget: float = 0.96) -> None:
        """Keep real time: restore fewer frames when the GPU is busy (e.g. the LLM is generating)."""
        if chunk_secs > 3 * budget:  # compile / first-use outliers say nothing about steady state
            return
        self.ema = chunk_secs if self.ema is None else 0.6 * self.ema + 0.4 * chunk_secs
        if self.ema > 0.92 * budget and self.stride < 6:
            self.stride += 1
            self.ema = None
            logger.info(f"restore: chunk {chunk_secs:.2f}s, stride -> {self.stride}")
        elif self.ema < 0.80 * budget and self.stride > STRIDE:
            self.stride -= 1
            self.ema = None

    def reset(self) -> None:
        self.stride, self.ema, self.prev = STRIDE, None, None

    @torch.no_grad()
    def __call__(self, video: torch.Tensor) -> torch.Tensor:
        """video: (N,H,W,3) float 0..255 on GPU -> same, face restored."""
        if STRENGTH <= 0:
            return video
        N, H, W, _ = video.shape
        keys = sorted({round(i * (N - 1) / (KEYS - 1)) for i in range(KEYS)})
        frames_np = video[keys].clamp(0, 255).to(torch.uint8).cpu().numpy()
        found = {k: self._landmarks(f) for k, f in zip(keys, frames_np)}
        found = {k: v for k, v in found.items() if v is not None}
        if not found:
            return video
        ks = np.array(sorted(found))
        lms = np.stack([found[k] for k in ks])
        # Per-frame landmarks: linear interpolation between key frames.
        per = np.stack([np.stack([np.interp(i, ks, lms[:, p, c]) for c in range(2)], -1)
                        for i in range(N) for p in range(5)]).reshape(N, 5, 2)
        if self.prev is not None and np.abs(per[0] - self.prev).max() < 12:
            per[0] = 0.5 * per[0] + 0.5 * self.prev  # soften the seam between chunks
        self.prev = per[-1].copy()

        x = video.permute(0, 3, 1, 2)  # N,3,H,W
        Ms = [cv2.estimateAffinePartial2D(per[i], _TEMPLATE, method=cv2.LMEDS)[0] for i in range(N)]
        fwd = torch.stack([self._grid(M, H, W, 512, 512) for M in Ms])
        faces = F.grid_sample(x, fwd, mode="bilinear", padding_mode="border", align_corners=True)
        # GFPGAN on every STRIDE-th frame (and the last); the others take the mean restoration detail
        # of their two neighbours, in face-aligned space so it lands on the same eyes/teeth.
        run = sorted(set(range(0, N, self.stride)) | {N - 1})
        detail = {}
        for i in run:
            res = self.net((faces[i:i + 1] / 127.5 - 1).to(torch.bfloat16), return_rgb=False, randomize_noise=False)[0].float()
            detail[i] = (res.clamp(-1, 1) + 1) * 127.5 - faces[i:i + 1]
        d = torch.empty_like(faces)
        for i in range(N):
            if i in detail:
                d[i] = detail[i][0]
            else:
                lo = max(k for k in run if k < i)
                hi = min(k for k in run if k > i)
                w = (i - lo) / (hi - lo)
                d[i] = ((1 - w) * detail[lo] + w * detail[hi])[0]
        restored = faces + STRENGTH * d
        back = torch.stack([self._grid(cv2.invertAffineTransform(M), 512, 512, H, W) for M in Ms])
        res_b = F.grid_sample(restored, back, mode="bilinear", align_corners=True)
        m_b = F.grid_sample(self.mask.expand(N, -1, -1, -1), back, mode="bilinear", align_corners=True)
        return (x * (1 - m_b) + res_b * m_b).permute(0, 2, 3, 1)
