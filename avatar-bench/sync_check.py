"""Lip-sync offset: cross-correlate mouth opening (MediaPipe landmarks) with the speech energy envelope."""
import subprocess, sys, json
import numpy as np, cv2, librosa

def mouth_curve(path):
    """Mouth opening proxy: darkness inside a fixed mouth box (the face barely moves in these clips).
    The box is found once as the region of largest luminance variance over time in the lower face."""
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS); frames = []
    while True:
        ok, fr = cap.read()
        if not ok: break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32))
    v = np.stack(frames); h, w = v.shape[1:]
    var = v.std(0); var[: int(h * 0.5)] = 0; var[:, : int(w * 0.3)] = 0; var[:, int(w * 0.7):] = 0
    y, x = np.unravel_index(np.argmax(cv2.blur(var, (41, 41))), var.shape)
    box = v[:, max(0, y - 25): y + 25, max(0, x - 45): x + 45]
    return -box.mean((1, 2)), fps   # darker = more open

def audio_curve(path, fps, n):
    y, sr = librosa.load(path, sr=16000, mono=True)
    hop = int(sr / fps)
    rms = librosa.feature.rms(y=y, frame_length=hop * 2, hop_length=hop, center=True)[0]
    return rms[:n]

res = {}
for path in sys.argv[1:]:
    m, fps = mouth_curve(path)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", path, "-vn", "-ac", "1", "-ar", "16000", "/tmp/a.wav"])
    a = audio_curve("/tmp/a.wav", fps, len(m)); n = min(len(a), len(m)); m, a = m[:n], a[:n]
    z = lambda x: (x - x.mean()) / (x.std() + 1e-9)
    m, a = z(m), z(a)
    lags = range(-12, 13)   # +/- 480 ms at 25 fps
    corr = [np.mean(m[max(0, k):n + min(0, k)] * a[max(0, -k):n - max(0, k)]) for k in lags]
    best = list(lags)[int(np.argmax(corr))]
    res[path.split("/")[-1]] = {"best_lag_frames": best, "best_lag_ms": round(best * 1000 / fps),
                                "corr_at_best": round(float(max(corr)), 3), "corr_at_0": round(float(corr[12]), 3),
                                "mouth_range": round(float(np.ptp(m)), 2)}
print(json.dumps(res, indent=1))
print("best_lag_ms > 0 = mouth moves AFTER the sound (late); < 0 = mouth early")
