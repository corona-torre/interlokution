// Face perception in the browser with MediaPipe. Only numbers leave the page.
import { FaceLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";

const WASM_PATH = "/mediapipe/wasm";
const MODEL_PATH = "/mediapipe/face_landmarker.task";
const REPORT_EVERY_MS = 2000;

const avg = (cats, a, b) => ((cats[a] ?? 0) + (cats[b] ?? 0)) / 2;

// Head angles (degrees) from MediaPipe's column-major 4x4 transformation matrix.
function headAngles(m) {
  const d = m.data;
  const rad = 180 / Math.PI;
  return {
    pitch: Math.atan2(d[6], d[10]) * rad,
    yaw: Math.asin(Math.max(-1, Math.min(1, -d[2]))) * rad,
  };
}

// Counts back-and-forth swings above `amp` degrees inside a sliding window.
class SwingCounter {
  constructor(amp = 7, windowMs = 1500) {
    this.amp = amp;
    this.windowMs = windowMs;
    this.samples = [];
    this.count = 0;
    this.lastDetect = 0;
  }
  push(t, v) {
    this.samples.push([t, v]);
    while (this.samples.length && t - this.samples[0][0] > this.windowMs) this.samples.shift();
    if (t - this.lastDetect < this.windowMs) return;
    const vals = this.samples.map((s) => s[1]);
    const min = Math.min(...vals);
    const max = Math.max(...vals);
    if (max - min < this.amp) return;
    // A nod/shake = the signal crosses its own mean at least twice.
    const mean = (min + max) / 2;
    let crossings = 0;
    for (let i = 1; i < vals.length; i++) {
      if ((vals[i - 1] - mean) * (vals[i] - mean) < 0) crossings++;
    }
    if (crossings >= 2) {
      this.count++;
      this.lastDetect = t;
      this.samples = [];
    }
  }
  take() {
    const c = this.count;
    this.count = 0;
    return c;
  }
}

export class Perception {
  constructor(onReport) {
    this.onReport = onReport;
    this.landmarker = null;
    this.video = null;
    this.running = false;
    this.reset();
  }

  reset() {
    this.ema = { smile: 0, browDown: 0, eyesClosed: 0, jawOpen: 0 };
    this.nods = new SwingCounter(7);
    this.shakes = new SwingCounter(9);
    this.gazeAwaySec = 0;
    this.jawOpenSince = 0;
    this.yawn = false;
    this.present = false;
    this.lastFrame = 0;
    this.lastReport = 0;
  }

  async init() {
    if (this.landmarker) return;
    const fileset = await FilesetResolver.forVisionTasks(WASM_PATH);
    this.landmarker = await FaceLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: MODEL_PATH, delegate: "GPU" },
      runningMode: "VIDEO",
      numFaces: 1,
      outputFaceBlendshapes: true,
      outputFacialTransformationMatrixes: true,
    });
  }

  async start(video) {
    await this.init();
    this.video = video;
    this.reset();
    this.running = true;
    const loop = () => {
      if (!this.running) return;
      this.tick();
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  }

  stop() {
    this.running = false;
  }

  tick() {
    const now = performance.now();
    if (now - this.lastFrame < 66 || this.video.readyState < 2) return; // ~15 fps
    const dt = this.lastFrame ? (now - this.lastFrame) / 1000 : 0;
    this.lastFrame = now;

    const res = this.landmarker.detectForVideo(this.video, now);
    this.present = res.faceLandmarks.length > 0;
    if (this.present) {
      const cats = Object.fromEntries(res.faceBlendshapes[0].categories.map((c) => [c.categoryName, c.score]));
      const k = 0.3; // EMA factor: smooths out single-frame noise and normal blinks
      const raw = {
        smile: avg(cats, "mouthSmileLeft", "mouthSmileRight"),
        browDown: avg(cats, "browDownLeft", "browDownRight"),
        eyesClosed: avg(cats, "eyeBlinkLeft", "eyeBlinkRight"),
        jawOpen: cats.jawOpen ?? 0,
      };
      for (const key of Object.keys(this.ema)) this.ema[key] += k * (raw[key] - this.ema[key]);

      const { pitch, yaw } = headAngles(res.facialTransformationMatrixes[0]);
      this.nods.push(now, pitch);
      this.shakes.push(now, yaw);

      const lookAway =
        Math.abs(yaw) > 25 ||
        avg(cats, "eyeLookOutLeft", "eyeLookOutRight") > 0.6 ||
        avg(cats, "eyeLookDownLeft", "eyeLookDownRight") > 0.7;
      this.gazeAwaySec = lookAway ? this.gazeAwaySec + dt : 0;

      if (raw.jawOpen > 0.6) {
        this.jawOpenSince ||= now;
        if (now - this.jawOpenSince > 1500) this.yawn = true;
      } else {
        this.jawOpenSince = 0;
      }
    } else {
      this.gazeAwaySec = 0;
    }

    if (now - this.lastReport >= REPORT_EVERY_MS) {
      this.lastReport = now;
      const r = (x) => Math.round(x * 100) / 100;
      this.onReport({
        present: this.present,
        smile: r(this.ema.smile),
        browDown: r(this.ema.browDown),
        eyesClosed: r(this.ema.eyesClosed),
        gazeAwaySec: r(this.gazeAwaySec),
        nods: this.nods.take(),
        shakes: this.shakes.take(),
        yawn: this.yawn,
      });
      this.yawn = false;
    }
  }
}
