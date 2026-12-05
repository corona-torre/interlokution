"""Turns browser perception signals (MediaPipe numbers, no video) into an LLM hint.

Signals are cues, never diagnoses: the hint tells the model to ask, not assert.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class PerceptionState:
    present: bool = True
    smile: float = 0.0
    brow_down: float = 0.0
    eyes_closed: float = 0.0
    gaze_away_s: float = 0.0
    nods: int = 0
    shakes: int = 0
    yawn: bool = False
    # whole-call totals (for presence feedback and memory)
    stats: dict = field(default_factory=lambda: {
        "camera_s": 0.0, "present_s": 0.0, "eye_contact_s": 0.0, "smile_s": 0.0, "frown_s": 0.0,
        "nods": 0, "shakes": 0, "yawns": 0, "look_aways": 0, "off_frame": 0})
    _last: float = 0.0
    _away: bool = False
    _gone: bool = False

    def update(self, data: dict) -> None:
        now = time.monotonic()
        dt = min(now - self._last, 5.0) if self._last else 2.0  # reports arrive every ~2 s
        self._last = now
        st = self.stats
        present = bool(data.get("present", True))
        gaze = float(data.get("gazeAwaySec", 0.0))
        st["camera_s"] += dt
        if present:
            st["present_s"] += dt
            if gaze < 1.0:
                st["eye_contact_s"] += dt
            if float(data.get("smile", 0.0)) > 0.5:
                st["smile_s"] += dt
            if float(data.get("browDown", 0.0)) > 0.5:
                st["frown_s"] += dt
        st["nods"] += int(data.get("nods", 0))
        st["shakes"] += int(data.get("shakes", 0))
        st["yawns"] += int(bool(data.get("yawn", False)))
        away = present and gaze > 3
        if away and not self._away:
            st["look_aways"] += 1
        self._away = away
        if not present and not self._gone:
            st["off_frame"] += 1
        self._gone = not present
        self._apply(data)

    def summary(self, min_secs: float = 60.0) -> str:
        """Plain-language presence summary of the call so far ("" if the camera was barely on)."""
        st = self.stats
        if st["camera_s"] < min_secs or st["present_s"] < 10:
            return ""
        pct = lambda x: round(100 * x / st["present_s"])  # noqa: E731
        parts = [f"cámara encendida {round(st['camera_s'] / 60)} min",
                 f"mirando a la pantalla ~{pct(st['eye_contact_s'])} % del tiempo",
                 f"sonriendo ~{pct(st['smile_s'])} %", f"ceño fruncido ~{pct(st['frown_s'])} %"]
        if st["look_aways"]:
            parts.append(f"desvió la mirada más de 3 s {st['look_aways']} veces")
        if st["off_frame"]:
            parts.append(f"salió de cuadro {st['off_frame']} veces")
        if st["nods"] or st["shakes"]:
            parts.append(f"asintió {st['nods']} y negó {st['shakes']} veces")
        if st["yawns"]:
            parts.append(f"bostezó {st['yawns']} veces")
        return "; ".join(parts) + "."

    def _apply(self, data: dict) -> None:
        self.present = bool(data.get("present", True))
        self.smile = float(data.get("smile", 0.0))
        self.brow_down = float(data.get("browDown", 0.0))
        self.eyes_closed = float(data.get("eyesClosed", 0.0))
        self.gaze_away_s = float(data.get("gazeAwaySec", 0.0))
        self.nods = int(data.get("nods", 0))
        self.shakes = int(data.get("shakes", 0))
        self.yawn = bool(data.get("yawn", False))

    def hint(self) -> str:
        if not self.present:
            return "No se ve al usuario frente a la cámara."
        cues = []
        if self.smile > 0.5:
            cues.append("sonríe")
        if self.brow_down > 0.5:
            cues.append("frunce el ceño")
        if self.nods:
            cues.append("asintió con la cabeza")
        if self.shakes:
            cues.append("negó con la cabeza")
        if self.yawn:
            cues.append("bostezó")
        if self.gaze_away_s > 3:
            cues.append(f"lleva {int(self.gaze_away_s)} s mirando a otro lado")
        if self.eyes_closed > 0.7:
            cues.append("tiene los ojos cerrados")
        return ("Señales visuales recientes: " + ", ".join(cues) + ".") if cues else ""


PERCEPTION_HEADER = (
    "\n\n## Percepción (cámara)\n"
    "Las señales visuales pueden ser imprecisas. Úsalas solo si aportan, con tacto, "
    "y pregunta en lugar de afirmar emociones.\n"
)
