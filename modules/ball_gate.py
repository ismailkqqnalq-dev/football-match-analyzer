"""
ball_gate.py
------------
Top adaylarına fiziksel ulaşılabilirlik kapısı (saha metresi).

Son kabul edilen gerçek top konumundan, geçen sürede topun en fazla
BALL_GATE_MAX_SPEED_MPS hızla gidebileceği mesafenin (+ pay) dışında kalan
adaylar takipçiye verilmez. Böylece tek/birkaç karelik sahte "sıçramalar"
(ör. 1 karede 15 m) elenir. Top BALL_GATE_REACQUIRE_SEC'ten uzun süre
görülmezse kapı açılır ve top her yerde yeniden aranır (yanlış kilit kalıcı olmaz).
"""

import math
from typing import Dict, List, Optional

from config import config


class BallPlausibilityGate:
    def __init__(
        self,
        fps: float,
        max_speed_mps: Optional[float] = None,
        margin_m: Optional[float] = None,
        reacquire_sec: Optional[float] = None,
    ):
        self.fps = max(1e-6, float(fps))
        self.max_speed_mps = float(
            max_speed_mps if max_speed_mps is not None else getattr(config, "BALL_GATE_MAX_SPEED_MPS", 35.0)
        )
        self.margin_m = float(margin_m if margin_m is not None else getattr(config, "BALL_GATE_MARGIN_M", 3.0))
        self.reacquire_sec = float(
            reacquire_sec if reacquire_sec is not None else getattr(config, "BALL_GATE_REACQUIRE_SEC", 1.0)
        )
        self.rejected_count = 0
        self.reset()

    def reset(self) -> None:
        """Sahne kesmesinde ya da kalibrasyon kaybında son konumu unutur (kapı açılır)."""
        self._last_xy: Optional[tuple] = None
        self._last_frame: Optional[int] = None

    @property
    def enabled(self) -> bool:
        return self.max_speed_mps > 0

    def filter(self, detections: List[Dict], ball_pitch_xy: Dict[int, tuple], frame_idx: int) -> List[Dict]:
        """
        detections: kare tespitleri (tüm sınıflar). ball_pitch_xy: id(top tespiti) -> (x, y) metre.
        Ulaşılamaz top adaylarını çıkarır; saha konumu bilinmeyen adaylar ve diğer sınıflar kalır.
        """
        if not self.enabled or self._last_xy is None or self._last_frame is None:
            return detections
        dt = (frame_idx - self._last_frame) / self.fps
        if dt <= 0 or dt > self.reacquire_sec:
            return detections
        radius = self.margin_m + self.max_speed_mps * dt
        lx, ly = self._last_xy
        out = []
        for d in detections:
            xy = ball_pitch_xy.get(id(d))
            if xy is not None and math.hypot(xy[0] - lx, xy[1] - ly) > radius:
                self.rejected_count += 1
                continue
            out.append(d)
        return out

    def update(self, tracked_ball: Optional[Dict], frame_idx: int) -> None:
        """Takipçinin bu karede seçtiği GERÇEK (tahmin olmayan) topu son konum olarak kaydeder."""
        if not tracked_ball or tracked_ball.get("is_predicted"):
            return
        px, py = tracked_ball.get("pitch_x"), tracked_ball.get("pitch_y")
        if px is None or py is None:
            return
        self._last_xy = (float(px), float(py))
        self._last_frame = int(frame_idx)
