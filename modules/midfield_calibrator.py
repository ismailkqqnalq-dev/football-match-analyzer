"""
midfield_calibrator.py
----------------------
Yalnız orta çizgi + orta yuvarlağın göründüğü karelerde saha oturtma.

Sorun: bu karelerde görünen şablon noktalarının biri (circle_near) dışında hepsi
orta çizginin üstündedir. "Bir doğru + dışında tek nokta" 7 denklem verir, serbest
homografi 8 bilinmeyenlidir: noktalar kusursuz olsa da tek çözüm yoktur.

Çözüm: tablo serbest bırakılmaz, gerçek bir kameradan gelmesi istenir (kare piksel,
optik merkez karenin ortası): odak + dönüş + konum = 7 bilinmeyen.
  1) Noktalardan kamera kestirilir.
  2) Kamera, karedeki orta çizgi ve yuvarlağın beyaz piksellerine oturtulur.
  3) Kabul: kamera akla yatkın bir yerde (yakın taç çizgisi tarafında), hem çizgi hem
     yuvarlak görüntüyle örtüşüyor VE birkaç piksellik kayma karede metrelerce hataya
     dönüşmüyor. Görüntüyle doğrulanamayan kare reddedilir.
"""

import os
import sys
from typing import Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import least_squares

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import config
from modules.pitch_line_refiner import PitchLineRefiner, _angle_bin, _arc, _bilinear, _Prepared, _segment

CIRCLE_NEAR = 13
HALFWAY_IDS = (14, 15, 16, 17, 18)
_START_FOCALS = (0.5, 0.8, 1.3, 2.2)  # odak / kare genişliği
_POINT_WEIGHT = 0.05  # çizgiye oturtmada nokta artıklarının ağırlığı (model 20-30 px sapabiliyor)
_MIN_SAMPLES = 40  # kare içinde kalması gereken yuvarlak / orta çizgi örneği (yuvarlağın tamamı 115)


class MidfieldCalibrator:
    """Orta saha noktaları + kare -> piksel->metre tablosu. Başarısızsa (None, neden) döner."""

    def __init__(self, max_point_err_px: float):
        self.max_point_err_px = float(max_point_err_px)
        self.min_circle = float(getattr(config, "PITCH_RFDETR_MIDFIELD_MIN_CIRCLE_RATIO", 0.70))
        self.min_line = float(getattr(config, "PITCH_RFDETR_MIDFIELD_MIN_LINE_RATIO", 0.85))
        self.max_uncertainty_m = float(getattr(config, "PITCH_RFDETR_MIDFIELD_MAX_UNCERTAINTY_M", 2.5))
        self.length = float(getattr(config, "PITCH_LENGTH_M", 105.0))
        self.width = float(getattr(config, "PITCH_WIDTH_M", 68.0))
        # Kamera koordinatları saha merkezine göredir; +z yerin altı (yükseklik = -z)
        self.center = np.array([self.length / 2.0, self.width / 2.0])
        # Orta çizginin son 7 metresi kullanılmaz: gerçek saha 68 m'den dar olabilir (54 m'ye kadar)
        reach = self.width / 2.0 - 7.0
        line = _segment((0.0, -reach), (0.0, reach), 0.5)
        circle = _arc(0.0, 0.0, float(getattr(config, "CENTER_CIRCLE_RADIUS_M", 9.15)), 0.5)
        samples = np.asarray(line + circle, dtype=np.float64)
        self.samples, self.tangents = samples[:, :2], samples[:, 2:]
        self.is_circle = np.arange(len(samples)) >= len(line)
        self.preparer = PitchLineRefiner()

    # ----------------------------------------------------------------
    @staticmethod
    def _matrix(cam: np.ndarray, w: float, h: float) -> np.ndarray:
        """Kamera (log odak, dönüş vektörü, öteleme) -> saha merkezli metre -> piksel tablosu."""
        R, _ = cv2.Rodrigues(cam[1:4])
        f = np.exp(cam[0]) * w
        return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]]) @ np.c_[R[:, 0], R[:, 1], cam[4:7]]

    @staticmethod
    def _apply(G: np.ndarray, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        q = np.c_[pts, np.ones(len(pts))] @ G.T
        front = q[:, 2] > 1e-3
        return q[:, :2] / np.maximum(q[:, 2:], 1e-3), front

    def _fit_points(self, px: np.ndarray, m: np.ndarray, w: float, h: float):
        obj = np.c_[m, np.zeros(len(m))]
        best = None
        for f in _START_FOCALS:
            K = np.array([[f * w, 0, w / 2], [0, f * w, h / 2], [0, 0, 1.0]])
            try:
                ok, rvec, tvec = cv2.solvePnP(obj, px, K, None, flags=cv2.SOLVEPNP_SQPNP)
            except cv2.error:
                continue
            start = np.r_[np.log(f), np.ravel(rvec), np.ravel(tvec)]
            if not ok or not np.isfinite(start).all():
                continue
            sol = least_squares(lambda c: (self._apply(self._matrix(c, w, h), m)[0] - px).ravel(),
                                start, x_scale="jac", max_nfev=60)
            if best is None or sol.cost < best.cost:
                best = sol
        return best

    def _plausible_camera(self, cam: np.ndarray) -> bool:
        """Kamera yakın taç çizgisinin gerisinde, makul yükseklik/uzaklık/zoom ve az yatık mı?"""
        R, _ = cv2.Rodrigues(cam[1:4])
        x, y, z = -R.T @ cam[4:7]
        half_w = self.width / 2.0
        return bool(
            abs(x) <= self.length / 2.0
            and half_w - 2.0 <= y <= half_w + 60.0
            and 1.5 <= -z <= 30.0
            and 0.35 <= np.exp(cam[0]) <= 4.0
            and abs(R[0, 2]) <= np.sin(np.radians(10.0))  # yatay eksenin yere göre eğimi
        )

    def _uncertainty_m(self, sol, w: float, h: float) -> float:
        """Noktalar 5 px (1080p) kayarsa karede görünen sahanın ortanca konum belirsizliği (metre)."""
        def to_pitch(c):
            return self._apply(np.linalg.inv(self._matrix(c, w, h)), grid)[0]

        gx, gy = np.meshgrid(np.linspace(0.05, 0.95, 9) * w, np.linspace(0.05, 0.95, 9) * h)
        grid = np.c_[gx.ravel(), gy.ravel()]
        m0, below_horizon = self._apply(np.linalg.inv(self._matrix(sol.x, w, h)), grid)
        seen = below_horizon & (np.abs(m0) <= self.center).all(axis=1)
        if not seen.any():
            return np.inf
        grid = grid[seen]
        m0 = m0[seen]
        try:
            cov = np.linalg.inv(sol.jac.T @ sol.jac) * (5.0 * h / 1080.0) ** 2
        except np.linalg.LinAlgError:
            return np.inf
        steps = 1e-5 * np.maximum(1.0, np.abs(sol.x))
        D = np.array([(to_pitch(sol.x + d) - m0) / d.sum() for d in np.diag(steps)])
        var = np.einsum("ink,ij,jnk->n", D, cov, D)
        return float(np.median(np.sqrt(np.maximum(var, 0.0)))) if np.isfinite(var).all() else np.inf

    # ----------------------------------------------------------------
    def _fit_lines(self, prep: _Prepared, cam: np.ndarray, px: np.ndarray, m: np.ndarray, w: float, h: float):
        """Kamerayı orta çizgi + yuvarlak piksellerine oturtur; (kamera, yuvarlak oranı, çizgi oranı)."""
        S = np.diag([prep.scale, prep.scale, 1.0])

        def project(c):
            G = S @ self._matrix(c, w, h)
            p, front = self._apply(G, self.samples)
            d = self._apply(G, self.samples + 0.1 * self.tangents)[0] - p
            inside = front & (p >= 0).all(axis=1) & (p[:, 0] <= prep.w - 1) & (p[:, 1] <= prep.h - 1)
            return p, _angle_bin(np.arctan2(d[:, 1], d[:, 0])), inside

        def read(maps, p, bins, inside, fill):
            out = np.full(len(p), fill, dtype=np.float64)
            if inside.any():
                q = p[inside].copy()
                if maps.shape[0] > prep.h:
                    q[:, 1] += bins[inside] * prep.h  # yön kutusunun haritadaki satır kayması
                out[inside] = _bilinear(maps, q)
            return out

        for field, cap in zip(prep.blurred, prep.caps):
            _, bins, used = project(cam)  # aşama boyunca sabit: artık fonksiyonu pürüzsüz kalsın

            def resid(c, field=field, cap=cap, bins=bins, used=used):
                p, _, inside = project(c)
                kp = (self._apply(self._matrix(c, w, h), m)[0] - px).ravel() * prep.scale
                return np.r_[read(field, p, bins, inside, cap)[used], _POINT_WEIGHT * kp] / cap

            cam = least_squares(resid, cam, x_scale="jac", loss="soft_l1", f_scale=0.25,
                                diff_step=1e-5, max_nfev=40).x

        p, bins, inside = project(cam)
        on_line = read(prep.dt, p, bins, inside, np.inf) <= max(1.0, self.preparer.inlier_px * prep.scale)

        def ratio(group):
            sel = inside & group
            return float(on_line[sel].mean()) if int(sel.sum()) >= _MIN_SAMPLES else 0.0

        return cam, ratio(self.is_circle), ratio(~self.is_circle)

    # ----------------------------------------------------------------
    def calibrate(
        self, frame: np.ndarray, pixel_pts: np.ndarray, kp_indices: np.ndarray, templates
    ) -> Tuple[Optional[np.ndarray], str, str]:
        """(piksel->metre tablo | None, yarı "L"/"R"/"", neden)."""
        use = kp_indices >= CIRCLE_NEAR
        px, ids = pixel_pts[use], kp_indices[use]
        if CIRCLE_NEAR not in ids or len(ids) < 4:
            return None, "", "midfield_too_few_points"
        h, w = float(frame.shape[0]), float(frame.shape[1])

        # İki yarı, sahanın 180° dönmüş hâlidir: aynı noktalar birinde kamerayı yakın, diğerinde uzak
        # taç çizgisi tarafına koyar. Kamera hep yakın taraftadır; bu yüzden en çok biri geçer.
        # Çelişkili (aynalı) etiketler ikisinde de yüksek hata ya da imkânsız kamera verir -> ret.
        best, side = None, ""
        for cand in ("L", "R"):
            sol = self._fit_points(px, templates[cand][ids] - self.center, w, h)
            if sol is None or not self._plausible_camera(sol.x):
                continue
            if best is None or sol.cost < best.cost:
                best, side = sol, cand
        if best is None:
            return None, "", "midfield_implausible_camera"
        if np.sqrt(2.0 * best.cost / len(ids)) > self.max_point_err_px:
            return None, side, "midfield_point_error"

        if self._uncertainty_m(best, w, h) > self.max_uncertainty_m:
            return None, side, "midfield_uncertain"

        prep = self.preparer.prepare(frame)
        if prep is None:
            return None, side, "midfield_no_lines"
        # Orta çizginin uçları (14, 18) sahanın gerçek enine bağlıdır; yuvarlağın ölçüsü sabittir
        fixed = (ids != HALFWAY_IDS[0]) & (ids != HALFWAY_IDS[-1])
        meters = templates[side][ids] - self.center
        cam, circle, line = self._fit_lines(prep, best.x, px[fixed], meters[fixed], w, h)
        if not self._plausible_camera(cam):
            return None, side, "midfield_implausible_camera"
        if circle < self.min_circle or line < self.min_line:
            return None, side, "midfield_lines_not_confirmed"
        shift = np.array([[1.0, 0, self.center[0]], [0, 1.0, self.center[1]], [0, 0, 1.0]])
        H = shift @ np.linalg.inv(self._matrix(cam, w, h))
        return H, side, "ok_midfield"
