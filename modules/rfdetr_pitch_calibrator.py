"""
rfdetr_pitch_calibrator.py
--------------------------
RF-DETR Keypoint Preview (19 nokta, yarı saha şablonu) tahmin JSON'undan
otomatik saha homografisi üreten kalibratör.

Bu modül `ultralytics` veya `torch` gerektirmez; hem ana analiz ortamında
hem de hafif/ayrı `venv-tv` ortamında doğrudan içe aktarılabilir.

Çalışma akışı:
  1) `utils/pitch_keypoints_rfdetr.py` (venv-tv) videodan kare indeksi
     anahtarlı 19 nokta `[x, y, conf]` JSON dosyası üretir.
  2) `RFDETRPitchCalibrator` bu JSON'u yükler ve `AutoPitchCalibrator` ile
     aynı `calibrate_frame` / `CalibrationResult` arayüzünü sunar; böylece
     `HybridPitchCalibrator` optical flow, kademeli kabul ve görüntü profili
     mantığını değiştirmeden kullanabilir.
  3) Model çıktısı yarı saha şablonudur (sol "L" veya sağ "R" bilgisi yok).
     Her iki yarı için `half_pitch_to_world` ile RANSAC homografi kurulur,
     yayın/tribün kamerası yönelimi (`dX/du > 0`, `dY/dv > 0`) ve yeniden
     izdüşüm hatası oranı (`side_ratio`, varsayılan 2.0) ile doğru yarı
     seçilir; belirsiz kareler reddedilir.
"""

from bisect import bisect_left
import json
import math
import os
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import config
from modules.pitch_calibrator import AutoPitchCalibrator, CalibrationResult
from modules.midfield_calibrator import MidfieldCalibrator
from modules.pitch_line_refiner import PitchLineRefiner


def half_pitch_to_world(
    point_id: int,
    side: str,
    template_half_meters: Optional[Sequence[Tuple[float, float]]] = None,
    pitch_length_m: Optional[float] = None,
    pitch_width_m: Optional[float] = None,
) -> Tuple[float, float]:
    """
    19-noktalı yarı saha şablonu koordinatını (x: 0..68 m, y: 0..52.5 m)
    repo'nun tam saha (0..105 m x 0..68 m, sol-üst orijin) sistemine çevirir.

    Parametreler
    ------------
    point_id : int
        0..18 arası anahtar nokta indeksi.
    side : str
        "L" (sol yarı saha, kale X=0) veya "R" (sağ yarı saha, kale X=105).
    """
    tpl = (
        template_half_meters
        if template_half_meters is not None
        else getattr(config, "PITCH_KEYPOINTS_19_HALF_METERS", ())
    )
    if point_id < 0 or point_id >= len(tpl):
        raise ValueError(f"Geçersiz 19-nokta indeksi: {point_id} (0..{len(tpl) - 1})")

    side_norm = str(side).upper()
    if side_norm not in ("L", "R"):
        raise ValueError(f"Geçersiz yarı saha tarafı: {side!r} ('L' veya 'R' olmalı)")

    length = float(pitch_length_m if pitch_length_m is not None else getattr(config, "PITCH_LENGTH_M", 105.0))
    width = float(pitch_width_m if pitch_width_m is not None else getattr(config, "PITCH_WIDTH_M", 68.0))
    x, y = float(tpl[point_id][0]), float(tpl[point_id][1])
    if side_norm == "R":
        return (length - y, x)
    return (y, width - x)


def template_world_meters(
    side: str,
    template_half_meters: Optional[Sequence[Tuple[float, float]]] = None,
    pitch_length_m: Optional[float] = None,
    pitch_width_m: Optional[float] = None,
) -> np.ndarray:
    """Seçilen yarı saha ("L" veya "R") için tüm 19 noktanın tam saha (19, 2) metre tablosu."""
    tpl = (
        template_half_meters
        if template_half_meters is not None
        else getattr(config, "PITCH_KEYPOINTS_19_HALF_METERS", ())
    )
    pts = [
        half_pitch_to_world(i, side, tpl, pitch_length_m=pitch_length_m, pitch_width_m=pitch_width_m)
        for i in range(len(tpl))
    ]
    return np.asarray(pts, dtype=np.float64)


def load_rfdetr_keypoints_json(
    json_path: Union[str, os.PathLike],
    expected_num_keypoints: int = 19,
) -> Tuple[Dict[int, np.ndarray], Optional[Tuple[int, int]], Dict[str, Any]]:
    """
    Önceden hesaplanmış RF-DETR saha anahtar nokta JSON dosyasını okur.

    Hem zarf biçimini (`{"frames": {"0": [[x, y, c], ...]}, "frame_width": ..., ...}`)
    hem de düz sözlük biçimini (`{"0": [[x, y, c], ...], "5": ...}`) destekler.
    """
    raw_path = os.fspath(json_path)
    if not isinstance(raw_path, str) or not raw_path.strip() or "\x00" in raw_path:
        raise ValueError("Geçersiz anahtar nokta JSON dosya yolu.")

    with open(raw_path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)

    if not isinstance(payload, dict):
        raise ValueError("Anahtar nokta JSON kökü bir nesne (dict) olmalıdır.")

    meta: Dict[str, Any] = {}
    if isinstance(payload.get("frames"), dict):
        raw_frames = payload["frames"]
        meta = {k: v for k, v in payload.items() if k != "frames"}
    else:
        raw_frames = payload

    source_size: Optional[Tuple[int, int]] = None
    fw = meta.get("frame_width")
    fh_val = meta.get("frame_height")
    if isinstance(fw, (int, float)) and isinstance(fh_val, (int, float)) and fw > 0 and fh_val > 0:
        source_size = (int(round(fw)), int(round(fh_val)))

    parsed: Dict[int, np.ndarray] = {}
    for k, v in raw_frames.items():
        try:
            idx = int(k)
        except (TypeError, ValueError):
            continue
        if v is None:
            continue
        arr = np.asarray(v, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 3 or arr.shape[0] < expected_num_keypoints:
            continue
        parsed[idx] = arr[:expected_num_keypoints, :3].copy()

    return parsed, source_size, meta


def _parse_predictions_mapping(
    predictions: Mapping[Any, Any],
    expected_num_keypoints: int = 19,
) -> Dict[int, np.ndarray]:
    parsed: Dict[int, np.ndarray] = {}
    for k, v in predictions.items():
        try:
            idx = int(k)
        except (TypeError, ValueError):
            continue
        if v is None:
            continue
        arr = np.asarray(v, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 3 or arr.shape[0] < expected_num_keypoints:
            continue
        parsed[idx] = arr[:expected_num_keypoints, :3].copy()
    return parsed


def _broadcast_orientation_cosines(
    H_px_to_m: np.ndarray,
    frame_shape: Tuple[int, ...],
) -> Optional[Tuple[float, float]]:
    """
    Görüntü merkezinde yerel Jacobian'dan yayın/tribün kamerası yönelim
    kosinüslerini döndürür: (cos(image +u vs pitch +X), cos(image +v vs pitch +Y)).

    Yakın taç çizgisinden (Y > 68) uzak taç çizgisine (Y = 0) bakan standart bir
    yayın/tribün kamerasında her iki kosinüs de pozitiftir. 180° dönük (karşı yarı
    sahaya ters yerleştirilmiş) çözümde ikisi de negatiftir; kale arkası (~90°)
    açıda ise sıfıra yakındır.
    """
    h, w = float(frame_shape[0]), float(frame_shape[1])
    if h <= 0.0 or w <= 0.0:
        return None
    H = np.asarray(H_px_to_m, dtype=np.float64)
    if H.shape != (3, 3) or not bool(np.isfinite(H).all()):
        return None
    cx, cy = 0.5 * w, 0.5 * h
    wc = float(H[2, 0] * cx + H[2, 1] * cy + H[2, 2])
    if not math.isfinite(wc) or abs(wc) <= 1e-12:
        return None
    if wc < 0.0:
        H = -H
        wc = -wc
    cx_m = float((H[0, 0] * cx + H[0, 1] * cy + H[0, 2]) / wc)
    cy_m = float((H[1, 0] * cx + H[1, 1] * cy + H[1, 2]) / wc)
    if not (math.isfinite(cx_m) and math.isfinite(cy_m)):
        return None

    j00 = (float(H[0, 0]) - cx_m * float(H[2, 0])) / wc
    j01 = (float(H[0, 1]) - cx_m * float(H[2, 1])) / wc
    j10 = (float(H[1, 0]) - cy_m * float(H[2, 0])) / wc
    j11 = (float(H[1, 1]) - cy_m * float(H[2, 1])) / wc

    norm_u = math.hypot(j00, j10)
    norm_v = math.hypot(j01, j11)
    if norm_u <= 1e-12 or norm_v <= 1e-12:
        return None
    return (j00 / norm_u, j11 / norm_v)


class RFDETRPitchCalibrator:
    """
    Önceden hesaplanmış RF-DETR 19-nokta JSON dosyasından otomatik saha
    kalibrasyonu yapan, `AutoPitchCalibrator` ile birebir aynı arayüzlü sınıf.
    """

    def __init__(
        self,
        json_path: Optional[Union[str, os.PathLike]] = None,
        predictions: Optional[Mapping[Any, Any]] = None,
        source_frame_size: Optional[Tuple[int, int]] = None,
        keypoint_conf_threshold: Optional[float] = None,
        min_keypoints: Optional[int] = None,
        ransac_thresh_px: Optional[float] = None,
        max_reproj_err_px: Optional[float] = None,
        max_reproj_err_m: Optional[float] = None,
        side_ratio: Optional[float] = None,
        max_frame_gap: Optional[int] = None,
        frame_step: int = 1,
        line_refine: Optional[bool] = None,
        require_broadcast_orientation: bool = True,
        min_orient_cos: Optional[float] = None,
        line_refine_max_kp_shift_m: Optional[float] = None,
        keypoint_template_half_meters: Optional[Sequence[Tuple[float, float]]] = None,
        midfield: Optional[bool] = None,
    ):
        self.json_path: str = (
            os.fspath(json_path)
            if json_path is not None
            else str(getattr(config, "PITCH_KEYPOINT_JSON_PATH", "") or "")
        )
        self.keypoint_conf_threshold = float(
            keypoint_conf_threshold
            if keypoint_conf_threshold is not None
            else getattr(config, "PITCH_KEYPOINT_CONF_THRESHOLD", 0.50)
        )
        self.min_keypoints = max(
            4,
            int(
                min_keypoints
                if min_keypoints is not None
                else getattr(config, "PITCH_CALIBRATION_MIN_KEYPOINTS", 4)
            ),
        )
        self.ransac_thresh_px = float(
            ransac_thresh_px
            if ransac_thresh_px is not None
            else getattr(config, "PITCH_RFDETR_RANSAC_PX", 15.0)
        )
        self.max_reproj_err_px = float(
            max_reproj_err_px
            if max_reproj_err_px is not None
            else getattr(config, "PITCH_RFDETR_MAX_REPROJ_ERR_PX", 20.0)
        )
        self.max_reproj_err_m = float(
            max_reproj_err_m
            if max_reproj_err_m is not None
            else getattr(config, "PITCH_RFDETR_MAX_REPROJ_ERR_M", 2.5)
        )
        self.side_ratio = max(
            1.0,
            float(
                side_ratio
                if side_ratio is not None
                else getattr(config, "PITCH_RFDETR_SIDE_RATIO", 2.0)
            ),
        )
        self.max_frame_gap = max(
            0,
            int(
                max_frame_gap
                if max_frame_gap is not None
                else getattr(config, "PITCH_RFDETR_MAX_FRAME_GAP", 0)
            ),
        )
        self.frame_step = max(1, int(frame_step))
        self.require_broadcast_orientation = bool(require_broadcast_orientation)
        self.min_orient_cos = float(
            min_orient_cos
            if min_orient_cos is not None
            else getattr(config, "PITCH_RFDETR_MIN_ORIENT_COS", 0.08)
        )
        self.line_refine_max_kp_shift_m = float(
            line_refine_max_kp_shift_m
            if line_refine_max_kp_shift_m is not None
            else getattr(config, "PITCH_RFDETR_LINE_REFINE_MAX_KP_SHIFT_M", 2.0)
        )

        tpl = (
            keypoint_template_half_meters
            if keypoint_template_half_meters is not None
            else getattr(config, "PITCH_KEYPOINTS_19_HALF_METERS", ())
        )
        self.keypoint_template_half_meters: Tuple[Tuple[float, float], ...] = tuple(
            (float(pt[0]), float(pt[1])) for pt in tpl
        )
        self._world_templates: Dict[str, np.ndarray] = {
            "L": template_world_meters("L", self.keypoint_template_half_meters),
            "R": template_world_meters("R", self.keypoint_template_half_meters),
        }

        use_refine = bool(
            line_refine if line_refine is not None else getattr(config, "PITCH_RFDETR_LINE_REFINE_ENABLED", False)
        )
        self.line_refiner: Optional[PitchLineRefiner] = PitchLineRefiner() if use_refine else None

        use_midfield = bool(
            midfield if midfield is not None else getattr(config, "PITCH_RFDETR_MIDFIELD_ENABLED", False)
        )
        self.midfield: Optional[MidfieldCalibrator] = (
            MidfieldCalibrator(self.max_reproj_err_px) if use_midfield else None
        )

        # Mevcut AutoPitchCalibrator geometrik doğrulama ve RANSAC yardımcılarını
        # YOLO modeli yüklemeden (model=object()) yeniden kullanır.
        self._estimator = AutoPitchCalibrator(
            model=object(),
            device="cpu",
            keypoint_conf_threshold=self.keypoint_conf_threshold,
            min_keypoints=self.min_keypoints,
            ransac_thresh_px=self.ransac_thresh_px,
            max_reproj_err_px=self.max_reproj_err_px,
            max_reproj_err_m=self.max_reproj_err_m,
            line_refine=False,
        )

        self._predictions: Dict[int, np.ndarray] = {}
        self._frame_indices: List[int] = []
        self.source_frame_size: Optional[Tuple[int, int]] = source_frame_size
        self.metadata: Dict[str, Any] = {}
        self.current_frame_idx: Optional[int] = None
        self.last_side: Optional[str] = None
        self.is_available: bool = False
        self.unavailable_reason: str = ""

        if predictions is not None:
            self._predictions = _parse_predictions_mapping(
                predictions, expected_num_keypoints=len(self.keypoint_template_half_meters) or 19
            )
            self._frame_indices = sorted(self._predictions)
            self.is_available = True
            return

        if not self.json_path:
            self.unavailable_reason = "RF-DETR anahtar nokta JSON yolu belirtilmedi"
            print(
                f"[RFDETRPitchCalibrator] BİLGİ: {self.unavailable_reason}. "
                f"Kalibrasyonsuz (T2) modda devam ediliyor."
            )
            return

        if not os.path.isfile(self.json_path):
            self.unavailable_reason = f"RF-DETR anahtar nokta JSON bulunamadı: {self.json_path}"
            print(
                f"[RFDETRPitchCalibrator] BİLGİ: {self.unavailable_reason}. "
                f"Kalibrasyonsuz (T2) modda devam ediliyor."
            )
            return

        try:
            preds, src_size, meta = load_rfdetr_keypoints_json(
                self.json_path,
                expected_num_keypoints=len(self.keypoint_template_half_meters) or 19,
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            self.unavailable_reason = f"RF-DETR anahtar nokta JSON okunamadı: {exc}"
            print(
                f"[RFDETRPitchCalibrator] UYARI: {self.unavailable_reason}. "
                f"Kalibrasyonsuz (T2) modda devam ediliyor."
            )
            return

        self._predictions = preds
        self._frame_indices = sorted(self._predictions)
        if self.source_frame_size is None:
            self.source_frame_size = src_size
        self.metadata = meta
        self.is_available = True
        print(
            f"[RFDETRPitchCalibrator] RF-DETR saha anahtar noktaları yüklendi: {self.json_path} "
            f"({len(self._predictions)} kare, side_ratio={self.side_ratio}, "
            f"line_refine={self.line_refiner is not None})"
        )

    # ----------------------------------------------------------------
    def set_frame_index(self, frame_idx: int) -> None:
        """HybridPitchCalibrator tarafından kare işlenmeden önce çağrılır."""
        self.current_frame_idx = int(frame_idx)

    # ----------------------------------------------------------------
    def lookup_keypoints(self, frame_idx: int) -> Optional[np.ndarray]:
        """
        Verilen kare indeksi için JSON'daki 19x3 anahtar nokta tahminini döndürür.
        `max_frame_gap == 0` ise yalnızca tam kare eşleşmesi kabul edilir; yoksa `None`.
        `max_frame_gap > 0` ise en yakın tahmin mesafesi `<= max_frame_gap` ise döner.
        """
        if not self._frame_indices:
            return None
        target = int(frame_idx) * self.frame_step
        direct = self._predictions.get(target)
        if direct is not None:
            return direct
        if self.max_frame_gap <= 0:
            return None

        pos = bisect_left(self._frame_indices, target)
        best_key: Optional[int] = None
        best_dist = self.max_frame_gap + 1
        for cand_pos in (pos - 1, pos):
            if 0 <= cand_pos < len(self._frame_indices):
                key = self._frame_indices[cand_pos]
                dist = abs(key - target)
                if dist < best_dist:
                    best_dist = dist
                    best_key = key
        if best_key is None or best_dist > self.max_frame_gap:
            return None
        return self._predictions[best_key]

    def _was_sampled(self, frame_idx: int) -> bool:
        """
        Saha modeli bu karede (ya da izin verilen kare farkı içinde) çalıştırıldı mı? Nokta bulunamayan
        örnek kare JSON'a yazılmadığından adım bilgisine bakılır; adım bilinmiyorsa çalıştı sayılır.
        """
        try:
            step = max(1, int(self.metadata.get("step") or 1))
        except (TypeError, ValueError):
            step = 1
        offset = int(frame_idx) * self.frame_step % step
        return min(offset, step - offset) <= self.max_frame_gap

    # ----------------------------------------------------------------
    def extract_valid_keypoints(
        self,
        keypoints: np.ndarray,
        frame_shape: Tuple[int, ...],
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """
        19x3 `[x, y, conf]` tahmininden `conf > keypoint_conf_threshold` olan ve
        kare sınırları içinde kalan geçerli noktaları `(pixel_pts, kp_indices)`
        olarak döndürür.
        """
        if frame_shape is None or len(frame_shape) < 2:
            return None
        frame_h, frame_w = float(frame_shape[0]), float(frame_shape[1])
        if frame_h <= 0.0 or frame_w <= 0.0:
            return None

        arr = np.asarray(keypoints, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 3:
            return None

        scale_x = 1.0
        scale_y = 1.0
        if self.source_frame_size is not None:
            src_w, src_h = self.source_frame_size
            if src_w > 0 and src_h > 0 and (src_w != int(round(frame_w)) or src_h != int(round(frame_h))):
                scale_x = frame_w / float(src_w)
                scale_y = frame_h / float(src_h)

        min_x = -0.05 * frame_w
        max_x = 1.05 * frame_w
        min_y = -0.05 * frame_h
        max_y = 1.05 * frame_h
        k_limit = min(int(arr.shape[0]), len(self.keypoint_template_half_meters))

        pixel_list: List[Tuple[float, float]] = []
        idx_list: List[int] = []
        for k in range(k_limit):
            px = float(arr[k, 0]) * scale_x
            py = float(arr[k, 1]) * scale_y
            c = float(arr[k, 2])
            if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(c)):
                continue
            if c <= self.keypoint_conf_threshold:
                continue
            if not (min_x <= px <= max_x and min_y <= py <= max_y):
                continue
            pixel_list.append((px, py))
            idx_list.append(k)

        if not pixel_list:
            return None
        return (
            np.asarray(pixel_list, dtype=np.float64),
            np.asarray(idx_list, dtype=np.int64),
        )

    # ----------------------------------------------------------------
    def _passes_orientation_check(
        self,
        H_px_to_m: Optional[np.ndarray],
        frame_shape: Tuple[int, ...],
    ) -> bool:
        if not self.require_broadcast_orientation:
            return True
        if H_px_to_m is None:
            return False
        cosines = _broadcast_orientation_cosines(H_px_to_m, frame_shape)
        if cosines is None:
            return False
        cos_x, cos_y = cosines
        return cos_x > self.min_orient_cos and cos_y > self.min_orient_cos

    # ----------------------------------------------------------------
    def _estimate_for_side(
        self,
        pixel_pts: np.ndarray,
        kp_indices: np.ndarray,
        side: str,
        frame_shape: Tuple[int, ...],
    ) -> Tuple[CalibrationResult, np.ndarray]:
        meter_pts = self._world_templates[side][kp_indices]
        res = self._estimator.estimate_homography_from_keypoints(pixel_pts, meter_pts, frame_shape)
        res.side = side
        if res.success and not self._passes_orientation_check(res.homography_matrix, frame_shape):
            return (
                CalibrationResult(
                    success=False,
                    num_keypoints=res.num_keypoints,
                    num_inliers=res.num_inliers,
                    reproj_error_px=res.reproj_error_px,
                    reproj_error_m=res.reproj_error_m,
                    reason="inverted_pitch_orientation",
                    side=side,
                ),
                meter_pts,
            )
        return res, meter_pts

    # ----------------------------------------------------------------
    @staticmethod
    def _side_error_score(res: CalibrationResult) -> float:
        if res.reproj_error_px is not None and math.isfinite(res.reproj_error_px):
            return float(res.reproj_error_px)
        if res.reproj_error_m is not None and math.isfinite(res.reproj_error_m):
            return float(res.reproj_error_m)
        return math.inf

    # ----------------------------------------------------------------
    def _refine_selected_with_lines(
        self,
        frame: np.ndarray,
        chosen: CalibrationResult,
        pixel_pts: np.ndarray,
        meter_pts: np.ndarray,
    ) -> CalibrationResult:
        """
        Seçilen yarı saha homografisini mevcut `PitchLineRefiner` ile saha
        çizgilerine oturtur. Yalnızca oturtma başarılıysa, geometrik + yönelim
        doğrulamasından geçiyorsa ve anahtar noktalardan aşırı sapmıyorsa kabul
        edilir; aksi halde kaba anahtar nokta tablosu korunur.
        """
        if self.line_refiner is None or not chosen.success or chosen.homography_matrix is None:
            return chosen

        refined = self.line_refiner.refine(frame, [chosen.homography_matrix])
        if not refined.success or refined.homography_matrix is None:
            return chosen
        if refined.pixel_pts is None or refined.meter_pts is None or len(refined.pixel_pts) < 4:
            return chosen
        if not self._passes_orientation_check(refined.homography_matrix, frame.shape):
            return chosen

        r_px, r_m = refined.pixel_pts, refined.meter_pts
        max_pts = int(getattr(config, "PITCH_LINE_REFINE_VERIFY_MAX_POINTS", 40))
        if len(r_px) > max_pts:
            sel = np.unique(np.linspace(0, len(r_px) - 1, max_pts).round().astype(int))
            r_px, r_m = r_px[sel], r_m[sel]

        checked = self._estimator.estimate_homography_from_keypoints(r_px, r_m, frame.shape)
        if not checked.success or checked.homography_matrix is None:
            return chosen
        if not self._passes_orientation_check(checked.homography_matrix, frame.shape):
            return chosen

        # Oturtulan tablonun tespit edilen anahtar noktalardan kopup yanlış bir çizgiye
        # (reklam panosu, çim şeridi vb.) sıçramadığını doğrula.
        if self.line_refine_max_kp_shift_m > 0.0 and len(pixel_pts) > 0:
            H_ref = checked.homography_matrix
            w_kp = H_ref[2, 0] * pixel_pts[:, 0] + H_ref[2, 1] * pixel_pts[:, 1] + H_ref[2, 2]
            if not bool(np.isfinite(w_kp).all()) or not bool(np.all(w_kp > 1e-6)):
                return chosen
            proj_m = cv2.perspectiveTransform(pixel_pts.reshape(1, -1, 2), H_ref)[0]
            kp_med_err_m = float(np.median(np.linalg.norm(proj_m - meter_pts, axis=1)))
            if not math.isfinite(kp_med_err_m) or kp_med_err_m > self.line_refine_max_kp_shift_m:
                return chosen

        checked.num_keypoints = chosen.num_keypoints
        checked.num_inliers = chosen.num_inliers
        checked.line_inlier_ratio = refined.inlier_ratio_after
        checked.side = chosen.side
        checked.reason = "ok_line_refined"
        return checked

    # ----------------------------------------------------------------
    def estimate_homography_from_19_keypoints(
        self,
        keypoints: np.ndarray,
        frame_shape: Tuple[int, ...],
        frame: Optional[np.ndarray] = None,
    ) -> CalibrationResult:
        """
        Karenin 19x3 `[x, y, conf]` tahmininden homografi: önce normal yol, o reddederse ve ayar
        açıksa orta saha yolu (görüntüyle doğrulama şart olduğundan `frame` gerekir).
        """
        result = self._estimate_from_half_template(keypoints, frame_shape, frame)
        if result.success or self.midfield is None or frame is None:
            return result
        extracted = self.extract_valid_keypoints(keypoints, frame_shape)
        if extracted is None:
            return result
        H, side, reason = self.midfield.calibrate(frame, *extracted, self._world_templates)
        if H is None or not self._passes_orientation_check(H, frame_shape):
            return result
        self.last_side = side
        return CalibrationResult(
            success=True, homography_matrix=H, num_keypoints=len(extracted[1]), reason=reason, side=side
        )

    # ----------------------------------------------------------------
    def _estimate_from_half_template(
        self,
        keypoints: np.ndarray,
        frame_shape: Tuple[int, ...],
        frame: Optional[np.ndarray] = None,
    ) -> CalibrationResult:
        """
        Tek bir karenin 19x3 `[x, y, conf]` tahmininden yarı saha (L/R)
        seçimi + RANSAC homografi + isteğe bağlı çizgi iyileştirme uygular.
        """
        self.last_side = None
        extracted = self.extract_valid_keypoints(keypoints, frame_shape)
        if extracted is None:
            return CalibrationResult(success=False, reason="no_valid_keypoints")

        pixel_pts, kp_indices = extracted
        n_pts = int(pixel_pts.shape[0])
        if n_pts < self.min_keypoints:
            return CalibrationResult(
                success=False,
                num_keypoints=n_pts,
                reason="insufficient_keypoints",
            )

        res_l, m_l = self._estimate_for_side(pixel_pts, kp_indices, "L", frame_shape)
        res_r, m_r = self._estimate_for_side(pixel_pts, kp_indices, "R", frame_shape)

        candidates = [(res_l, m_l), (res_r, m_r)]
        valid = [(r, m) for r, m in candidates if r.success and r.homography_matrix is not None]

        if not valid:
            if res_l.reason == "inverted_pitch_orientation" and res_r.reason == "inverted_pitch_orientation":
                return CalibrationResult(
                    success=False,
                    num_keypoints=n_pts,
                    reason="ambiguous_half_pitch",
                )
            for r, _ in candidates:
                if r.reason and r.reason != "inverted_pitch_orientation":
                    return CalibrationResult(
                        success=False,
                        num_keypoints=r.num_keypoints,
                        num_inliers=r.num_inliers,
                        reproj_error_px=r.reproj_error_px,
                        reproj_error_m=r.reproj_error_m,
                        reason=r.reason,
                    )
            return CalibrationResult(success=False, num_keypoints=n_pts, reason="calibration_failed")

        if len(valid) == 1:
            chosen, chosen_m = valid[0]
        else:
            valid.sort(key=lambda pair: self._side_error_score(pair[0]))
            (best, best_m), (second, _) = valid[0], valid[1]
            best_err = self._side_error_score(best)
            second_err = self._side_error_score(second)
            if best_err <= 0.0:
                is_ambiguous = second_err <= 1e-6
            else:
                is_ambiguous = second_err < self.side_ratio * best_err
            if is_ambiguous:
                return CalibrationResult(
                    success=False,
                    num_keypoints=best.num_keypoints,
                    num_inliers=best.num_inliers,
                    reproj_error_px=best.reproj_error_px,
                    reproj_error_m=best.reproj_error_m,
                    reason="ambiguous_half_pitch",
                )
            chosen, chosen_m = best, best_m

        if frame is not None and self.line_refiner is not None:
            chosen = self._refine_selected_with_lines(frame, chosen, pixel_pts, chosen_m)

        self.last_side = chosen.side if chosen.success else None
        chosen.pixel_pts, chosen.meter_pts = pixel_pts, chosen_m
        return chosen

    # ----------------------------------------------------------------
    def calibrate_frame(
        self,
        frame: np.ndarray,
        frame_idx: Optional[int] = None,
    ) -> CalibrationResult:
        """
        Verilen video karesi için önceden hesaplanmış JSON anahtar noktalarıyla
        homografi kalibrasyonu döndürür (`AutoPitchCalibrator.calibrate_frame`
        ile aynı arayüz).
        """
        self.last_side = None
        if not self.is_available:
            return CalibrationResult(
                success=False,
                reason=self.unavailable_reason or "pitch_keypoints_json_unavailable",
            )
        if frame is None or not isinstance(frame, np.ndarray) or frame.ndim < 2 or frame.size == 0:
            return CalibrationResult(success=False, reason="invalid_frame")

        idx = self.current_frame_idx if frame_idx is None else int(frame_idx)
        if idx is None:
            return CalibrationResult(success=False, reason="frame_index_not_set")

        kps = self.lookup_keypoints(idx)
        if kps is None:
            reason = "no_keypoints_for_frame" if self._was_sampled(idx) else "frame_not_sampled"
            return CalibrationResult(success=False, reason=reason)

        return self.estimate_homography_from_19_keypoints(kps, frame.shape, frame=frame)
