"""
test_camera_motion_speed.py
---------------------------
Kamera takibi hız optimizasyonlarının (paralel köşe tespiti, paralel ön hazırlık,
yarıya örneklenen akış maskesi) eski seri/tek-çağrılı hesapla BİREBİR aynı çıktıyı
verdiğini doğrular.
"""

import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import config
from modules.camera_motion_tracker import CameraMotionTracker


def _textured_gray(h: int = 540, w: int = 960, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = (rng.random((h, w)) * 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (5, 5), 0)
    for _ in range(60):
        x, y = int(rng.integers(0, w - 40)), int(rng.integers(0, h - 40))
        cv2.rectangle(img, (x, y), (x + 30, y + 20), int(rng.integers(0, 255)), 2)
    return img


def _serial_detect(gray_flow, mask_flow, scale_avg):
    """Eski (iş parçacığı kullanmayan) ızgara tespitinin birebir kopyası."""
    h, w = gray_flow.shape[:2]
    max_corners = int(config.CAMERA_MOTION_MAX_CORNERS)
    min_dist = max(4.0, float(config.CAMERA_MOTION_MIN_DISTANCE) * scale_avg)
    rows = int(getattr(config, "CAMERA_MOTION_GRID_ROWS", 4))
    cols = int(getattr(config, "CAMERA_MOTION_GRID_COLS", 6))
    per_cell = max(8, math.ceil(max_corners / float(rows * cols)))
    collected = []
    for r in range(rows):
        y0, y1 = (r * h) // rows, ((r + 1) * h) // rows
        for c in range(cols):
            x0, x1 = (c * w) // cols, ((c + 1) * w) // cols
            cell_mask = mask_flow[y0:y1, x0:x1]
            if cv2.countNonZero(cell_mask) == 0:
                continue
            pts = cv2.goodFeaturesToTrack(
                gray_flow[y0:y1, x0:x1],
                maxCorners=per_cell,
                qualityLevel=config.CAMERA_MOTION_QUALITY_LEVEL,
                minDistance=min_dist,
                mask=cell_mask,
            )
            if pts is not None and len(pts) > 0:
                pts = pts.copy()
                pts[:, 0, 0] += float(x0)
                pts[:, 0, 1] += float(y0)
                collected.append(pts)
    return np.vstack(collected)


def test_threaded_feature_detection_matches_serial_reference():
    gray = _textured_gray()
    mask = np.full(gray.shape, 255, dtype=np.uint8)
    mask[100:300, 200:400] = 0  # tamamen maskeli bir bölge: bazı hücreler boş kalsın
    mask[:140, :320] = 0

    tracker = CameraMotionTracker()
    got = tracker._detect_features(gray, mask, 0.5)
    want = _serial_detect(gray, mask, 0.5)

    assert got is not None
    assert got.dtype == want.dtype
    assert np.array_equal(got, want)


def test_flow_mask_half_sampling_matches_cv2_nearest_resize():
    h, w = 1080, 1920
    detections = [
        {"bbox": [300, 400, 360, 520]},
        {"bbox": [1500, 700, 1580, 860]},
        {"bbox": [5, 5, 40, 90]},
    ]
    tracker = CameraMotionTracker()
    mask, mask_flow = tracker._build_mask_and_flow_mask((h, w, 3), detections)

    assert np.array_equal(mask, tracker._build_background_mask((h, w, 3), detections))
    expected = cv2.resize(mask, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST)
    assert mask_flow.flags["C_CONTIGUOUS"]
    assert np.array_equal(mask_flow, expected)


def test_flow_mask_without_downscale_returns_same_mask(monkeypatch):
    monkeypatch.setattr(config, "CAMERA_MOTION_SCALE", None)
    tracker = CameraMotionTracker()
    mask, mask_flow = tracker._build_mask_and_flow_mask((480, 640, 3), None)
    assert mask_flow is mask
