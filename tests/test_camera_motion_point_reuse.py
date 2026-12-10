"""
test_camera_motion_point_reuse.py
---------------------------------
CameraMotionTracker: izlenen noktaların yeniden kullanımı
(CAMERA_MOTION_REDETECT_INTERVAL) davranışı ve uzun çekimde kayma sınırı.
"""

import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import config
from modules.camera_motion_tracker import CameraMotionTracker
from modules.perspective_transformer import PerspectiveTransformer
from tests.test_r3_camera_recovery import (
    _build_camera_view_matrix,
    _make_virtual_pitch_canvas,
    _project_canvas_landmarks,
    _render_broadcast_view,
)


def _pts(n, x0=10.0, y0=10.0):
    xs = x0 + np.arange(n, dtype=np.float32) % 50 * 4.0
    ys = y0 + np.arange(n, dtype=np.float32) // 50 * 4.0
    return np.stack([xs, ys], axis=1).reshape(-1, 1, 2).astype(np.float32)


def test_reusable_points_interval_one_keeps_old_behavior(monkeypatch):
    monkeypatch.setattr(config, "CAMERA_MOTION_REDETECT_INTERVAL", 1, raising=False)
    tr = CameraMotionTracker()
    mask = np.full((300, 400), 255, np.uint8)
    assert tr._reusable_points(_pts(200), None, mask) is None


def test_reusable_points_filters_outliers_and_masked_points(monkeypatch):
    monkeypatch.setattr(config, "CAMERA_MOTION_REDETECT_INTERVAL", 5, raising=False)
    monkeypatch.setattr(config, "CAMERA_MOTION_REDETECT_MIN_POINTS", 20, raising=False)
    tr = CameraMotionTracker()
    pts = _pts(200)
    mask = np.full((300, 400), 255, np.uint8)
    mask[:, :60] = 0  # oyuncu maskesi: x < 60 bölgesi
    inl = np.ones((200, 1), np.uint8)
    inl[::2] = 0  # yarısı RANSAC dışı
    out = tr._reusable_points(pts, inl, mask)
    assert out is not None and out.dtype == np.float32 and out.shape[1:] == (1, 2)
    xy = out.reshape(-1, 2)
    assert (xy[:, 0] >= 60).all()
    assert len(out) < 100

    # Aralık dolunca yeniden tarama istenir
    tr._frames_since_detect = 4
    assert tr._reusable_points(pts, inl, mask) is None


def test_reusable_points_below_min_triggers_redetect(monkeypatch):
    monkeypatch.setattr(config, "CAMERA_MOTION_REDETECT_INTERVAL", 5, raising=False)
    monkeypatch.setattr(config, "CAMERA_MOTION_REDETECT_MIN_POINTS", 100, raising=False)
    tr = CameraMotionTracker()
    mask = np.full((300, 400), 255, np.uint8)
    assert tr._reusable_points(_pts(50), None, mask) is None


def test_long_shot_drift_with_point_reuse(monkeypatch):
    monkeypatch.setattr(config, "CAMERA_MOTION_REDETECT_INTERVAL", 5, raising=False)
    canvas = _make_virtual_pitch_canvas()
    H_0 = _build_camera_view_matrix(pan_x=0.0, pan_y=0.0, zoom=1.0)
    transformer = PerspectiveTransformer(source_points=_project_canvas_landmarks(H_0))
    tracker = CameraMotionTracker()
    center_canvas = np.array([[[900.0, 600.0]]], dtype=np.float64)
    reused_frames = 0
    for t in range(401):
        phase = 2.0 * math.pi * (t / 200.0)
        H_t = _build_camera_view_matrix(
            pan_x=110.0 * math.sin(phase), pan_y=22.0 * math.sin(phase), zoom=1.0 + 0.06 * math.sin(phase)
        )
        m = tracker.update(_render_broadcast_view(canvas, H_t, add_scorebug=True), [])
        assert m is not None and tracker.is_anchored
        reused_frames += int(tracker._frames_since_detect > 0)
        if t in (200, 400):
            c = cv2.perspectiveTransform(center_canvas, H_t)[0, 0]
            det = [{"bbox": [float(c[0]) - 8.0, float(c[1]) - 24.0, float(c[0]) + 8.0, float(c[1])]}]
            transformer.add_pitch_coordinates(det, camera_motion_matrix=m)
            err_m = math.hypot(det[0]["pitch_x"] - 52.5, det[0]["pitch_y"] - 34.0)
            assert err_m < 1.5, f"Kare {t} kayma hatası yüksek: {err_m:.2f} m"
    assert reused_frames > 200  # yeniden kullanım gerçekten devrede
