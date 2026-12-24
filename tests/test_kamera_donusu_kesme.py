"""
test_kamera_donusu_kesme.py
---------------------------
PITCH_CAL_PAN_REBASE_RATIO: dönen kamera sahne kesmesi sanılmamalı, saha tablosu bundan etkilenmemeli;
gerçek kesme yine yakalanmalı. Varsayılan kapalıyken davranış eskisi gibidir.
"""

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import config
from modules.camera_motion_tracker import CameraMotionTracker
from modules.pitch_calibrator import CalibrationResult
from test_a2_jump_gating import FRAME_H, FRAME_W, H_TRUE, _make_hybrid


class PanningCamera:
    """Kare başına `STEP` piksel dönen kamera; çapadan `limit` pikselden uzakta kesme sanar (gerçek takipçi gibi)."""

    STEP = 20.0

    def __init__(self, limit):
        self.limit, self.x, self.anchor_x, self.cuts = limit, -self.STEP, 0.0, 0
        self.scene_cut_detected = self.recovered_this_frame = False

    def update(self, frame, detections=None):
        self.x += self.STEP
        self.scene_cut_detected = abs(self.x - self.anchor_x) > self.limit
        self.cuts += self.scene_cut_detected
        return None if self.scene_cut_detected else self._motion()

    def _motion(self):
        m = np.eye(3)
        m[0, 2] = self.x - self.anchor_x
        return m

    def reanchor(self, frame, detections=None, keep_keyframe_bank=True, prev_cumulative=None):
        self.anchor_x = self.x
        return self._motion()


class FirstFrameOnly:
    """Yalnız ilk karede ölçüm verir: sonrasında tablo bütünüyle akışla taşınır."""

    is_available = True

    def __init__(self):
        self.calls = 0

    def calibrate_frame(self, frame):
        self.calls += 1
        if self.calls > 1:
            return CalibrationResult(success=False, reason="no_valid_keypoints")
        return CalibrationResult(success=True, homography_matrix=H_TRUE, num_inliers=8)


def _pan(monkeypatch, ratio, n_frames=60):
    monkeypatch.setattr(config, "PITCH_CAL_PAN_REBASE_RATIO", ratio)
    cam = PanningCamera(limit=0.7 * FRAME_W)
    hybrid, pt = _make_hybrid(FirstFrameOnly(), cam)
    frame = np.zeros((FRAME_H, FRAME_W, 3), np.uint8)
    tables = []
    for i in range(n_frames):
        m = hybrid.process_frame(i, frame)
        tables.append(None if m is None else pt.homography_matrix @ m)
    return cam, hybrid, tables


def test_pan_rebase_is_off_by_default():
    assert config.PITCH_CAL_PAN_REBASE_RATIO == 0.0


def test_long_pan_keeps_the_table_instead_of_cutting(monkeypatch):
    cam, hybrid, tables = _pan(monkeypatch, 0.0)
    assert cam.cuts > 0 and tables[-1] is None and "pan_rebase" not in hybrid.stats

    cam, hybrid, tables = _pan(monkeypatch, 0.5)
    assert cam.cuts == 0 and hybrid.stats["pan_rebase"] >= 1
    for i, table in enumerate(tables):
        pan = np.array([[1.0, 0.0, i * cam.STEP], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        assert hybrid.disagreement_m(table, H_TRUE @ pan, (FRAME_H, FRAME_W, 3)) < 1e-6


def _textured(seed, bgr):
    noise = np.random.default_rng(seed).integers(0, 60, (45, 80, 3), np.uint8)
    img = cv2.resize(noise, (FRAME_W, FRAME_H), interpolation=cv2.INTER_NEAREST)
    return cv2.add(img, np.full_like(img, bgr))


def _tracker_with_stale_baseline(first, other):
    tracker = CameraMotionTracker()
    tracker.update(first)
    signals = tracker._compute_frame_signals(other)
    tracker._baseline_hist_gray = signals["hist_gray"]
    tracker._baseline_hist_hsv = signals["hist_hsv"]
    return tracker


def test_stale_colour_baseline_alone_is_not_a_cut(monkeypatch):
    grass, wall = _textured(0, (30, 120, 40)), _textured(1, (190, 60, 170))
    for ratio, is_cut in ((0.0, True), (0.5, False)):
        monkeypatch.setattr(config, "PITCH_CAL_PAN_REBASE_RATIO", ratio)
        tracker = _tracker_with_stale_baseline(grass, wall)
        tracker.update(grass)
        assert tracker.scene_cut_detected is is_cut


def test_real_cut_is_still_detected(monkeypatch):
    monkeypatch.setattr(config, "PITCH_CAL_PAN_REBASE_RATIO", 0.5)
    tracker = CameraMotionTracker()
    tracker.update(_textured(0, (30, 120, 40)))
    assert tracker.update(_textured(1, (190, 60, 170))) is None
    assert tracker.scene_cut_detected
