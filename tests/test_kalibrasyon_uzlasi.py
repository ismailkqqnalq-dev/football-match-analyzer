"""
test_kalibrasyon_uzlasi.py
--------------------------
PITCH_CAL_CONSENSUS_WINDOW: ölçüm gürültüsü SOFT sınırından büyükken yanlış ilk kilit düzelmeli,
doğru tablo ise aykırı ölçümlerle bozulmamalı. Varsayılan kapalıyken davranış eskisi gibidir.
"""

import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import config
from modules.pitch_calibrator import CalibrationResult
from modules.rfdetr_pitch_calibrator import RFDETRPitchCalibrator, template_world_meters
from test_a2_jump_gating import H_M_TO_PX, H_TRUE, FakeFlow, _make_hybrid, _run, _true_player_pitch

REFRESH = 15
# Ardışık iki ölçüm hep 2 m'den uzak: "art arda aynı ölçüm" kuralı (SOFT = 1 m) hiç sağlanmaz
SCATTER_M = [(2.0, 0.0), (-2.0, 0.0), (0.0, 2.0), (0.0, -2.0)]


class OffsetCalibrator:
    """n. ölçüm gerçek tabloyu `offsets[n]` metre kaydırır (liste biterse dağılım başa sarar)."""

    is_available = True

    def __init__(self, offsets):
        self.offsets = list(offsets)
        self.calls = 0

    def calibrate_frame(self, frame):
        i, n = self.calls, len(self.offsets)
        self.calls += 1
        dx, dy = self.offsets[i] if i < n else SCATTER_M[(i - n) % len(SCATTER_M)]
        shift = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]])
        return CalibrationResult(success=True, homography_matrix=shift @ H_TRUE, num_inliers=8)


def _final_error(monkeypatch, window, offsets, n_frames):
    monkeypatch.setattr(config, "PITCH_CAL_CONSENSUS_WINDOW", window)
    hybrid, pt = _make_hybrid(OffsetCalibrator(offsets), FakeFlow(), refresh=REFRESH)
    pos, _ = _run(hybrid, pt, n_frames)
    return float(np.linalg.norm(pos[-1] - _true_player_pitch())), hybrid.stats


def test_consensus_is_off_by_default():
    assert config.PITCH_CAL_CONSENSUS_WINDOW == 0


def test_wrong_first_lock_recovers_although_measurements_scatter(monkeypatch):
    wrong_lock = [(20.0, 0.0)]
    err_off, stats_off = _final_error(monkeypatch, 0, wrong_lock, 200)
    assert err_off > 15.0 and stats_off["confirmed_hard_reset"] == 0

    err_on, stats_on = _final_error(monkeypatch, 5, wrong_lock, 200)
    assert err_on < 2.5
    assert stats_on["confirmed_hard_reset"] >= 1


def test_correct_table_survives_outlier_measurements(monkeypatch):
    # Doğru kilitten sonra 5 ölçümün 2'si 15 m yanlış
    offsets = [(0.0, 0.0), (15.0, 0.0), (0.0, 0.2), (15.0, 0.0), (0.2, 0.0)]
    err, stats = _final_error(monkeypatch, 5, offsets, 5 * REFRESH)
    assert err < 0.5
    assert stats["confirmed_hard_reset"] == 0 and stats["confirmed_blend"] == 0


@pytest.mark.parametrize("reanchor", [False, True])
def test_points_are_fused_across_camera_motion(monkeypatch, reanchor):
    """İki ölçüm sahanın ayrı yarılarını görür; çapa değişse de noktalar mevcut karede birleşir."""
    monkeypatch.setattr(config, "PITCH_CAL_CONSENSUS_WINDOW", 5)
    hybrid, _ = _make_hybrid(OffsetCalibrator([]), FakeFlow())
    shape = (720, 1280, 3)
    motion = np.array([[1.0, 0.0, 300.0], [0.0, 1.0, -20.0], [0.0, 0.0, 1.0]])  # mevcut kare -> çapa
    left, right = template_world_meters("L"), template_world_meters("R")

    def measurement(meters, frame_to_anchor):
        px_anchor = cv2.perspectiveTransform(meters.reshape(1, -1, 2), H_M_TO_PX)[0]
        px = cv2.perspectiveTransform(px_anchor.reshape(1, -1, 2), np.linalg.inv(frame_to_anchor))[0]
        return CalibrationResult(
            success=True, homography_matrix=H_TRUE @ frame_to_anchor, pixel_pts=px, meter_pts=meters
        )

    hybrid._remember_measurement(measurement(left, np.eye(3)))
    if reanchor:
        hybrid._reanchor(np.zeros(shape, np.uint8), None, motion, keep_bank=True)
        now = np.eye(3)
    else:
        now = motion
    hybrid._remember_measurement(measurement(right, motion), now)

    fused = hybrid._fuse_recent_points(now, shape)
    assert hybrid.disagreement_m(fused, H_TRUE @ motion, shape) < 0.05


def test_scene_change_forgets_old_measurements(monkeypatch):
    monkeypatch.setattr(config, "PITCH_CAL_CONSENSUS_WINDOW", 5)
    hybrid, pt = _make_hybrid(OffsetCalibrator([]), FakeFlow(), refresh=REFRESH)
    _run(hybrid, pt, 3 * REFRESH)
    assert len(hybrid._recent) >= 2
    hybrid._reanchor(np.zeros((720, 1280, 3), np.uint8), None, None, keep_bank=False)
    assert hybrid._recent == []


def test_rfdetr_measurement_carries_its_points():
    world = template_world_meters("R")
    px = cv2.perspectiveTransform(world.reshape(1, -1, 2), H_M_TO_PX)[0]
    kps = np.c_[px, np.full(len(px), 0.9)]
    cal = RFDETRPitchCalibrator(predictions={0: kps}, line_refine=False)
    res = cal.calibrate_frame(np.zeros((720, 1280, 3), np.uint8), frame_idx=0)
    assert res.success and res.side == "R"
    np.testing.assert_allclose(res.meter_pts, world[: len(res.meter_pts)])
    assert res.pixel_pts.shape == res.meter_pts.shape
