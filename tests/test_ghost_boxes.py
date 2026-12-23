"""Hayalet kutu ayarları: kayıp oyuncunun tahmin kutusu çimde sürüklenmemeli."""

import cv2
import numpy as np
import pytest

from config import config
from modules.camera_motion_tracker import CameraMotionTracker
from modules.tracker import PlayerTracker


def _det(x, y=500.0, w=40.0, h=90.0, conf=0.8):
    return {"bbox": [x, y, x + w, y + h], "confidence": conf, "class_name": "player", "track_id": None}


def _tracker(**kw):
    return PlayerTracker(tracker_type="bytetrack", max_age=70, n_init=1, **kw)


def _shift(dx, dy=0.0):
    """Şimdiki kare -> önceki kare adımı: sahne ekranda (dx, dy) kaydı."""
    return np.array([[1, 0, -dx], [0, 1, -dy], [0, 0, 1]], dtype=np.float64)


@pytest.fixture
def settings_off(monkeypatch):
    """Eski davranış: üç ayar da kapalı."""
    monkeypatch.setattr(config, "TRACKER_MAX_PREDICTED_OUTPUT_FRAMES", None)
    monkeypatch.setattr(config, "TRACKER_FREEZE_LOST_BOX_SIZE", False)
    monkeypatch.setattr(config, "TRACKER_CAMERA_COMPENSATION", False)


def test_settings_are_on_by_default():
    assert config.TRACKER_MAX_PREDICTED_OUTPUT_FRAMES == 5
    assert config.TRACKER_FREEZE_LOST_BOX_SIZE is True
    assert config.TRACKER_CAMERA_COMPENSATION is True


def test_settings_off_keeps_predicted_boxes_until_max_age(settings_off):
    t = _tracker()
    t.update([_det(100)])
    counts = [len(t.update([])) for _ in range(71)]
    assert counts == [1] * 70 + [0]


@pytest.mark.parametrize("limit", [0, 5])
def test_predicted_boxes_hidden_after_limit_but_id_survives(monkeypatch, limit):
    monkeypatch.setattr(config, "TRACKER_MAX_PREDICTED_OUTPUT_FRAMES", limit)
    t = _tracker()
    first = t.update([_det(100)])[0]["track_id"]
    counts = [len(t.update([])) for _ in range(20)]
    assert counts == [1] * limit + [0] * (20 - limit)
    back = t.update([_det(100)])
    assert [d["track_id"] for d in back] == [first]
    assert back[0]["is_predicted"] is False


def test_lost_box_size_frozen(settings_off, monkeypatch):
    """Yarım kutuyla biten iz (boy hızla değişirken kayıp) büyüyüp küçülmemeli."""
    def run():
        t = _tracker()
        for i in range(10):
            t.update([_det(100, h=90.0 + 6 * i, w=40.0)])
        boxes = [t.update([])[0]["bbox"] for _ in range(40)]
        return [b[3] - b[1] for b in boxes]

    grown = run()
    assert grown[-1] > 1.5 * grown[0]
    monkeypatch.setattr(config, "TRACKER_FREEZE_LOST_BOX_SIZE", True)
    frozen = run()
    assert frozen[-1] == pytest.approx(frozen[0])


def test_camera_compensation_keeps_id_through_pan(settings_off, monkeypatch):
    """Oyuncu 10 kare görünmezken kamera hızla dönüyor: kutu sahneyle birlikte kaymalı."""
    def run():
        t = _tracker()
        for _ in range(10):
            t.apply_camera_motion(_shift(0))
            first = t.update([_det(300)])[0]["track_id"]
        for _ in range(10):
            t.apply_camera_motion(_shift(12))
            ghost = t.update([])[0]["bbox"]
        t.apply_camera_motion(_shift(12))
        ids = [d["track_id"] for d in t.update([_det(300 + 12 * 11)]) if not d["is_predicted"]]
        return first, ghost, ids

    first, ghost, ids = run()
    assert first not in ids and ghost[0] == pytest.approx(300, abs=1)
    monkeypatch.setattr(config, "TRACKER_CAMERA_COMPENSATION", True)
    first, ghost, ids = run()
    assert ids == [first]
    assert ghost[0] == pytest.approx(300 + 120, abs=1)


def test_camera_compensation_scales_box_on_zoom(monkeypatch):
    monkeypatch.setattr(config, "TRACKER_CAMERA_COMPENSATION", True)
    t = _tracker()
    t.update([_det(100)])
    t.apply_camera_motion(np.diag([0.5, 0.5, 1.0]))  # 2x yakınlaşma
    x1, y1, x2, y2 = t.update([])[0]["bbox"]
    assert (x2 - x1, y2 - y1) == pytest.approx((80, 180), abs=1)
    assert (x1, y1) == pytest.approx((200, 1000), abs=1)


@pytest.mark.parametrize("step", [None, np.zeros((3, 3)), np.full((3, 3), np.nan)])
def test_camera_compensation_ignores_missing_or_bad_step(monkeypatch, step):
    monkeypatch.setattr(config, "TRACKER_CAMERA_COMPENSATION", True)
    t = _tracker()
    t.update([_det(100)])
    t.apply_camera_motion(step)
    assert t.update([])[0]["bbox"] == pytest.approx([100, 500, 140, 590])


def test_motion_tracker_exposes_step_matrix():
    """last_step_matrix: şimdiki kare -> önceki kare; ölçülemeyen karede None."""
    rng = np.random.default_rng(0)
    canvas = cv2.GaussianBlur(rng.integers(0, 255, (720, 1400), dtype=np.uint8), (0, 0), 3)
    canvas = cv2.cvtColor(cv2.normalize(canvas, None, 0, 255, cv2.NORM_MINMAX), cv2.COLOR_GRAY2BGR)
    mt = CameraMotionTracker()
    mt.update(canvas[:, 100:1380].copy())
    assert mt.last_step_matrix is None
    mt.update(canvas[:, 92:1372].copy())  # sahne ekranda 8 px sağa kaydı
    assert mt.last_step_matrix is not None
    p = mt.last_step_matrix @ np.array([600.0, 300.0, 1.0])
    assert p[:2] / p[2] == pytest.approx([592, 300], abs=0.5)
    mt.reset()
    assert mt.last_step_matrix is None
