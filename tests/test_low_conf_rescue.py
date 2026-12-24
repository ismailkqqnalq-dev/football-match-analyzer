"""Tespit eşiği altındaki zayıf insan kutuları yalnız mevcut izleri sürdürmeli (varsayılan kapalı)."""

import numpy as np
import pytest

from config import config
from modules import detector as dm
from modules.tracker import BallTracker, PlayerTracker


def _det(x, conf=0.8, cls="player", y=500.0):
    return {"bbox": [x, y, x + 40.0, y + 90.0], "confidence": conf, "class_name": cls, "track_id": None}


def _frame(normal=(), low=()):
    dets = dm._FrameDetections(normal)
    dets.low_conf_humans = list(low)
    return dets


def _tracker():
    return PlayerTracker(tracker_type="bytetrack", max_age=70, n_init=1)


class _Boxes:
    def __init__(self, rows):
        self.cls, self.conf = np.array([r[0] for r in rows], float), np.array([r[1] for r in rows], float)
        self.xyxy = np.array([r[2] for r in rows], float)

    def __len__(self):
        return len(self.cls)


ROWS = [
    (2, 0.80, [200, 200, 240, 300]),  # normal oyuncu
    (1, 0.20, [201, 201, 241, 301]),  # aynı oyuncunun kaleci sınıfından zayıf kopyası
    (2, 0.15, [500, 200, 540, 300]),  # zayıf oyuncu
    (2, 0.04, [700, 200, 740, 300]),  # zayıf eşiğin de altında
    (0, 0.15, [10, 10, 20, 20]),      # zayıf top
]


def _parse(low_conf, ball_conf=None):
    det = dm.ObjectDetector.__new__(dm.ObjectDetector)
    det.confidence_threshold, det.iou_threshold = 0.3, 0.45
    det.target_class_ids = dict(config.TARGET_CLASS_IDS)
    det._ball_cand_conf, det._ball_cand_max = ball_conf, 8
    det._low_human_conf = low_conf
    result = type("R", (), {"boxes": _Boxes([r for r in ROWS if r[1] >= det._predict_conf])})()
    return det._parse_result(result)


def test_settings_are_off_by_default():
    assert config.TRACKER_LOW_CONF_RESCUE_THRESH is None
    assert dm.ObjectDetector._low_human_conf is None


@pytest.mark.parametrize("ball_conf", [None, 0.02])
def test_detector_keeps_weak_humans_out_of_the_list(ball_conf):
    off, on = _parse(None, ball_conf), _parse(0.10, ball_conf)
    assert list(on) == list(off) and len(on) == 1
    assert getattr(on, "ball_candidates", []) == getattr(off, "ball_candidates", [])
    assert not getattr(off, "low_conf_humans", [])
    assert [d["bbox"][0] for d in on.low_conf_humans] == [500.0]  # kopya ve 0,04'lük kutu yok


def test_weak_box_keeps_track_real():
    t = _tracker()
    tid = t.update(_frame([_det(100)]))[0]["track_id"]
    out = t.update(_frame([], [_det(102, 0.15)]))
    assert [(d["track_id"], d["is_predicted"], d["confidence"]) for d in out] == [(tid, False, 0.15)]


def test_weak_box_never_opens_or_confirms_a_track():
    t = _tracker()
    assert all(t.update(_frame([], [_det(100, 0.2)])) == [] for _ in range(5))
    t = PlayerTracker(tracker_type="bytetrack", max_age=70, n_init=3)
    t.update(_frame([_det(100)]))
    assert all(t.update(_frame([], [_det(100, 0.2)])) == [] for _ in range(5))


def test_weak_box_does_not_change_class_or_steal_from_normal_box():
    t = _tracker()
    t.update(_frame([_det(100, cls="goalkeeper")]))
    assert t.update(_frame([], [_det(100, 0.2, "referee")]))[0]["class_name"] == "goalkeeper"
    out = t.update(_frame([_det(106, 0.35)], [_det(101, 0.2)]))
    assert [d["bbox"][0] for d in out] == [106.0]


def test_weak_box_far_from_track_is_ignored():
    t = _tracker()
    t.update(_frame([_det(100)]))
    assert t.update(_frame([], [_det(125, 0.2)]))[0]["is_predicted"] is True


def test_weak_humans_do_not_reach_ball_tracker():
    assert BallTracker().update(_frame([], [_det(100, 0.2)])) is None
