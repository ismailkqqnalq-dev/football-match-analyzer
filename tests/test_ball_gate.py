"""
test_ball_gate.py
-----------------
BallPlausibilityGate: son gerçek top konumundan fiziksel olarak ulaşılamayan
top adaylarının (sahte sıçrama) elenmesi ve uzun kayıptan sonra kapının açılması.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.ball_gate import BallPlausibilityGate


def _ball():
    return {"class_name": "ball", "bbox": [0, 0, 1, 1], "confidence": 0.5}


def _gate():
    return BallPlausibilityGate(fps=50.0, max_speed_mps=35.0, margin_m=3.0, reacquire_sec=1.0)


def test_no_history_keeps_all():
    g = _gate()
    a, b = _ball(), _ball()
    assert g.filter([a, b], {id(a): (10.0, 10.0), id(b): (90.0, 60.0)}, 0) == [a, b]


def test_one_frame_jump_rejected_reachable_kept():
    g = _gate()
    g.update({"pitch_x": 47.0, "pitch_y": 32.0, "is_predicted": False}, 100)
    near, jump, player = _ball(), _ball(), {"class_name": "player", "bbox": [0, 0, 1, 1]}
    # 1 kare (0,02 sn) sonra: yarıçap 3 + 35*0,02 = 3,7 m
    out = g.filter([near, jump, player], {id(near): (47.5, 32.4), id(jump): (37.0, 44.0)}, 101)
    assert out == [near, player]
    assert g.rejected_count == 1


def test_radius_grows_with_time_and_opens_after_reacquire():
    g = _gate()
    g.update({"pitch_x": 10.0, "pitch_y": 10.0, "is_predicted": False}, 0)
    far = _ball()
    pos = {id(far): (40.0, 10.0)}  # 30 m öte
    assert g.filter([far], pos, 10) == []        # 0,2 sn: 3 + 7 = 10 m
    assert g.filter([far], pos, 45) == [far]     # 0,9 sn: 3 + 31,5 = 34,5 m
    far2 = _ball()
    assert g.filter([far2], {id(far2): (100.0, 60.0)}, 60) == [far2]  # 1,2 sn > 1 sn: kapı açık


def test_predicted_or_unprojected_ball_does_not_update():
    g = _gate()
    g.update({"pitch_x": 10.0, "pitch_y": 10.0, "is_predicted": True}, 0)
    g.update({"pitch_x": None, "pitch_y": None, "is_predicted": False}, 0)
    g.update(None, 0)
    far = _ball()
    assert g.filter([far], {id(far): (90.0, 60.0)}, 1) == [far]


def test_reset_and_disabled():
    g = _gate()
    g.update({"pitch_x": 10.0, "pitch_y": 10.0, "is_predicted": False}, 0)
    g.reset()
    far = _ball()
    assert g.filter([far], {id(far): (90.0, 60.0)}, 1) == [far]
    off = BallPlausibilityGate(fps=50.0, max_speed_mps=0.0)
    off.update({"pitch_x": 10.0, "pitch_y": 10.0, "is_predicted": False}, 0)
    assert off.filter([far], {id(far): (90.0, 60.0)}, 1) == [far]
