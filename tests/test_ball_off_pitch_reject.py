"""
test_ball_off_pitch_reject.py
-----------------------------
PerspectiveTransformer.drop_off_pitch_balls: saha çizgisinin ötesine düşen sahte
top adaylarının (ör. kale arkasındaki sabit işaret) takipçiye girmeden elenmesi.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import config
from modules.perspective_transformer import PerspectiveTransformer
from modules.tracker import BallTracker


def _det(cls, foot_x, foot_y, conf=0.5):
    # Ayak noktası = bbox alt-orta; 1 piksel = 0,1 m ölçekli homografi kullanılır.
    return {"class_name": cls, "confidence": conf,
            "bbox": [foot_x - 4.0, foot_y - 8.0, foot_x + 4.0, foot_y]}


def _transformer():
    tr = PerspectiveTransformer(quiet=True)
    assert tr.set_homography(np.diag([0.1, 0.1, 1.0]))
    return tr


def test_drops_only_balls_beyond_margin():
    tr = _transformer()
    real = _det("ball", 500.0, 300.0)            # (50, 30) m: saha içi
    near_line = _det("ball", 1060.0, 300.0)      # 106,0 m: çizgiden 1 m öte, tutulur
    fake = _det("ball", 1075.0, 410.0)           # 107,5 m: kale arkası, elenir
    player_out = _det("player", 1100.0, 300.0)   # oyuncular hiç elenmez
    dets = [real, near_line, fake, player_out]
    out = tr.drop_off_pitch_balls(dets, margin_m=1.5)
    assert out == [real, near_line, player_out]
    assert "pitch_x" not in real  # girdi tespitlerine alan eklenmez


def test_disabled_or_uncalibrated_keeps_list():
    dets = [_det("ball", 1075.0, 410.0)]
    assert _transformer().drop_off_pitch_balls(dets, margin_m=-1.0) is dets
    assert PerspectiveTransformer(quiet=True).drop_off_pitch_balls(dets, margin_m=1.5) is dets


def test_fake_no_longer_steals_real_ball(monkeypatch):
    """Sahte aday daha güvenliyken bile filtre sonrası takipçi gerçek topu seçer."""
    monkeypatch.setattr(config, "BALL_OFF_PITCH_REJECT_MARGIN_M", 1.5, raising=False)
    tr = _transformer()
    bt = BallTracker()
    real = _det("ball", 500.0, 300.0, conf=0.30)
    fake = _det("ball", 1075.0, 410.0, conf=0.60)
    assert bt.update([real, fake])["bbox"] == fake["bbox"]  # filtresiz: sahte kazanır
    bt.reset()
    picked = bt.update(tr.drop_off_pitch_balls([real, fake]))
    assert picked["bbox"] == real["bbox"]
