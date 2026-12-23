"""
Metre modu ve pas başlangıcı testleri:
- Birkaç metreli satır bütün maçı metre moduna çevirmez (en az oran şartı)
- PASS_START_FROM_BALL_DEPARTURE: pas, top oyuncunun yanından ayrıldığında başlar (varsayılan kapalı)
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import config
from modules.match_analytics import MatchAnalyzer
from modules.ml_analyzer import MLAnalyzer

FPS = 25.0


def _row(f, tid, cls, team, x, y):
    return {
        "frame_idx": f, "timestamp_sec": round(f / FPS, 3), "track_id": tid, "class_name": cls,
        "team": team, "is_predicted": False, "pixel_x": x * 10.0, "pixel_y": y * 10.0,
        "pitch_x": x, "pitch_y": y, "on_pitch": True, "calib_reset": False,
    }


def _scene(hold_frames, unseen=(), passer_box_frames=10):
    """A1 (20,30) topu `hold_frames` kare ayağında tutar, sonra 20 m/sn ile C1'e (50,30) atar.

    A1'in kutusu yalnız ilk `passer_box_frames` karede vardır; `unseen` karelerinde top görünmez.
    """
    ball = [20.0] * hold_frames
    while ball[-1] < 50.0:
        ball.append(min(50.0, ball[-1] + 0.8))
    ball += [50.0] * 10
    rows = []
    for f, bx in enumerate(ball):
        rows.append(_row(f, "C1", "player", "Team A", 50.0, 30.0))
        rows.append(_row(f, "D1", "player", "Team B", 80.0, 10.0))
        if f < passer_box_frames:
            rows.append(_row(f, "A1", "player", "Team A", 20.0, 30.0))
        if f not in unseen:
            rows.append(_row(f, "ball", "ball", None, bx, 30.0))
    return pd.DataFrame(rows)


def _events(df, monkeypatch, enabled):
    monkeypatch.setattr(config, "PASS_START_FROM_BALL_DEPARTURE", enabled)
    an = MatchAnalyzer(df=df, fps=FPS)
    tl, _ = an.compute_possession()
    return an.detect_passes(tl)["events"]


# ---------------------------------------------------------------- metre modu oranı
@pytest.mark.parametrize("cls", [MatchAnalyzer, MLAnalyzer])
@pytest.mark.parametrize("kind", ["ball", "player"])
def test_single_metric_row_does_not_switch_match_to_metres(cls, kind):
    df = _scene(10)
    idx = df.index[df["class_name"] == kind]
    df.loc[idx[1:], ["pitch_x", "pitch_y"]] = np.nan
    an = cls(df=df, fps=FPS)
    assert an.is_calibrated is False
    assert an.has_pitch_players and an.has_pitch_ball  # "hiç var mı" bilgisi değişmez


@pytest.mark.parametrize("cls", [MatchAnalyzer, MLAnalyzer])
def test_mostly_metric_match_stays_in_metres(cls):
    df = _scene(10)
    idx = df.index[df["class_name"] == "ball"]
    df.loc[idx[: len(idx) // 5], ["pitch_x", "pitch_y"]] = np.nan
    assert cls(df=df, fps=FPS).is_calibrated is True


@pytest.mark.parametrize("cls", [MatchAnalyzer, MLAnalyzer])
def test_no_ball_rows_keeps_player_only_metres(cls):
    df = _scene(10)
    assert cls(df=df[df["class_name"] != "ball"].reset_index(drop=True), fps=FPS).is_calibrated is True


# ---------------------------------------------------------------- pasın başlangıç anı
def test_departure_rule_is_off_by_default():
    assert config.PASS_START_FROM_BALL_DEPARTURE is False


def test_resting_ball_pass_starts_when_ball_leaves(monkeypatch):
    # Pasörün kutusu 10. karede kayboluyor, top 60. kareye kadar yerinde duruyor
    df = _scene(60)
    old, new = (_events(df, monkeypatch, on) for on in (False, True))
    assert [(e["from_track_id"], e["to_track_id"]) for e in old] == [("A1", "C1")]
    assert old[0]["start_frame"] <= 12
    assert [(e["from_track_id"], e["to_track_id"]) for e in new] == [("A1", "C1")]
    assert abs(new[0]["start_frame"] - 59) <= 1
    assert new[0]["end_frame"] == old[0]["end_frame"]


def test_resting_ball_does_not_count_towards_max_gap(monkeypatch):
    # Kutu kaybından alışa 4 sn'den uzun; topun havada olduğu süre 1.5 sn
    df = _scene(95)
    assert _events(df, monkeypatch, False) == []
    ev = _events(df, monkeypatch, True)
    assert len(ev) == 1 and abs(ev[0]["start_frame"] - 94) <= 1


def test_dead_ball_resting_too_long_makes_no_pass(monkeypatch):
    assert _events(_scene(10 + int(6 * FPS)), monkeypatch, True) == []


def test_unseen_kick_moment_is_back_extrapolated_from_flight(monkeypatch):
    # Top 25. karede vuruluyor; 12-31 arası hiç görünmüyor
    df = _scene(25, unseen=range(12, 32), passer_box_frames=40)
    old, new = (_events(df, monkeypatch, on) for on in (False, True))
    assert old[0]["start_frame"] <= 12
    assert abs(new[0]["start_frame"] - 24) <= 1


def test_long_unseen_ball_is_not_bridged(monkeypatch):
    # 4 sn'den uzun süre hiç görülmeyen top için "yerinde duruyordu" denemez
    df = _scene(120, unseen=range(10, 125))
    assert _events(df, monkeypatch, True) == []


def test_normal_pass_start_is_unchanged(monkeypatch):
    df = _scene(20, passer_box_frames=100)
    old, new = (_events(df, monkeypatch, on) for on in (False, True))
    assert len(old) == len(new) == 1
    assert abs(old[0]["start_frame"] - new[0]["start_frame"]) <= 1
