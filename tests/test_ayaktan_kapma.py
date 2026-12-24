"""Ayaktan kapılan top (TURNOVER_STEAL_MIN_HOLD_SEC): 2 m'den az giden topla el değiştirme."""

import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import config
from modules.match_analytics import MatchAnalyzer

FPS = 25.0


def _run(monkeypatch, hold, before=1.0, after=1.0, taker_team="Team B"):
    """Top yerinde durur; A1 `before` sn, sonra R1 `after` sn topun dibindedir, uzaktaki oyuncu 20 m ötededir."""
    monkeypatch.setattr(config, "TURNOVER_STEAL_MIN_HOLD_SEC", hold)
    n1, n2 = int(before * FPS), int(after * FPS)
    rows = []
    for f in range(n1 + n2):
        a_has = f < n1
        for tid, cls, team, x in (
            ("A1", "player", "Team A", 50.3 if a_has else 70.0),
            ("R1", "player", taker_team, 30.0 if a_has else 49.7),
            ("ball", "ball", None, 50.0),
        ):
            rows.append({
                "frame_idx": f, "timestamp_sec": round(f / FPS, 3), "track_id": tid, "class_name": cls,
                "team": team, "is_predicted": False, "pixel_x": x * 10.0, "pixel_y": 300.0,
                "pitch_x": x, "pitch_y": 30.0, "on_pitch": True, "calib_reset": False,
            })
    an = MatchAnalyzer(df=pd.DataFrame(rows), fps=FPS)
    timeline, _ = an.compute_possession()
    return an.detect_passes(timeline)


def test_rule_is_off_by_default():
    assert config.TURNOVER_STEAL_MIN_HOLD_SEC == 0.0


def test_steal_is_turnover_only_when_enabled(monkeypatch):
    assert _run(monkeypatch, 0.0)["events"] == []
    out = _run(monkeypatch, 0.5)
    assert out["total_turnovers"] == 1 and out["total_completed_passes"] == 0
    assert (out["events"][0]["from_track_id"], out["events"][0]["to_track_id"]) == ("A1", "R1")
    assert out["team_stats"]["Team A"]["turnovers"] == 1


@pytest.mark.parametrize("times", [dict(before=0.3), dict(after=0.3)])
def test_brief_contact_is_not_a_steal(monkeypatch, times):
    assert _run(monkeypatch, 0.5, **times)["events"] == []


def test_teammate_exchange_is_unchanged(monkeypatch):
    assert _run(monkeypatch, 0.5, taker_team="Team A")["events"] == []
