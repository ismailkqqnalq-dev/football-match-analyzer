"""
Top kaybı ayak mesafesi (TURNOVER_MAX_TOUCH_DIST_M) ve olay yeniden koşturma betiği testleri.
"""

import json
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import config
from modules.match_analytics import MatchAnalyzer
from utils import replay_events

FPS = 25.0


def _scene(receiver_team, passer_gap=0.3, receiver_gap=0.3, metric=True):
    """A1 topu 10 kare tutar, 20 m/sn ile atar; top 50. metrede durur. *_gap: topun oyuncuya uzaklığı (m)."""
    ball = [20.0] * 10
    while ball[-1] < 50.0:
        ball.append(min(50.0, ball[-1] + 0.8))
    ball += [50.0] * 10
    rows = []
    for f, bx in enumerate(ball):
        for tid, cls, team, x, y in (
            ("A1", "player", "Team A", 20.0, 30.0 + passer_gap),
            ("R1", "player", receiver_team, 50.0, 30.0 + receiver_gap),
            ("C1", "player", "Team A", 0.0, 0.0),  # köşeler: piksel modunda saha ölçeği doğru çıksın
            ("C2", "player", "Team B", 105.0, 68.0),
            ("ball", "ball", None, bx, 30.0),
        ):
            rows.append({
                "frame_idx": f, "timestamp_sec": round(f / FPS, 3), "track_id": tid, "class_name": cls,
                "team": team, "is_predicted": False, "pixel_x": x * 10.0, "pixel_y": y * 10.0,
                "pitch_x": x if metric else None, "pitch_y": y if metric else None,
                "on_pitch": True, "calib_reset": False,
            })
    return pd.DataFrame(rows)


def _run(df, monkeypatch, limit, rejected=None):
    monkeypatch.setattr(config, "TURNOVER_MAX_TOUCH_DIST_M", limit)
    an = MatchAnalyzer(df=df, fps=FPS)
    timeline, _ = an.compute_possession()
    return an.detect_passes(timeline, rejected=rejected)


def test_rule_is_off_by_default():
    assert config.TURNOVER_MAX_TOUCH_DIST_M == 0.0


@pytest.mark.parametrize("gaps", [dict(receiver_gap=1.8), dict(passer_gap=1.8)])
def test_turnover_needs_ball_within_reach_of_both_players(monkeypatch, gaps):
    df = _scene("Team B", **gaps)
    assert _run(df, monkeypatch, 0.0)["total_turnovers"] == 1  # eski davranış
    rejected = []
    out = _run(df, monkeypatch, 1.0, rejected)
    assert out["total_turnovers"] == 0 and out["events"] == []
    assert out["team_stats"]["Team A"]["turnovers"] == 0
    assert [r["reason"] for r in rejected] == ["out_of_reach"]


@pytest.mark.parametrize("departure", [False, True])
def test_real_turnover_is_kept(monkeypatch, departure):
    monkeypatch.setattr(config, "PASS_START_FROM_BALL_DEPARTURE", departure)
    df = _scene("Team B")
    assert _run(df, monkeypatch, 1.0) == _run(df, monkeypatch, 0.0)
    assert _run(df, monkeypatch, 1.0)["total_turnovers"] == 1


def test_passes_are_never_removed(monkeypatch):
    df = _scene("Team A", passer_gap=1.8, receiver_gap=1.8)
    out = _run(df, monkeypatch, 1.0)
    assert out["total_completed_passes"] == 1
    assert out == _run(df, monkeypatch, 0.0)


def test_pixel_mode_is_unchanged(monkeypatch):
    df = _scene("Team B", receiver_gap=1.8, metric=False)
    out = _run(df, monkeypatch, 1.0)
    assert out["mode"] == "pixel_fallback" and out["total_turnovers"] == 1


def test_replay_reproduces_saved_events_and_applies_settings(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "TURNOVER_MAX_TOUCH_DIST_M", 0.0)
    _scene("Team B", receiver_gap=1.8).to_csv(tmp_path / "tracking_data.csv", index=False)
    summary = replay_events.replay(str(tmp_path), FPS)
    path = tmp_path / config.EXPORT_ANALYTICS_SUMMARY_FILENAME
    path.write_text(json.dumps(summary), encoding="utf-8")
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}

    assert replay_events.main(["--run", str(tmp_path), "--check"]) == 0
    assert "AYNI" in capsys.readouterr().out
    assert replay_events.main(["--run", str(tmp_path), "--check", "--set", "TURNOVER_MAX_TOUCH_DIST_M=1.0"]) == 1
    assert "FARKLI" in capsys.readouterr().out
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
    with pytest.raises(SystemExit):
        replay_events.main(["--run", str(tmp_path), "--set", "OLMAYAN_AYAR=1"])
