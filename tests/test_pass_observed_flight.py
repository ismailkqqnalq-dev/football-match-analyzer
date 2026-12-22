"""
PASS_REQUIRE_OBSERVED_FLIGHT: topun uçuşta hiç görülmediği (krampona ışınlanma) geçiş pas sayılmaz.
"""

import numpy as np
import pandas as pd
import pytest

from config import config
from modules.match_analytics import MatchAnalyzer
from modules.pitch_orientation import is_flight_unobserved

FPS = 50.0


def _scene(flight: str, frame_step: int = 1) -> pd.DataFrame:
    """A1 (20,30) -> A2 (30,30), 10 m / 0,5 sn. flight: 'seen' | 'predicted' | 'missing'."""
    rows = []

    def add(f, tid, cls, x, pred=False):
        rows.append({
            "frame_idx": f, "timestamp_sec": f / FPS, "track_id": tid, "class_name": cls,
            "team": None if cls == "ball" else "Team A", "is_predicted": pred,
            "pixel_x": x * 10, "pixel_y": 300.0, "pitch_x": x, "pitch_y": 30.0,
            "on_pitch": True, "calib_reset": False,
        })

    for f in range(0, 75, frame_step):
        add(f, "A1", "player", 20.0)
        add(f, "A2", "player", 30.0)
        if f < 25 or f >= 50:
            add(f, "ball", "ball", 20.0 if f < 25 else 30.0)
        elif flight != "missing":
            add(f, "ball", "ball", 20.0 + 10.0 * (f - 25) / 25, pred=flight == "predicted")
    return pd.DataFrame(rows)


def _passes(df, fps=FPS):
    ma = MatchAnalyzer(df, fps=fps)
    timeline, _ = ma.compute_possession()
    rejected = []
    events = ma.detect_passes(timeline, rejected=rejected)["events"]
    return [(e["from_track_id"], e["to_track_id"]) for e in events], [r["reason"] for r in rejected]


def test_default_is_off_and_keeps_old_behaviour():
    assert config.PASS_REQUIRE_OBSERVED_FLIGHT is False
    assert _passes(_scene("missing"))[0] == [("A1", "A2")]


@pytest.mark.parametrize("flight,expected", [("seen", [("A1", "A2")]), ("missing", []), ("predicted", [])])
def test_only_observed_flight_counts_as_pass(monkeypatch, flight, expected):
    monkeypatch.setattr(config, "PASS_REQUIRE_OBSERVED_FLIGHT", True)
    events, reasons = _passes(_scene(flight))
    assert events == expected
    assert ("unobserved_flight" in reasons) == (not expected)


def test_skipped_frames_are_not_treated_as_missing_ball():
    """Kare atlamada arada işlenmiş kare yoksa 'top görülmedi' denemez."""
    observed = np.array([0, 10, 20])
    assert not is_flight_unobserved(10, 20, np.array([0, 10, 20]), observed, 4)
    assert is_flight_unobserved(10, 20, np.arange(21), observed, 4)
    assert not is_flight_unobserved(10, 20, np.arange(21), np.array([0, 10, 15, 20]), 4)
