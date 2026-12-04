"""
Paket 4 (P4-1 ve P4-2) birim testleri:
- P4-1: Pas ve top kaybi olaylarinda koordinat, zaman, attack_dir ve normalize_to_attack_right
- P4-2: Pres, karsi pres, PPDA proxy ve top rakipteyken savunma hatti / kompaktlik
"""

import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import config
from modules.match_analytics import MatchAnalyzer
from modules.pitch_orientation import normalize_to_attack_right


def _make_row(
    frame_idx: int,
    track_id: str,
    class_name: str,
    team: str,
    x: float,
    y: float,
    fps: float = 25.0,
    calibrated: bool = True,
) -> dict:
    return {
        "frame_idx": frame_idx,
        "timestamp_sec": round(frame_idx / fps, 3),
        "track_id": track_id,
        "class_name": class_name,
        "team": team if class_name != "ball" else None,
        "is_predicted": False,
        "pixel_x": x * 10.0,
        "pixel_y": y * 10.0,
        "pitch_x": x if calibrated else float("nan"),
        "pitch_y": y if calibrated else float("nan"),
        "on_pitch": True,
        "calib_reset": False,
    }


def _build_two_half_tracking_df(fps: float = 25.0, calibrated: bool = True) -> pd.DataFrame:
    """
    Iki devreli (60 sn'den buyuk boslukla ayrilmis) sentetik takip verisi:
    - 1. devre (frame 0..54): Team A +x (+1, solda x=5..40), Team B -x (-1, sagda x=55..100)
      * Pas 1: A1 (25, 20) -> A2 (40, 30) [~28 m/s]
      * Top kaybi 1: A2 (40, 30) -> B1 (55, 40) [~24 m/s]
    - 2. devre (frame 2000..2029): taraflar ters (Team A -1, Team B +1)
      * Pas 2: A1 (80, 48) -> A2 (65, 38) [~28 m/s]
    """
    rows = []
    # --- 1. Devre ---
    for f in range(55):
        rows.append(_make_row(f, "A_gk", "goalkeeper", "Team A", 5.0, 34.0, fps, calibrated))
        rows.append(_make_row(f, "B_gk", "goalkeeper", "Team B", 100.0, 34.0, fps, calibrated))
        rows.append(_make_row(f, "A1", "player", "Team A", 25.0, 20.0, fps, calibrated))
        rows.append(_make_row(f, "A2", "player", "Team A", 40.0, 30.0, fps, calibrated))
        rows.append(_make_row(f, "B1", "player", "Team B", 55.0, 40.0, fps, calibrated))

        if f <= 5:
            bx, by = 25.0, 20.0
        elif f < 21:
            frac = (f - 5) / 16.0
            bx, by = 25.0 + frac * 15.0, 20.0 + frac * 10.0
        elif f <= 27:
            bx, by = 40.0, 30.0
        elif f < 46:
            frac = (f - 27) / 19.0
            bx, by = 40.0 + frac * 15.0, 30.0 + frac * 10.0
        else:
            bx, by = 55.0, 40.0
        rows.append(_make_row(f, "ball", "ball", "Team A", bx, by, fps, calibrated))

    # --- 2. Devre (halftime gap > 60 sn = > 1500 kare; A artik -x, B artik +x) ---
    for f in range(2000, 2030):
        rows.append(_make_row(f, "A_gk", "goalkeeper", "Team A", 100.0, 34.0, fps, calibrated))
        rows.append(_make_row(f, "B_gk", "goalkeeper", "Team B", 5.0, 34.0, fps, calibrated))
        rows.append(_make_row(f, "A1", "player", "Team A", 80.0, 48.0, fps, calibrated))
        rows.append(_make_row(f, "A2", "player", "Team A", 65.0, 38.0, fps, calibrated))
        rows.append(_make_row(f, "B1", "player", "Team B", 30.0, 28.0, fps, calibrated))

        if f <= 2005:
            bx, by = 80.0, 48.0
        elif f < 2021:
            frac = (f - 2005) / 16.0
            bx, by = 80.0 - frac * 15.0, 48.0 - frac * 10.0
        else:
            bx, by = 65.0, 38.0
        rows.append(_make_row(f, "ball", "ball", "Team A", bx, by, fps, calibrated))

    return pd.DataFrame(rows)


def test_p4_1_normalize_to_attack_right_both_directions():
    assert normalize_to_attack_right(20.0, 15.0, 1) == (20.0, 15.0)
    assert normalize_to_attack_right(20.0, 15.0, "+x") == (20.0, 15.0)
    nx, ny = normalize_to_attack_right(20.0, 15.0, -1)
    assert nx == pytest.approx(config.PITCH_LENGTH_M - 20.0)
    assert ny == pytest.approx(config.PITCH_WIDTH_M - 15.0)
    nx_str, ny_str = normalize_to_attack_right(80.0, 50.0, "-x")
    assert nx_str == pytest.approx(25.0)
    assert ny_str == pytest.approx(18.0)
    assert normalize_to_attack_right(None, 10.0, 1) == (None, None)
    assert normalize_to_attack_right(10.0, float("nan"), -1) == (None, None)


def test_p4_1_pass_and_turnover_events_include_coords_times_and_two_half_attack_dir():
    df = _build_two_half_tracking_df(fps=25.0, calibrated=True)
    analyzer = MatchAnalyzer(df, fps=25.0)
    timeline_df, _ = analyzer.compute_possession()
    pass_res = analyzer.detect_passes(timeline_df)

    events = pass_res["events"]
    assert len(events) == 3

    # 1. devre isabetli pas: A1 -> A2
    p1 = events[0]
    assert p1["event_type"] == "completed_pass"
    assert p1["from_team"] == "Team A"
    assert p1["start_x"] == pytest.approx(25.0)
    assert p1["start_y"] == pytest.approx(20.0)
    assert p1["end_x"] == pytest.approx(40.0)
    assert p1["end_y"] == pytest.approx(30.0)
    assert p1["start_time_sec"] == pytest.approx(p1["start_frame"] / 25.0, abs=0.002)
    assert p1["end_time_sec"] == pytest.approx(p1["end_frame"] / 25.0, abs=0.002)
    assert p1["attack_dir"] == 1

    # 1. devre top kaybi: A2 -> B1 (kaybin ulastigi nokta B1 konumu)
    t1 = events[1]
    assert t1["event_type"] == "turnover"
    assert t1["from_team"] == "Team A"
    assert t1["to_team"] == "Team B"
    assert t1["start_x"] == pytest.approx(40.0)
    assert t1["start_y"] == pytest.approx(30.0)
    assert t1["end_x"] == pytest.approx(55.0)
    assert t1["end_y"] == pytest.approx(40.0)
    assert t1["attack_dir"] == 1

    # 2. devre isabetli pas: taraf degisti -> Team A artik -1 yonune hucum ediyor
    p2 = events[2]
    assert p2["event_type"] == "completed_pass"
    assert p2["from_team"] == "Team A"
    assert p2["start_x"] == pytest.approx(80.0)
    assert p2["start_y"] == pytest.approx(48.0)
    assert p2["end_x"] == pytest.approx(65.0)
    assert p2["end_y"] == pytest.approx(38.0)
    assert p2["attack_dir"] == -1

    # Soldan saga normalize edilince 2. devre pasi da ileri (+x) gider
    nsx, nsy = normalize_to_attack_right(p2["start_x"], p2["start_y"], p2["attack_dir"])
    nex, ney = normalize_to_attack_right(p2["end_x"], p2["end_y"], p2["attack_dir"])
    assert nex > nsx
    assert nsx == pytest.approx(25.0)
    assert nsy == pytest.approx(20.0)
    assert nex == pytest.approx(40.0)
    assert ney == pytest.approx(30.0)


def test_p4_1_uncalibrated_events_keep_coords_and_attack_dir_none():
    df = _build_two_half_tracking_df(fps=25.0, calibrated=False)
    analyzer = MatchAnalyzer(df, fps=25.0)
    assert analyzer.is_calibrated is False
    timeline_df, _ = analyzer.compute_possession()
    pass_res = analyzer.detect_passes(timeline_df)

    # Piksel modunda olay uretilse bile metre koordinati ve attack_dir kesinlikle None olmali
    assert len(pass_res["events"]) >= 1
    for ev in pass_res["events"]:
        assert ev["start_x"] is None
        assert ev["start_y"] is None
        assert ev["end_x"] is None
        assert ev["end_y"] is None
        assert ev["attack_dir"] is None
        assert ev["start_time_sec"] == pytest.approx(ev["start_frame"] / 25.0, abs=0.002)
        assert ev["end_time_sec"] == pytest.approx(ev["end_frame"] / 25.0, abs=0.002)


# ------------------------------------------------------------------
# P4-2: Pres, karsi pres, PPDA proxy ve savunma hatti / kompaktlik
# ------------------------------------------------------------------

def test_p4_2_pressing_radius_dedup_and_won_outcome():
    """3 m icine giren rakip pres sayilir, 4 m'deki sayilmaz, ayni periyotta tekrar sayilmaz."""
    fps = 25.0
    rows = []
    # 0..10: A1 topa sahip (30, 34). B1 f=2..6 arasi 2.0 m mesafede -> 1 pres!
    # B2 tum periyotta 4.0 m mesafede -> 0 pres!
    # f=11..15: top B1'e geciyor (36, 34) -> 3 sn penceresinde B kazandi (outcome="won")
    for f in range(16):
        rows.append(_make_row(f, "A_gk", "goalkeeper", "Team A", 5.0, 34.0, fps, True))
        rows.append(_make_row(f, "B_gk", "goalkeeper", "Team B", 100.0, 34.0, fps, True))
        a1_x = 30.0 if f <= 10 else 25.0
        rows.append(_make_row(f, "A1", "player", "Team A", a1_x, 34.0, fps, True))
        b1_x = 32.0 if 2 <= f <= 10 else 36.0
        rows.append(_make_row(f, "B1", "player", "Team B", b1_x, 34.0, fps, True))
        rows.append(_make_row(f, "B2", "player", "Team B", 30.0, 38.0, fps, True))  # hep 4.0 m
        if f <= 6:
            bx = 30.0
        elif f <= 10:
            bx = 30.0 + ((f - 6) / 5.0) * 6.0
        else:
            bx = 36.0
        rows.append(_make_row(f, "ball", "ball", "Team A", bx, 34.0, fps, True))

    analyzer = MatchAnalyzer(pd.DataFrame(rows), fps=fps)
    tl, _ = analyzer.compute_possession()
    ps = analyzer.detect_passes(tl)
    pr = analyzer.compute_pressing(tl, ps)

    assert pr["status"] == "ok"
    assert "ppda_note" in pr and "faul" in pr["ppda_note"].lower()
    # Yalnizca B1 bir kez sayilmali (A1 spell'inde B2 4 m'de oldugu icin haric)
    assert len(pr["events"]) == 1
    ev = pr["events"][0]
    assert ev["track_id"] == "B1"
    assert ev["team"] == "Team B"
    assert ev["frame_idx"] == 2
    assert ev["outcome"] == "won"
    assert pr["team_stats"]["Team B"]["pressures"] == 1
    assert pr["team_stats"]["Team B"]["pressures_won"] == 1
    assert pr["team_stats"]["Team B"]["press_success_pct"] == 100.0


def test_p4_2_counterpress_window_and_ppda_proxy():
    """Top kaybi sonrasi 5 sn icinde pres varsa karsi pres sayilir, disindaki sayilmaz; PPDA ilk %60'ta hesaplanir."""
    fps = 10.0
    rows = []
    # f=0..5: A1 (30, 34) -> f=6..15 top A2 (45, 34)'ye gider (isabetli pas #1, Team A ilk %60 bolgesinde)
    # f=16..21: A2 tutar -> f=22..32 top B1 (55, 34)'e gider -> turnover (end_frame=33)
    # f=40..44 (loss + 0.7s <= 5s): A2, B1'e 2 m yaklasir -> karsi pres #1 (is_counterpress=True, outcome="won")
    # f=45..52: top A2'de -> f=53..120: top B1 (55, 34)'te (yeni kayip yok, B1 kontrolu)
    # f=115..120: B1 hala tutuyor ama A2 yaklasirsa bu ilk turnover'dan > 5s sonra oldugu icin counterpress sayilmaz
    for f in range(125):
        rows.append(_make_row(f, "A_gk", "goalkeeper", "Team A", 5.0, 34.0, fps, True))
        rows.append(_make_row(f, "B_gk", "goalkeeper", "Team B", 100.0, 34.0, fps, True))
        rows.append(_make_row(f, "A1", "player", "Team A", 20.0, 34.0 if f > 10 else 34.0, fps, True))
        # A2: f=39..44'te B1'e (55, 32) yanasip pres yapar, f>=55'te uzaklasir, f=115..120'de gec pres
        if 39 <= f <= 44:
            a2_x, a2_y = 55.0, 32.0
        elif 115 <= f <= 120:
            a2_x, a2_y = 55.0, 32.0
        elif f >= 55:
            a2_x, a2_y = 40.0, 34.0
        elif f <= 38:
            a2_x, a2_y = 45.0, 34.0
        else:
            a2_x, a2_y = 55.0, 32.0
        rows.append(_make_row(f, "A2", "player", "Team A", a2_x, a2_y, fps, True))
        b1_x = 85.0 if f < 22 else 55.0
        rows.append(_make_row(f, "B1", "player", "Team B", b1_x, 34.0, fps, True))

        if f <= 5:
            bx, by = 20.0, 34.0
        elif f < 16:
            frac = (f - 5) / 11.0
            bx, by = 20.0 + frac * 25.0, 34.0
        elif f <= 21:
            bx, by = 45.0, 34.0
        elif f < 33:
            frac = (f - 21) / 12.0
            bx, by = 45.0 + frac * 10.0, 34.0
        elif f <= 44:
            bx, by = 55.0, 34.0
        elif f <= 52:
            bx, by = 55.0, 32.0
        elif f <= 58:
            frac = (f - 52) / 6.0
            bx, by = 55.0, 32.0 + frac * 2.0
        else:
            bx, by = 55.0, 34.0
        rows.append(_make_row(f, "ball", "ball", "Team A", bx, by, fps, True))

    analyzer = MatchAnalyzer(pd.DataFrame(rows), fps=fps)
    tl, _ = analyzer.compute_possession()
    ps = analyzer.detect_passes(tl)
    pr = analyzer.compute_pressing(tl, ps)
    shape = analyzer.compute_team_shape(timeline_df=tl)

    assert pr["status"] == "ok"
    assert pr["team_stats"]["Team A"]["counterpress_count"] == 1
    assert pr["team_stats"]["Team A"]["counterpress_successful"] == 1
    assert pr["team_stats"]["Team A"]["counterpress_success_pct"] == 100.0
    cp_events_a = [e for e in pr["events"] if e["is_counterpress"] and e["team"] == "Team A"]
    non_cp_late = [e for e in pr["events"] if e["team"] == "Team A" and e["frame_idx"] >= 110]
    assert len(cp_events_a) == 1
    assert len(non_cp_late) == 1
    assert not non_cp_late[0]["is_counterpress"]
    # Team A'nin kendi ilk %60 bolgesinde 1 isabetli pasi (20 -> 45) ve 1 top kaybi (45 -> 55) var
    b_stats = pr["team_stats"]["Team B"]
    assert b_stats["opp_passes_in_zone"] >= 1
    assert b_stats["def_actions_in_zone"] >= 1
    assert b_stats["ppda_proxy"] is not None

    ta_shape = shape["teams"]["Team A"]
    assert ta_shape["compactness_area_m2"] == pytest.approx(round(ta_shape["depth"] * ta_shape["width"], 2))
    assert ta_shape["out_of_possession_defensive_line_m"] is not None


def test_p4_2_pressing_not_calibrated_returns_status_only():
    df = _build_two_half_tracking_df(fps=25.0, calibrated=False)
    analyzer = MatchAnalyzer(df, fps=25.0)
    tl, _ = analyzer.compute_possession()
    ps = analyzer.detect_passes(tl)
    pr = analyzer.compute_pressing(tl, ps)

    assert pr["status"] == "not_calibrated"
    assert "events" not in pr
    assert "team_stats" not in pr

