"""
Tek dokunuş (yön kırılması) pas kuralı testleri:
- Kural KAPALIYKEN çıktı eski kodla birebir aynı (GOLDEN: kuralsız kodla üretildi)
- A->B->C tek dokunuşta açıkken 2 pas, kapalıyken eski davranış (A->C tek pas)
- Top oyuncunun yanından yön değiştirmeden geçerse dokunuş yok
- Top tahmini (is_predicted) karelerinde yön hesabına güvenilmez
- export_pass_candidates: değerlendirme (precision/recall, eşik önerisi) ve aday seçimi
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import config
from modules.match_analytics import MatchAnalyzer
from modules.pitch_orientation import detect_ball_direction_breaks
from utils import export_pass_candidates as epc

FPS = 25.0

# Kural eklenmeden önceki kodla (git HEAD) bu sentetik sahneden üretilen olaylar
GOLDEN_TIMELINE_COLUMNS = [
    "frame_idx", "timestamp_sec", "ball_x", "ball_y", "raw_track_id", "raw_team",
    "nearest_dist", "smoothed_track_id", "smoothed_team",
]
GOLDEN_TOUCH_EVENTS = [("completed_pass", "A1", "C1", 7, 63)]
GOLDEN_STRAIGHT_EVENTS = [("completed_pass", "A1", "C1", 7, 57)]


def _row(f, tid, cls, team, x, y, pred=False):
    return {
        "frame_idx": f, "timestamp_sec": round(f / FPS, 3), "track_id": tid, "class_name": cls,
        "team": team if cls != "ball" else None, "is_predicted": pred,
        "pixel_x": x * 10.0, "pixel_y": y * 10.0, "pitch_x": x, "pitch_y": y,
        "on_pitch": True, "calib_reset": False,
    }


def _scene(b_x: float = 40.0, b_y: float = 30.3, turn: bool = True, predicted_apex: bool = False) -> pd.DataFrame:
    """
    A1 (20,30) topu tutar, 20 m/sn'lik pas B'nin yanından geçer, C1 (40,55) alır.
    turn=True : top B'nin yanında dik açıyla C1'e döner (tek dokunuş).
    turn=False: top B'nin yanından yön değiştirmeden düz geçer (C1 ileride, düz hatta).
    predicted_apex=True: B'nin yanındaki kareler Kalman tahmini olarak işaretlenir.
    Hızlı top (> 15 m/sn) yalnızca apeks karesinde kontrol verir; 5 karelik yumuşatma ve
    minimum süre filtresi bu tek kareyi eler (eski davranış).
    """
    rows = []
    c_pos = (40.0, 55.0) if turn else (60.0, 30.0)
    ball = [(20.0, 30.0)] * 8
    k = 1
    while 20.0 + 0.8 * k <= 40.0 + 1e-9:
        ball.append((20.0 + 0.8 * k, 30.0))
        k += 1
    if turn:
        k = 1
        while 30.0 + 0.8 * k <= c_pos[1] + 1e-9:
            ball.append((40.0, 30.0 + 0.8 * k))
            k += 1
    else:
        k = 1
        while 40.0 + 0.8 * k <= c_pos[0] + 1e-9:
            ball.append((40.0 + 0.8 * k, 30.0))
            k += 1
    ball += [ball[-1]] * 10
    for f, (bx, by) in enumerate(ball):
        rows.append(_row(f, "A_gk", "goalkeeper", "Team A", 5.0, 34.0))
        rows.append(_row(f, "B_gk", "goalkeeper", "Team B", 100.0, 34.0))
        rows.append(_row(f, "A1", "player", "Team A", 20.0, 30.0))
        rows.append(_row(f, "B1", "player", "Team A", b_x, b_y))
        rows.append(_row(f, "C1", "player", "Team A", c_pos[0], c_pos[1]))
        rows.append(_row(f, "D1", "player", "Team B", 80.0, 10.0))
        pred = predicted_apex and abs(bx - 40.0) <= 3.0 and abs(by - 30.0) <= 3.0
        rows.append(_row(f, "ball", "ball", "Team A", bx, by, pred=pred))
    return pd.DataFrame(rows)


def _run(df: pd.DataFrame, enabled: bool):
    old = getattr(config, "PASS_DIRECTION_BREAK_ENABLED", False)
    config.PASS_DIRECTION_BREAK_ENABLED = enabled
    try:
        an = MatchAnalyzer(df=df, fps=FPS)
        tl, _ = an.compute_possession()
        ps = an.detect_passes(tl)
        return an, tl, ps
    finally:
        config.PASS_DIRECTION_BREAK_ENABLED = old


def _ev(ps):
    return [(e["event_type"], e["from_track_id"], e["to_track_id"], e["start_frame"], e["end_frame"]) for e in ps["events"]]


def test_default_config_is_off():
    assert config.PASS_DIRECTION_BREAK_ENABLED is False


def test_disabled_output_identical_to_old_code():
    _, tl, ps = _run(_scene(), enabled=False)
    assert list(tl.columns) == GOLDEN_TIMELINE_COLUMNS  # touch_source sütunu yok
    assert _ev(ps) == GOLDEN_TOUCH_EVENTS
    assert all("detection" not in e for e in ps["events"])
    assert ps["total_completed_passes"] == 1


def test_disabled_equals_default_config_run():
    df = _scene()
    an = MatchAnalyzer(df=df, fps=FPS)  # config varsayılanı (kapalı)
    tl0, _ = an.compute_possession()
    ps0 = an.detect_passes(tl0)
    _, tl1, ps1 = _run(df, enabled=False)
    pd.testing.assert_frame_equal(tl0, tl1)
    assert ps0 == ps1


def test_single_touch_gives_two_passes_when_enabled():
    an, tl, ps = _run(_scene(), enabled=True)
    assert _ev(ps)[0][:3] == ("completed_pass", "A1", "B1")
    assert [e[:3] for e in _ev(ps)] == [("completed_pass", "A1", "B1"), ("completed_pass", "B1", "C1")]
    assert ps["total_completed_passes"] == 2
    assert all(e["detection"] == "direction_break" for e in ps["events"])
    assert (tl["touch_source"] == "direction_break").sum() == 1
    touch = an._last_direction_break_info[0]
    assert touch["track_id"] == "B1" and touch["applied"] is True
    assert touch["angle_deg"] == pytest.approx(90.0, abs=1.0)
    assert touch["dist"] <= config.PASS_DIRECTION_BREAK_MAX_DIST_M


def test_ball_passing_by_without_direction_change_has_no_touch():
    an, tl, ps = _run(_scene(turn=False), enabled=True)
    assert an._last_direction_break_info == []
    assert _ev(ps) == GOLDEN_STRAIGHT_EVENTS
    assert all(e["detection"] == "possession" for e in ps["events"])
    _, _, ps_off = _run(_scene(turn=False), enabled=False)
    assert _ev(ps_off) == GOLDEN_STRAIGHT_EVENTS


def test_far_player_is_not_touch():
    an, _, ps = _run(_scene(b_y=34.0), enabled=True)  # 4 m uzakta: dokunuş mesafesi dışında
    assert an._last_direction_break_info == []
    assert ps["total_completed_passes"] == 1


def test_predicted_ball_frames_do_not_define_direction():
    an, _, ps = _run(_scene(predicted_apex=True), enabled=True)
    assert an._last_direction_break_info == []
    assert all(e.get("detection") != "direction_break" for e in ps["events"])


def test_detector_is_fps_independent():
    # Aynı fiziksel yörünge 50 fps'te de aynı dokunuşu bulmalı (pencere sn cinsinden)
    n = 60
    fps = 50.0
    fids = np.arange(n, dtype=np.int64)
    t = fids / fps
    xs = np.where(t < 0.6, 10.0 * t, 6.0)
    ys = np.where(t < 0.6, 0.0, 10.0 * (t - 0.6))
    dists = np.where(np.abs(t - 0.6) < 0.1, 0.4, 5.0)
    codes = np.where(dists < 1.0, 3, -1).astype(np.int32)
    out = detect_ball_direction_breaks(
        fids, xs, ys, np.zeros(n, dtype=np.uint8), dists, codes, np.ones(n, dtype=bool), fps
    )
    assert len(out) == 1
    assert out[0]["code"] == 3 and out[0]["angle_deg"] == pytest.approx(90.0, abs=2.0)


# ----------------------------------------------------------------------
# export_pass_candidates
# ----------------------------------------------------------------------
def _cand_df(rows):
    base = {c: "" for c in epc.COLUMNS}
    return pd.DataFrame([{**base, **r} for r in rows])


def test_evaluate_precision_recall_and_threshold_suggestion():
    rows = []
    # Sistemin saydığı 4 pas: 3 gerçek, 1 sahte
    for lab in ("evet", "evet", "evet", "hayır"):
        rows.append({"candidate_type": "ball_missing", "system_counted": "evet", "human_label": lab})
    # Sistemin kaçırdığı gerçek pas (aday havuzunda): kural bulamıyor
    rows.append({"candidate_type": "filtered_short", "system_counted": "hayır", "human_label": "evet"})
    # Yön kırılması: büyük açı + yakın = gerçek, küçük açı + uzak = sahte
    for ang, dist, lab in [(80, 0.5, "evet"), (90, 0.8, "evet"), (70, 0.7, "evet"),
                           (120, 1.0, "evet"), (30, 1.9, "hayır"), (35, 1.8, "hayır")]:
        rows.append({"candidate_type": "direction_break", "system_counted": "hayır",
                     "angle_change_deg": ang, "dist_to_player_m": dist, "human_label": lab})
    rows.append({"candidate_type": "direction_break", "system_counted": "hayır", "human_label": ""})  # etiketsiz
    res = epc.evaluate_labels(_cand_df(rows))

    assert res["labeled_rows"] == 11
    cur = res["current_system"]
    assert (cur["tp"], cur["fp"], cur["fn"]) == (3, 1, 5)
    assert cur["precision"] == pytest.approx(0.75)
    assert cur["recall"] == pytest.approx(3 / 8)
    on = res["rule_on"]
    assert (on["tp"], on["fp"], on["fn"]) == (7, 3, 1)
    assert on["precision"] == pytest.approx(0.7)
    assert on["recall"] == pytest.approx(7 / 8)
    sug = res["threshold_suggestion"]
    ang, dist = sug["PASS_DIRECTION_BREAK_MIN_ANGLE_DEG"], sug["PASS_DIRECTION_BREAK_MAX_DIST_M"]
    # Öneri 4 gerçek dokunuşu tutmalı, iki sahteyi (30/1.9 ve 35/1.8) elemeli
    assert ang <= 70 and dist >= 1.0
    assert not (30 >= ang and 1.9 <= dist) and not (35 >= ang and 1.8 <= dist)


def test_evaluate_without_labels_does_not_crash():
    res = epc.evaluate_labels(_cand_df([{"candidate_type": "ball_missing", "system_counted": "evet"}]))
    assert res["labeled_rows"] == 0


def test_select_keeps_all_focus_rows_and_is_deterministic():
    n = 100
    pool = pd.DataFrame({
        "start_sec": np.linspace(0, 590, n),
        "end_sec": np.linspace(1, 591, n),
        "candidate_type": [epc.TYPES[i % 3] for i in range(n)],
    })
    pool.loc[40:44, "start_sec"] = [375.0, 376.0, 377.5, 378.0, 379.9]
    a = epc.select_candidates(pool, target_rows=30, focus=(375.0, 380.0))
    b = epc.select_candidates(pool, target_rows=30, focus=(375.0, 380.0))
    assert a.index.tolist() == b.index.tolist()
    focus_idx = pool.index[(pool.start_sec >= 375) & (pool.start_sec <= 380)]
    assert set(focus_idx).issubset(set(a.index))
    assert 25 <= len(a) <= 40
    assert set(a.candidate_type) == set(epc.TYPES)


def test_build_candidates_flags_direction_break_vs_system(tmp_path):
    pool = epc.build_candidates(_scene(), FPS)
    d = pool[pool.candidate_type == epc.TYPE_DIRECTION]
    assert len(d) == 2
    assert set(d.system_counted) == {"hayır"}  # eski sistem A->B ve B->C'yi saymıyordu
    assert d.angle_change_deg.notna().all() and d.dist_to_player_m.notna().all()
    out = tmp_path / "c.csv"
    epc.write_csv(pool, str(out))
    got = pd.read_csv(out, encoding="utf-8-sig")
    assert list(got.columns) == epc.COLUMNS
    assert got.human_label.isna().all() and got.human_note.isna().all()
    assert got.start_sec.is_monotonic_increasing
