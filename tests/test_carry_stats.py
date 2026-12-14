"""
Top taşıma (ball carry — yaklaşık) metriği (`modules/carry_stats.py`) testleri:
- Taşıma tanımı (en az mesafe, en az süre) ve eşik sınırları
- Top sıçraması filtresi (net hız, adım sıçraması, süreksizlik)
- Kontrol boşluğunda taşımanın bölünmesi
- Progresif / son 1/3 / ceza sahası sınıflandırması ve hücum yönü simetrisi
- "Veri yok" durumları (yön bilinmiyor, taşıma yok, kalibrasyon yok)
- MatchAnalyzer.export_all() ve rapor payload'ı / HTML şablonu entegrasyonu
- Aday dışa aktarma aracı (en uzun / en kısa / rastgele seçimi)
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import config
from modules.carry_stats import (
    compute_ball_carries,
    estimate_carry_touches,
    load_carry_thresholds,
)
from modules.match_analytics import MatchAnalyzer
from modules.report.builder import build_match_report, build_report_payload
from utils.export_carry_candidates import (
    CSV_COLUMNS,
    candidates_to_dataframe,
    select_carry_candidates,
)

FPS = 25.0


def _timeline(path, track="7", start_frame=0):
    """`path`: her kare için (x, y) topu; hepsi `track` oyuncusunun kontrolünde."""
    rows = [
        {
            "frame_idx": start_frame + i,
            "ball_x": x,
            "ball_y": y,
            "smoothed_track_id": track,
            "smoothed_team": "Team A",
        }
        for i, (x, y) in enumerate(path)
    ]
    return pd.DataFrame(rows)


def _line(x0, y0, x1, y1, seconds, fps=FPS):
    n = int(round(seconds * fps)) + 1
    return [
        (x0 + (x1 - x0) * i / (n - 1), y0 + (y1 - y0) * i / (n - 1))
        for i in range(n)
    ]


def _spells_from(tl, team="Team A", track="7"):
    return [{
        "track_id": track,
        "team": team,
        "start_frame": int(tl["frame_idx"].iloc[0]),
        "end_frame": int(tl["frame_idx"].iloc[-1]),
    }]


def _run(path, team="Team A", attack_dir=1, **kw):
    tl = _timeline(path)
    return compute_ball_carries(
        tl,
        _spells_from(tl, team=team),
        FPS,
        attack_dir_fn=(lambda t, f: attack_dir),
        **kw,
    )


# ------------------------------------------------------------------
# 1. Tanım ve eşikler
# ------------------------------------------------------------------

def test_basic_carry_counted_with_distance_and_fields():
    res = _run(_line(40.0, 34.0, 46.0, 34.0, 2.0))
    assert res["status"] == "ok"
    assert res["approximate"] is True
    assert "yaklaşık" in res["note"].lower()
    st = res["team_stats"]["Team A"]
    assert st["carries"] == 1
    assert st["total_distance_m"] == 6.0
    assert st["avg_distance_m"] == 6.0
    ev = res["events"][0]
    assert ev["track_id"] == "7" and ev["team"] == "Team A"
    assert ev["distance_m"] == 6.0
    assert ev["duration_sec"] == 2.0
    assert ev["start_time_sec"] == 0.0 and ev["end_time_sec"] == 2.0
    assert res["team_stats"]["Team B"]["carries"] == 0


def test_min_distance_threshold_boundary():
    # 4,9 m taşıma sayılmaz; 5,0 m sayılır (>=)
    short = _run(_line(40.0, 34.0, 44.9, 34.0, 1.5))
    assert short["team_stats"]["Team A"]["carries"] == 0
    assert short["coverage"]["rejected"]["short_distance"] == 1
    ok = _run(_line(40.0, 34.0, 45.0, 34.0, 1.5))
    assert ok["team_stats"]["Team A"]["carries"] == 1


def test_min_duration_threshold_boundary(monkeypatch):
    # 5,0 m / 0,48 sn = 10,4 m/sn -> hız tavanını aşmasın diye 4,8 m / 0,48 sn = 10,0 m/sn;
    # süre < 0,5 sn için min_distance_m=4,5 m altında test edilir.
    monkeypatch.setattr(config, "CARRY_MIN_DISTANCE_M", 4.5)
    short = _run(_line(40.0, 34.0, 44.6, 34.0, 0.48))
    assert short["team_stats"]["Team A"]["carries"] == 0
    assert short["coverage"]["rejected"]["short_duration"] == 1
    assert short["coverage"]["rejected_jumps"] == 0
    # 0,52 sn (13 aralık) sayılır
    ok = _run(_line(40.0, 34.0, 44.6, 34.0, 0.52))
    assert ok["team_stats"]["Team A"]["carries"] == 1
    # Eşik tam süreye eşitse (>=) sayılır
    monkeypatch.setattr(config, "CARRY_MIN_DURATION_SEC", 0.48)
    assert _run(_line(40.0, 34.0, 44.6, 34.0, 0.48))["team_stats"]["Team A"]["carries"] == 1


def test_thresholds_come_from_config(monkeypatch):
    path = _line(40.0, 34.0, 46.0, 34.0, 2.0)
    assert _run(path)["team_stats"]["Team A"]["carries"] == 1
    monkeypatch.setattr(config, "CARRY_MIN_DISTANCE_M", 7.0)
    res = _run(path)
    assert res["team_stats"]["Team A"]["carries"] == 0
    assert res["thresholds"]["min_distance_m"] == 7.0
    assert res["thresholds"]["min_touches"] == config.CARRY_MIN_TOUCHES
    assert res["thresholds"]["touch_close_m"] == config.CARRY_TOUCH_CLOSE_M
    assert res["thresholds"]["touch_open_m"] == config.CARRY_TOUCH_OPEN_M


def test_progressive_ratio_is_tied_to_progressive_pass_ratio():
    assert (
        config.CARRY_PROGRESSIVE_GOAL_DIST_REDUCTION_RATIO
        == config.PROGRESSIVE_PASS_GOAL_DIST_REDUCTION_RATIO
    )
    th = load_carry_thresholds()
    assert th["progressive_goal_dist_reduction_ratio"] == config.PROGRESSIVE_PASS_GOAL_DIST_REDUCTION_RATIO


# ------------------------------------------------------------------
# 2. Sıçrama filtresi
# ------------------------------------------------------------------

def test_net_speed_jump_is_rejected_and_counted():
    # 15 m / 1,0 sn = 15 m/sn > 10 m/sn: oyuncu bu hızla koşamaz -> sıçrama
    res = _run(_line(40.0, 34.0, 55.0, 34.0, 1.0))
    assert res["team_stats"]["Team A"]["carries"] == 0
    assert res["coverage"]["rejected"]["jump_speed"] == 1
    assert res["coverage"]["rejected_jumps"] == 1


def test_speed_at_ceiling_is_kept():
    # 10 m / 1,0 sn = 10 m/sn tam tavanda sayılır
    res = _run(_line(40.0, 34.0, 50.0, 34.0, 1.0))
    assert res["team_stats"]["Team A"]["carries"] == 1


def test_single_step_jump_inside_carry_is_rejected_even_if_net_is_small():
    path = _line(40.0, 34.0, 46.0, 34.0, 2.0)
    # Tek karede 20 m sıçrayıp geri dönen sahte top noktası
    path[20] = (path[20][0] + 20.0, path[20][1])
    res = _run(path)
    assert res["team_stats"]["Team A"]["carries"] == 0
    assert res["coverage"]["rejected"]["jump_step"] == 1
    assert res["coverage"]["rejected_jumps"] == 1


def test_ball_discontinuity_rejects_carry():
    path = _line(40.0, 34.0, 46.0, 34.0, 2.0)
    res = _run(
        path,
        discontinuity_starts=np.array([10], dtype=np.int64),
        discontinuity_ends=np.array([20], dtype=np.int64),
    )
    assert res["team_stats"]["Team A"]["carries"] == 0
    assert res["coverage"]["rejected"]["ball_discontinuity"] == 1


# ------------------------------------------------------------------
# 3. Kontrol boşluğunda bölme
# ------------------------------------------------------------------

def test_control_gap_splits_carry_and_loose_ball_distance_is_not_counted():
    first = _line(40.0, 34.0, 46.0, 34.0, 1.0)            # kare 0..25 (6 m)
    second_start = 25 + int(2.0 * FPS)                      # 2 sn kopukluk
    second = _line(60.0, 34.0, 66.0, 34.0, 1.0)            # 6 m
    tl = pd.concat(
        [_timeline(first, start_frame=0), _timeline(second, start_frame=second_start)],
        ignore_index=True,
    )
    spells = [{
        "track_id": "7", "team": "Team A",
        "start_frame": 0, "end_frame": int(tl["frame_idx"].iloc[-1]),
    }]
    res = compute_ball_carries(tl, spells, FPS, attack_dir_fn=lambda t, f: 1)
    assert res["team_stats"]["Team A"]["carries"] == 2
    assert res["team_stats"]["Team A"]["total_distance_m"] == 12.0   # 6 + 6; aradaki 14 m yok
    assert res["coverage"]["control_gap_splits"] == 1


# ------------------------------------------------------------------
# 4. Progresif / bölge sınıflandırması ve yön simetrisi
# ------------------------------------------------------------------

@pytest.mark.parametrize("adir", [1, -1])
def test_progressive_final_third_box_classification_symmetric(adir):
    L, W = 105.0, 68.0

    def to_field(x, y):
        return (x, y) if adir == 1 else (L - x, W - y)

    def carry(x0, y0, x1, y1):
        p0, p1 = to_field(x0, y0), to_field(x1, y1)
        return _run(_line(p0[0], p0[1], p1[0], p1[1], 2.0), attack_dir=adir)["events"][0]

    # Kendi yarıda 10 m ilerleme: kaleye 55 -> 45 m (%18) -> progresif değil
    e = carry(40.0, 34.0, 50.0, 34.0)
    assert e["is_progressive"] is False and e["is_final_third_carry"] is False and e["is_box_carry"] is False
    # 66 -> 76 m: kaleye 39 -> 29 m (%25,6) -> progresif; 70 m çizgisini geçiyor
    e = carry(66.0, 34.0, 76.0, 34.0)
    assert e["is_progressive"] is True
    assert e["is_final_third_carry"] is True          # başlangıç < 70, bitiş >= 70
    # Rakip yarıda ama %22 yaklaşma (45 -> 35 m): progresif değil
    e = carry(60.0, 34.0, 70.0, 34.0)
    assert e["is_progressive"] is False
    # Son üçte bir içinde kalan taşıma son 1/3'e giriş sayılmaz
    e = carry(72.0, 34.0, 80.0, 34.0)
    assert e["is_final_third_carry"] is False
    # Ceza sahasına giriş: 88,5 m çizgisi
    e = carry(84.0, 34.0, 90.0, 34.0)
    assert e["is_box_carry"] is True
    assert e["is_final_third_carry"] is False
    # Ceza sahası içinde kalan taşıma "giriş" değildir
    e = carry(90.0, 30.0, 96.0, 34.0)
    assert e["is_box_carry"] is False
    # Geri / yana taşıma progresif değil
    e = carry(70.0, 34.0, 62.0, 34.0)
    assert e["is_progressive"] is False


def test_progressive_boundary_uses_25_percent_rule():
    # Başlangıç 40 m kaleye: 25% = 10 m kapanma; tam sınırda (>=) progresif
    on_edge = _run(_line(65.0, 34.0, 75.0, 34.0, 2.0))["events"][0]
    assert on_edge["goal_distance_reduction_pct"] == 25.0
    assert on_edge["is_progressive"] is True
    just_below = _run(_line(65.0, 34.0, 74.9, 34.0, 2.0))["events"][0]
    assert just_below["is_progressive"] is False


def test_team_and_player_aggregation():
    path_a = _line(66.0, 34.0, 76.0, 34.0, 2.0)
    path_b = _line(40.0, 34.0, 46.0, 34.0, 2.0)
    tl1 = _timeline(path_a, track="7", start_frame=0)
    tl2 = _timeline(path_b, track="9", start_frame=200)
    tl = pd.concat([tl1, tl2], ignore_index=True)
    spells = [
        {"track_id": "7", "team": "Team A", "start_frame": 0, "end_frame": int(tl1["frame_idx"].iloc[-1])},
        {"track_id": "9", "team": "Team A", "start_frame": 200, "end_frame": int(tl2["frame_idx"].iloc[-1])},
    ]
    res = compute_ball_carries(tl, spells, FPS, attack_dir_fn=lambda t, f: 1)
    st = res["team_stats"]["Team A"]
    assert st["carries"] == 2
    assert st["total_distance_m"] == 16.0
    assert st["avg_distance_m"] == 8.0
    assert st["progressive_carries"] == 1
    assert st["final_third_carries"] == 1
    assert st["box_carries"] == 0
    players = {p["track_id"]: p for p in res["player_stats"]}
    assert players["7"]["carries"] == 1 and players["7"]["progressive_carries"] == 1
    assert players["9"]["carries"] == 1 and players["9"]["progressive_carries"] == 0
    assert "kalıcı oyuncu kimliği değildir" in res["player_id_note"]


# ------------------------------------------------------------------
# 5. "Veri yok" durumları
# ------------------------------------------------------------------

def test_unknown_attack_direction_gives_no_data_not_zero():
    tl = _timeline(_line(60.0, 34.0, 70.0, 34.0, 2.0))
    res = compute_ball_carries(tl, _spells_from(tl), FPS, attack_dir_fn=lambda t, f: None)
    st = res["team_stats"]["Team A"]
    assert st["carries"] == 1 and st["total_distance_m"] == 10.0   # yön gerekmeyen metrikler sayılır
    assert st["progressive_carries"] is None
    assert st["final_third_carries"] is None
    assert st["box_carries"] is None
    ev = res["events"][0]
    assert ev["is_progressive"] is None and ev["attack_dir"] is None
    assert res["coverage"]["direction_evaluable_carries"] == 0

    # attack_dir_fn hiç verilmediyse de aynı
    res2 = compute_ball_carries(tl, _spells_from(tl), FPS)
    assert res2["team_stats"]["Team A"]["progressive_carries"] is None


def test_no_carries_gives_none_average():
    res = compute_ball_carries(pd.DataFrame(), [], FPS)
    assert res["status"] == "ok"
    for t in ("Team A", "Team B"):
        st = res["team_stats"][t]
        assert st["carries"] == 0
        assert st["avg_distance_m"] is None
        assert st["total_distance_m"] == 0.0
    assert res["events"] == [] and res["player_stats"] == []


def test_not_calibrated_returns_no_numbers():
    tl = _timeline(_line(40.0, 34.0, 46.0, 34.0, 2.0))
    res = compute_ball_carries(tl, _spells_from(tl), FPS, is_calibrated=False)
    assert res["status"] == "not_calibrated"
    assert res["approximate"] is True
    assert "team_stats" not in res and "events" not in res
    assert "kalibrasyon" in res["note"].lower()


def test_unknown_team_spell_is_not_counted():
    tl = _timeline(_line(40.0, 34.0, 46.0, 34.0, 2.0))
    spells = _spells_from(tl, team=None)
    res = compute_ball_carries(tl, spells, FPS, attack_dir_fn=lambda t, f: 1)
    assert res["coverage"]["carries"] == 0
    assert res["coverage"]["excluded_unknown_team"] == 1


# ------------------------------------------------------------------
# 6. Pas olaylarıyla bağ
# ------------------------------------------------------------------

def test_end_action_links_to_pass_events():
    path = _line(40.0, 34.0, 46.0, 34.0, 2.0)
    tl = _timeline(path)
    last = int(tl["frame_idx"].iloc[-1])
    spells = _spells_from(tl)
    done = compute_ball_carries(
        tl, spells, FPS,
        pass_events=[{"event_type": "completed_pass", "from_track_id": "7", "start_frame": last}],
    )
    assert done["events"][0]["end_action"] == "completed_pass"
    lost = compute_ball_carries(
        tl, spells, FPS,
        pass_events=[{"event_type": "turnover", "from_track_id": "7", "start_frame": last}],
    )
    assert lost["events"][0]["end_action"] == "turnover"
    other = compute_ball_carries(tl, spells, FPS, pass_events=[])
    assert other["events"][0]["end_action"] == "other"


# ------------------------------------------------------------------
# 7. MatchAnalyzer ve rapor entegrasyonu
# ------------------------------------------------------------------

def _calibrated_dribble_rows(fps=25.0, n_frames=100, touch_cycles=2, pass_tail_frames=0):
    """
    A1 oyuncusunun topu 12 m taşıdığı sentetik kalibreli takip verisi.
    `touch_cycles=2` => 3 dokunuş (yakın→açık→yakın→açık→yakın).
    """
    rows = []
    for f in range(n_frames + pass_tail_frames):
        t = round(f / fps, 3)
        if f < n_frames:
            frac = f / (n_frames - 1)
            px = 60.0 + 12.0 * frac
            # 0,4 m ↔ 1,6 m arasında `touch_cycles` tam açılma→kapanma döngüsü
            offset = 1.0 - 0.6 * np.cos(2.0 * np.pi * touch_cycles * frac)
            bx = px + float(offset)
        else:
            # Pas sonrası top oyuncudan uzaklaşır
            extra = f - (n_frames - 1)
            px = 72.0 + 0.05 * extra
            bx = 72.4 + 0.5 * extra
        base = {"frame_idx": f, "timestamp_sec": t, "is_predicted": False, "on_pitch": True, "calib_reset": False}
        rows.append({**base, "track_id": "Agk", "class_name": "goalkeeper", "team": "Team A",
                     "pixel_x": 50.0, "pixel_y": 340.0, "pitch_x": 5.0, "pitch_y": 34.0})
        rows.append({**base, "track_id": "Bgk", "class_name": "goalkeeper", "team": "Team B",
                     "pixel_x": 1000.0, "pixel_y": 340.0, "pitch_x": 100.0, "pitch_y": 34.0})
        rows.append({**base, "track_id": "A1", "class_name": "player", "team": "Team A",
                     "pixel_x": px * 10, "pixel_y": 340.0, "pitch_x": px, "pitch_y": 34.0})
        rows.append({**base, "track_id": "ball", "class_name": "ball", "team": None,
                     "pixel_x": bx * 10, "pixel_y": 340.0, "pitch_x": bx, "pitch_y": 34.0})
    return rows


def test_touch_counting_accepts_three_touch_carry_and_rejects_two_touch():
    # 3 dokunuş (2 açılma→kapanma döngüsü) + 12 m -> taşıma sayılır
    ma3 = MatchAnalyzer(pd.DataFrame(_calibrated_dribble_rows(touch_cycles=2)), fps=25.0)
    tl3, _ = ma3.compute_possession()
    res3 = ma3.compute_ball_carries(tl3)
    assert res3["team_stats"]["Team A"]["carries"] == 1
    assert res3["events"][0]["estimated_touches"] == 3
    assert res3["events"][0]["player_distance_m"] >= 5.0

    # Yalnız 2 dokunuş (1 açılma→kapanma döngüsü: "önüne dokunup pas") -> elenir
    ma2 = MatchAnalyzer(pd.DataFrame(_calibrated_dribble_rows(touch_cycles=1)), fps=25.0)
    tl2, _ = ma2.compute_possession()
    res2 = ma2.compute_ball_carries(tl2)
    assert res2["team_stats"]["Team A"]["carries"] == 0
    assert res2["coverage"]["rejected"]["insufficient_touches"] >= 1


def test_touch_counting_trims_pass_flight_after_last_touch():
    # 3 dokunuş 60->72 m (12 m), ardından top kontrol içinde 2 m daha uçsa bile mesafe şişmez
    rows = _calibrated_dribble_rows(touch_cycles=2, pass_tail_frames=4)
    ma = MatchAnalyzer(pd.DataFrame(rows), fps=25.0)
    tl, _ = ma.compute_possession()
    res = ma.compute_ball_carries(tl)
    assert res["team_stats"]["Team A"]["carries"] == 1
    assert res["events"][0]["distance_m"] <= 12.2


def test_touch_counting_deduplicates_doubled_50fps_frames():
    # 25 fps kaynak kareler 50 fps olarak çiftlenmiş -> dokunuş sayısı ikiye katlanmamalı
    n = 60
    fids_25 = np.arange(n, dtype=np.int64) * 2
    px_25 = 40.0 + 10.0 * np.linspace(0.0, 1.0, n)
    offset_25 = 1.0 - 0.6 * np.cos(2.0 * np.pi * 2.0 * np.linspace(0.0, 1.0, n))
    bx_25 = px_25 + offset_25
    by_25 = np.full(n, 34.0)
    py_25 = np.full(n, 34.0)

    # Her kareyi 1 kare sonrası aynı top konumuyla çiftle
    fids_50 = np.repeat(fids_25, 2) + np.tile([0, 1], n)
    bx_50 = np.repeat(bx_25, 2)
    by_50 = np.repeat(by_25, 2)
    px_50 = np.repeat(px_25, 2)
    py_50 = np.repeat(py_25, 2)

    touches, cf, *_ = estimate_carry_touches(
        fids_50, bx_50, by_50, px_50, py_50, fps=50.0, touch_close_m=1.0, touch_open_m=1.4
    )
    assert len(cf) == n
    assert len(touches) == 3


def test_touch_counting_requires_player_co_movement():
    # Top 10 m boyunca oyuncunun etrafında açılsa bile oyuncu yerinde kalıyorsa taşıma sayılmaz
    rows = []
    for f in range(80):
        t = round(f / 25.0, 3)
        px = 50.0 + 0.02 * f                      # oyuncu yalnız ~1,6 m hareket eder
        bx = 50.0 + 0.02 * f + (0.4 if (f // 15) % 2 == 0 else 1.6)
        base = {"frame_idx": f, "timestamp_sec": t, "is_predicted": False, "on_pitch": True, "calib_reset": False}
        rows.append({**base, "track_id": "Agk", "class_name": "goalkeeper", "team": "Team A",
                     "pixel_x": 50.0, "pixel_y": 340.0, "pitch_x": 5.0, "pitch_y": 34.0})
        rows.append({**base, "track_id": "Bgk", "class_name": "goalkeeper", "team": "Team B",
                     "pixel_x": 1000.0, "pixel_y": 340.0, "pitch_x": 100.0, "pitch_y": 34.0})
        rows.append({**base, "track_id": "A1", "class_name": "player", "team": "Team A",
                     "pixel_x": px * 10, "pixel_y": 340.0, "pitch_x": px, "pitch_y": 34.0})
        rows.append({**base, "track_id": "ball", "class_name": "ball", "team": None,
                     "pixel_x": bx * 10, "pixel_y": 340.0, "pitch_x": bx, "pitch_y": 34.0})
    ma = MatchAnalyzer(pd.DataFrame(rows), fps=25.0)
    tl, _ = ma.compute_possession()
    res = ma.compute_ball_carries(tl)
    assert res["team_stats"]["Team A"]["carries"] == 0


def test_match_analyzer_export_all_and_report(tmp_path):
    # Kalibrasyonsuz: sayı uydurulmaz
    ma_dir = tmp_path / "ma_run"
    summary = MatchAnalyzer(pd.DataFrame(), fps=25.0).export_all(
        output_dir=str(ma_dir), generate_heatmaps=False
    )
    assert summary["ball_carries"]["status"] == "not_calibrated"
    saved = json.loads((ma_dir / "match_analytics_summary.json").read_text(encoding="utf-8"))
    assert saved["ball_carries"]["status"] == "not_calibrated"

    # Kalibreli: A1 topu 12 m taşır
    cal_dir = tmp_path / "cal_run"
    cal = MatchAnalyzer(pd.DataFrame(_calibrated_dribble_rows()), fps=25.0).export_all(
        output_dir=str(cal_dir), generate_heatmaps=False
    )
    bc = cal["ball_carries"]
    assert bc["status"] == "ok"
    st = bc["team_stats"]["Team A"]
    assert st["carries"] == 1
    assert 11.0 <= st["total_distance_m"] <= 13.0
    assert bc["team_stats"]["Team B"]["carries"] == 0
    assert bc["team_stats"]["Team B"]["avg_distance_m"] is None
    assert bc["player_stats"][0]["track_id"] == "A1"

    payload = build_report_payload(str(cal_dir))
    assert payload["ball_carries"]["status"] == "ok"
    assert payload["ball_carries"]["approximate"] is True
    assert payload["ball_carries"]["team_stats"]["Team A"]["carries"] == 1

    html_out = build_match_report(str(cal_dir), output_path=str(tmp_path / "report.html"))
    html_text = open(html_out, "r", encoding="utf-8").read()
    for label in (
        "Top Taşıma (Yaklaşık)", "Toplam Taşıma Mesafesi", "Ortalama Taşıma Mesafesi",
        "Progresif Taşıma", "Son 1/3'e Taşıma", "Ceza Sahasına Taşıma",
    ):
        assert label in html_text
    assert "http://" not in html_text.lower() and "https://" not in html_text.lower()


def test_report_without_ball_carries_key_does_not_break(tmp_path):
    run_dir = tmp_path / "legacy"
    run_dir.mkdir()
    (run_dir / "match_analytics_summary.json").write_text(
        json.dumps({
            "fps": 25.0,
            "is_calibrated": True,
            "possession": {"mode": "pitch_meters", "total_frames": 500},
            "passes": {"team_stats": {}, "events": []},
        }),
        encoding="utf-8",
    )
    payload = build_report_payload(str(run_dir))
    assert payload["ball_carries"]["status"] == "not_available"
    html_out = build_match_report(str(run_dir), output_path=str(tmp_path / "legacy.html"))
    assert os.path.isfile(html_out)


# ------------------------------------------------------------------
# 8. Aday dışa aktarma aracı
# ------------------------------------------------------------------

def _fake_events(n):
    return [
        {
            "team": "Team A" if i % 2 == 0 else "Team B",
            "track_id": str(i),
            "start_frame": i * 100,
            "start_time_sec": float(i * 4),
            "end_time_sec": float(i * 4 + 2),
            "distance_m": 3.0 + i * 0.5,
            "is_progressive": bool(i % 5 == 0),
        }
        for i in range(n)
    ]


def test_candidate_selection_longest_shortest_random_no_duplicates():
    events = _fake_events(40)
    sel = select_carry_candidates(events, top_n=10, seed=1)
    assert len(sel) == 30
    assert len({e["track_id"] for e in sel}) == 30
    dists = sorted(e["distance_m"] for e in events)
    picked = {e["distance_m"] for e in sel}
    assert set(dists[-10:]) <= picked and set(dists[:10]) <= picked
    # Zaman sırasıyla
    assert [e["start_frame"] for e in sel] == sorted(e["start_frame"] for e in sel)
    # Aynı tohum aynı sonuç
    assert [e["track_id"] for e in select_carry_candidates(events, 10, seed=1)] == [e["track_id"] for e in sel]


def test_candidate_selection_with_few_events_and_csv_schema():
    events = _fake_events(12)
    sel = select_carry_candidates(events, top_n=10, seed=3)
    assert len(sel) == 12                      # çakışmalar tekrarsız birleşir
    assert select_carry_candidates([], 10) == []
    df = candidates_to_dataframe(sel)
    assert list(df.columns) == CSV_COLUMNS == [
        "time_mmss", "start_sec", "end_sec", "team", "track_id",
        "distance_m", "progressive", "human_label", "human_note",
    ]
    assert df["human_label"].eq("").all() and df["human_note"].eq("").all()
    assert df.iloc[0]["time_mmss"] == "00:00"
