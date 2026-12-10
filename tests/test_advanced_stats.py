"""
Gelişmiş pas metrikleri (`modules/advanced_stats.py`) birim ve entegrasyon testleri:
- Orta (cross), progresif pas, son 1/3 girişi ve ceza sahası girişi pozitif/negatif örnekleri
- Hücum yönü (attack_dir = +1 / -1, '+x' / '-x') tam simetri testi
- Eksik koordinat, eksik/geçersiz yön, payda 0 (None yüzde) ve kalibrasyonsuz mod
- track_id bazlı oyuncu özeti ve kalıcı kimlik olmama notu
- MatchAnalyzer.export_all() ve HTML rapor (builder.py + template.html) entegrasyonu
"""

import json
import math
import os
import re
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import config
from modules.advanced_stats import (
    classify_pass_event,
    compute_advanced_passing_stats,
    parse_attack_dir,
)
from modules.match_analytics import MatchAnalyzer
from modules.report.builder import build_match_report, build_report_payload


def _ev(
    sx,
    sy,
    ex,
    ey,
    attack_dir=1,
    event_type="completed_pass",
    from_team="Team A",
    from_track_id="10",
):
    return {
        "event_type": event_type,
        "from_track_id": from_track_id,
        "to_track_id": "9" if event_type == "completed_pass" else "4",
        "from_team": from_team,
        "to_team": from_team if event_type == "completed_pass" else ("Team B" if from_team == "Team A" else "Team A"),
        "start_frame": 10,
        "end_frame": 30,
        "start_time_sec": 0.4,
        "end_time_sec": 1.2,
        "duration_sec": 0.8,
        "distance": None,
        "start_x": sx,
        "start_y": sy,
        "end_x": ex,
        "end_y": ey,
        "attack_dir": attack_dir,
    }


def _mirror_180(ev: dict, new_dir=-1) -> dict:
    """Saha koordinatlarını 180 derece döndürerek karşı hücum yönündeki eşleniği üretir."""
    L = float(config.PITCH_LENGTH_M)
    W = float(config.PITCH_WIDTH_M)
    m = dict(ev)
    m["start_x"] = round(L - ev["start_x"], 6)
    m["start_y"] = round(W - ev["start_y"], 6)
    m["end_x"] = round(L - ev["end_x"], 6)
    m["end_y"] = round(W - ev["end_y"], 6)
    m["attack_dir"] = new_dir
    return m


# ------------------------------------------------------------------
# 1. Orta (Cross) pozitif & negatif örnekler
# ------------------------------------------------------------------

def test_cross_positive_and_negative_cases():
    # Pozitif 1: Son 1/3 (x=85 >= 70) + üst kanat (y=8 < 13.84) -> ceza sahası içi (96, 32), tamamlanmış
    c_top_ok = classify_pass_event(_ev(85.0, 8.0, 96.0, 32.0, attack_dir=1, event_type="completed_pass"))
    assert c_top_ok["is_cross"] is True
    assert c_top_ok["is_cross_completed"] is True
    assert c_top_ok["is_box_entry"] is True

    # Pozitif 2: Son 1/3 (x=72) + alt kanat (y=60 > 54.16) -> ceza sahası içi (92, 40), top kaybı
    c_bot_fail = classify_pass_event(_ev(72.0, 60.0, 92.0, 40.0, attack_dir=1, event_type="turnover"))
    assert c_bot_fail["is_cross"] is True
    assert c_bot_fail["is_cross_completed"] is False
    assert c_bot_fail["is_box_entry"] is False
    assert c_bot_fail["is_box_entry_attempt"] is True

    # Negatif 1: Orta 1/3'ten (x=65 < 70) kanattan ceza sahasına uzun top -> orta sayılmaz
    c_not_ft = classify_pass_event(_ev(65.0, 6.0, 94.0, 34.0, attack_dir=1, event_type="completed_pass"))
    assert c_not_ft["is_cross"] is False
    assert c_not_ft["is_final_third_entry"] is True
    assert c_not_ft["is_box_entry"] is True

    # Negatif 2: Son 1/3'te ama merkez koridordan (y=25, ceza sahası genişliği içi) -> orta sayılmaz
    c_central = classify_pass_event(_ev(82.0, 25.0, 94.0, 34.0, attack_dir=1, event_type="completed_pass"))
    assert c_central["is_cross"] is False
    assert c_central["is_box_entry"] is True

    # Negatif 3: Son 1/3 + kanattan başlıyor ama ceza sahası dışında bitiyor (x=86 < 88.5)
    c_short_box = classify_pass_event(_ev(80.0, 5.0, 86.0, 30.0, attack_dir=1, event_type="completed_pass"))
    assert c_short_box["is_cross"] is False
    assert c_short_box["is_box_entry"] is False

    # Negatif 4: Son 1/3 + kanattan başlıyor ama bitiş ceza sahasının y sınırları dışında (y=10 < 13.84)
    c_wide_end = classify_pass_event(_ev(78.0, 4.0, 95.0, 10.0, attack_dir=1, event_type="completed_pass"))
    assert c_wide_end["is_cross"] is False

    # Toplam istatistikte başarı yüzdesi: 1 / 2 = %50.0
    res = compute_advanced_passing_stats([
        _ev(85.0, 8.0, 96.0, 32.0, event_type="completed_pass", from_team="Team A"),
        _ev(72.0, 60.0, 92.0, 40.0, event_type="turnover", from_team="Team A"),
    ])
    ta = res["team_stats"]["Team A"]
    assert ta["crosses"] == 2
    assert ta["crosses_completed"] == 1
    assert ta["cross_accuracy_pct"] == 50.0


# ------------------------------------------------------------------
# 2. Progresif pas pozitif & negatif örnekler
# ------------------------------------------------------------------

def test_progressive_pass_positive_and_negative_cases():
    # Pozitif 1: Kendi yarıdan ileri (25, 34) -> (50, 34): kale mesafesi 80 -> 55 (%31.25 azalma >= %25)
    p_ok1 = classify_pass_event(_ev(25.0, 34.0, 50.0, 34.0, event_type="completed_pass"))
    assert p_ok1["is_progressive"] is True
    assert p_ok1["goal_distance_reduction_pct"] == pytest.approx(31.25, abs=0.05)

    # Pozitif 2: Sınır değeri tam %25: (25, 34) -> (45, 34): mesafe 80 -> 60 (%25.0 azalma)
    p_exact = classify_pass_event(_ev(25.0, 34.0, 45.0, 34.0, event_type="completed_pass"))
    assert p_exact["is_progressive"] is True

    # Pozitif 3: Çapraz hücum pası (75, 10) -> (90, 28): mesafe 38.42 -> 16.16 (%57.9 azalma)
    p_diag = classify_pass_event(_ev(75.0, 10.0, 90.0, 28.0, event_type="completed_pass"))
    assert p_diag["is_progressive"] is True

    # Negatif 1: Mesafeyi %25'ten az azaltan pas: (25, 34) -> (40, 34): 80 -> 65 (%18.75 < %25)
    p_short = classify_pass_event(_ev(25.0, 34.0, 40.0, 34.0, event_type="completed_pass"))
    assert p_short["is_progressive"] is False

    # Negatif 2: Geriye veya yana pas
    p_back = classify_pass_event(_ev(65.0, 34.0, 45.0, 34.0, event_type="completed_pass"))
    p_side = classify_pass_event(_ev(60.0, 15.0, 60.0, 53.0, event_type="completed_pass"))
    assert p_back["is_progressive"] is False
    assert p_side["is_progressive"] is False

    # Negatif 3: Top kaybı (turnover) mesafeyi %40 azaltsa bile progresif pas sayılmaz
    p_turn = classify_pass_event(_ev(25.0, 34.0, 65.0, 34.0, event_type="turnover"))
    assert p_turn["is_progressive"] is False


# ------------------------------------------------------------------
# 3. Son 1/3 girişi & Ceza sahası girişi pozitif & negatif örnekler
# ------------------------------------------------------------------

def test_final_third_and_box_entries_positive_and_negative_cases():
    # Son 1/3 girişi pozitif: x=64 (<70) -> x=74 (>=70), tamamlanmış
    ft_ok = classify_pass_event(_ev(64.0, 30.0, 74.0, 30.0, event_type="completed_pass"))
    assert ft_ok["is_final_third_entry"] is True
    assert ft_ok["is_final_third_entry_attempt"] is True

    # Son 1/3 girişi negatif 1: zaten son 1/3'ten başlıyor (71 -> 82)
    ft_already = classify_pass_event(_ev(71.0, 30.0, 82.0, 30.0, event_type="completed_pass"))
    assert ft_already["is_final_third_entry"] is False
    assert ft_already["is_final_third_entry_attempt"] is False

    # Son 1/3 girişi negatif 2: top kaybı -> giriş sayılmaz, deneme sayılır
    ft_turn = classify_pass_event(_ev(60.0, 34.0, 78.0, 34.0, event_type="turnover"))
    assert ft_turn["is_final_third_entry"] is False
    assert ft_turn["is_final_third_entry_attempt"] is True

    # Ceza sahası girişi pozitif: dışarıdan (82, 34) -> içeriye (92, 34), tamamlanmış
    box_ok = classify_pass_event(_ev(82.0, 34.0, 92.0, 34.0, event_type="completed_pass"))
    assert box_ok["is_box_entry"] is True
    assert box_ok["is_box_entry_attempt"] is True

    # Ceza sahası girişi negatif 1: ceza sahası içinden yine içine pas (90, 25) -> (96, 38)
    box_inside = classify_pass_event(_ev(90.0, 25.0, 96.0, 38.0, event_type="completed_pass"))
    assert box_inside["is_box_entry"] is False
    assert box_inside["is_box_entry_attempt"] is False

    # Ceza sahası girişi negatif 2: dışarıda biten pas (80, 34) -> (88, 34)
    box_short = classify_pass_event(_ev(80.0, 34.0, 88.0, 34.0, event_type="completed_pass"))
    assert box_short["is_box_entry"] is False

    # Ceza sahası girişi negatif 3: dışarıdan içeriye ama top kaybı
    box_turn = classify_pass_event(_ev(82.0, 34.0, 92.0, 34.0, event_type="turnover"))
    assert box_turn["is_box_entry"] is False
    assert box_turn["is_box_entry_attempt"] is True


# ------------------------------------------------------------------
# 4. İki hücum yönü (+1 / -1 ve '+x' / '-x') tam simetri testi
# ------------------------------------------------------------------

def test_attack_direction_symmetry_left_and_right():
    right_events = [
        # Başarılı orta + ceza sahası girişi + progresif
        _ev(86.0, 8.0, 95.0, 32.0, attack_dir=1, event_type="completed_pass", from_team="Team A", from_track_id="7"),
        # Başarısız orta (top kaybı)
        _ev(78.0, 62.0, 93.0, 40.0, attack_dir="+x", event_type="turnover", from_team="Team A", from_track_id="7"),
        # Kendi yarıdan progresif pas
        _ev(20.0, 34.0, 50.0, 34.0, attack_dir=1, event_type="completed_pass", from_team="Team A", from_track_id="6"),
        # Son 1/3 girişi (progresif olmayan kısa giriş)
        _ev(66.0, 34.0, 72.0, 34.0, attack_dir=1, event_type="completed_pass", from_team="Team A", from_track_id="8"),
        # Ceza sahası girişi (merkezden)
        _ev(82.0, 34.0, 91.0, 34.0, attack_dir=1, event_type="completed_pass", from_team="Team A", from_track_id="10"),
        # Negatif: geri pas
        _ev(75.0, 34.0, 60.0, 34.0, attack_dir=1, event_type="completed_pass", from_team="Team A", from_track_id="10"),
    ]
    left_events = [
        _mirror_180(e, new_dir="-x" if idx % 2 == 1 else -1)
        for idx, e in enumerate(right_events)
    ]

    res_right = compute_advanced_passing_stats(right_events)
    res_left = compute_advanced_passing_stats(left_events)

    assert res_right["team_stats"]["Team A"] == res_left["team_stats"]["Team A"]
    assert res_right["player_stats"] == res_left["player_stats"]

    ta = res_right["team_stats"]["Team A"]
    assert ta["crosses"] == 2
    assert ta["crosses_completed"] == 1
    assert ta["cross_accuracy_pct"] == 50.0
    assert ta["progressive_passes"] == 3  # orta #1, uzun pas #3, ceza sahası girişi #5 (23 -> 14: %39.1)
    assert ta["final_third_entries"] == 1
    assert ta["box_entries"] == 2  # orta #1 + merkez girişi #5


# ------------------------------------------------------------------
# 5. Eksik koordinat, eksik/geçersiz yön, payda 0 ve kalibrasyonsuz mod
# ------------------------------------------------------------------

def test_missing_coords_missing_dir_zero_denominator_and_uncalibrated():
    assert parse_attack_dir(None) is None
    assert parse_attack_dir(0) is None
    assert parse_attack_dir(True) is None
    assert parse_attack_dir("unknown") is None
    assert parse_attack_dir(float("nan")) is None
    assert parse_attack_dir("+x") == 1
    assert parse_attack_dir("-x") == -1

    events = [
        # Eksik start_x -> hariç
        _ev(None, 8.0, 95.0, 32.0, attack_dir=1, from_team="Team A"),
        # NaN end_y -> hariç
        _ev(85.0, 8.0, 95.0, float("nan"), attack_dir=1, from_team="Team A"),
        # Sonsuz koordinat -> hariç
        _ev(float("inf"), 8.0, 95.0, 32.0, attack_dir=1, from_team="Team A"),
        # Eksik attack_dir -> hariç (koordinatlar geçerli olsa da sayılmaz!)
        _ev(85.0, 8.0, 95.0, 32.0, attack_dir=None, from_team="Team A"),
        # Geçersiz attack_dir=0 -> hariç
        _ev(25.0, 34.0, 60.0, 34.0, attack_dir=0, from_team="Team A"),
        # Tek geçerli pas (orta değil, progresif değil)
        _ev(40.0, 34.0, 45.0, 34.0, attack_dir=1, from_team="Team A", from_track_id="5"),
    ]
    res = compute_advanced_passing_stats(events)
    assert res["status"] == "ok"

    ta = res["team_stats"]["Team A"]
    assert ta["crosses"] == 0
    assert ta["crosses_completed"] == 0
    assert ta["cross_accuracy_pct"] is None  # payda 0 -> None, 0.0 değil!
    assert ta["progressive_passes"] == 0
    assert ta["final_third_entries"] == 0
    assert ta["box_entries"] == 0

    cov_a = ta["coverage"]
    assert cov_a["total_pass_events"] == 6
    assert cov_a["evaluable_pass_events"] == 1
    assert cov_a["excluded_missing_coords"] == 3
    assert cov_a["excluded_missing_attack_dir"] == 2
    assert cov_a["evaluable_pct"] == pytest.approx(16.7, abs=0.1)
    assert "hariç" in cov_a["note"]

    # Team B hiç olaya sahip değil -> payda 0 -> evaluable_pct None, cross_accuracy_pct None
    tb = res["team_stats"]["Team B"]
    assert tb["cross_accuracy_pct"] is None
    assert tb["coverage"]["total_pass_events"] == 0
    assert tb["coverage"]["evaluable_pct"] is None

    # Kalibrasyonsuz mod: sayı uydurmamalı
    uncal = compute_advanced_passing_stats(events, is_calibrated=False)
    assert uncal["status"] == "not_calibrated"
    assert "team_stats" not in uncal
    assert "player_id_note" in uncal and "track_id" in uncal["player_id_note"]


# ------------------------------------------------------------------
# 6. track_id oyuncu özeti ve kalıcı oyuncu kimliği notu
# ------------------------------------------------------------------

def test_player_stats_by_track_id_and_identity_note():
    events = [
        _ev(85.0, 7.0, 94.0, 30.0, attack_dir=1, from_team="Team A", from_track_id="11"),
        _ev(60.0, 34.0, 76.0, 34.0, attack_dir=1, from_team="Team A", from_track_id="11"),
        # from_track_id=None: takım istatistiğine girer ama sahte oyuncu satırı üretmez
        _ev(82.0, 34.0, 92.0, 34.0, attack_dir=1, from_team="Team A", from_track_id=None),
    ]
    res = compute_advanced_passing_stats(events)
    assert "track_id" in res["player_id_note"]
    assert "kalıcı oyuncu kimliği değildir" in res["player_id_note"]

    assert res["team_stats"]["Team A"]["box_entries"] == 2
    assert len(res["player_stats"]) == 1
    p11 = res["player_stats"][0]
    assert p11["track_id"] == "11"
    assert p11["team"] == "Team A"
    assert p11["crosses"] == 1
    assert p11["crosses_completed"] == 1
    assert p11["cross_accuracy_pct"] == 100.0
    assert p11["final_third_entries"] == 1
    assert p11["box_entries"] == 1


# ------------------------------------------------------------------
# 7. MatchAnalyzer.export_all() ve HTML rapor entegrasyonu
# ------------------------------------------------------------------

def test_match_analyzer_and_html_report_integration(tmp_path):
    # Eski formatta (advanced_passing anahtarı olmayan) özetle bile builder hesaplayabilmeli
    legacy_dir = tmp_path / "legacy_run"
    legacy_dir.mkdir()
    legacy_summary = {
        "fps": 25.0,
        "is_calibrated": True,
        "possession": {"mode": "pitch_meters", "total_frames": 500, "team_a_pct": 52.0, "team_b_pct": 48.0},
        "passes": {
            "mode": "pitch_meters",
            "total_completed_passes": 2,
            "total_turnovers": 1,
            "team_stats": {
                "Team A": {"completed_passes": 2, "turnovers": 1, "attempted_passes": 3, "pass_accuracy_pct": 66.7},
                "Team B": {"completed_passes": 0, "turnovers": 0, "attempted_passes": 0, "pass_accuracy_pct": 0.0},
            },
            "events": [
                _ev(85.0, 8.0, 95.0, 32.0, attack_dir=1, event_type="completed_pass", from_team="Team A", from_track_id="7"),
                _ev(78.0, 62.0, 92.0, 36.0, attack_dir=1, event_type="turnover", from_team="Team A", from_track_id="7"),
                _ev(60.0, 34.0, 78.0, 34.0, attack_dir=1, event_type="completed_pass", from_team="Team A", from_track_id="8"),
            ],
        },
        "pressing": {"status": "ok", "events": [], "team_stats": {}, "player_pressures": []},
        "team_shape": {"status": "ok", "teams": {}},
    }
    (legacy_dir / "match_analytics_summary.json").write_text(
        json.dumps(legacy_summary), encoding="utf-8"
    )

    payload = build_report_payload(str(legacy_dir))
    assert payload["advanced_passing"]["status"] == "ok"
    assert payload["advanced_passing"]["team_stats"]["Team A"]["crosses"] == 2
    assert payload["advanced_passing"]["team_stats"]["Team A"]["cross_accuracy_pct"] == 50.0
    assert payload["advanced_passing"]["team_stats"]["Team A"]["final_third_entries"] == 1
    assert payload["advanced_passing"]["team_stats"]["Team B"]["cross_accuracy_pct"] is None

    html_out = build_match_report(str(legacy_dir), output_path=str(tmp_path / "legacy_report.html"))
    html_text = open(html_out, "r", encoding="utf-8").read()
    assert "http://" not in html_text.lower()
    assert "https://" not in html_text.lower()
    for label in ("Orta", "Başarılı Orta %", "Progresif Pas", "Son 1/3 Girişi", "Ceza Sahası Girişi"):
        assert label in html_text

    # MatchAnalyzer.export_all() çıktısında advanced_passing anahtarı olmalı (kalibrasyonsuz)
    ma_dir = tmp_path / "ma_run"
    summary = MatchAnalyzer(pd.DataFrame(), fps=25.0).export_all(
        output_dir=str(ma_dir), generate_heatmaps=False
    )
    assert "advanced_passing" in summary
    assert summary["advanced_passing"]["status"] == "not_calibrated"
    saved = json.loads((ma_dir / "match_analytics_summary.json").read_text(encoding="utf-8"))
    assert saved["advanced_passing"]["status"] == "not_calibrated"

    # Kalibreli takip verisinden MatchAnalyzer.export_all() -> advanced_passing status='ok'
    rows = []
    fps = 25.0
    for f in range(32):
        # Team A (+x): A1 (84, 8) -> A2 (95, 32) [son 1/3 + kanat -> ceza sahası: başarılı orta + ceza sahası girişi + progresif]
        rows.append({"frame_idx": f, "timestamp_sec": round(f / fps, 3), "track_id": "Agk", "class_name": "goalkeeper", "team": "Team A", "is_predicted": False, "pixel_x": 50.0, "pixel_y": 340.0, "pitch_x": 5.0, "pitch_y": 34.0, "on_pitch": True, "calib_reset": False})
        rows.append({"frame_idx": f, "timestamp_sec": round(f / fps, 3), "track_id": "Bgk", "class_name": "goalkeeper", "team": "Team B", "is_predicted": False, "pixel_x": 1000.0, "pixel_y": 340.0, "pitch_x": 100.0, "pitch_y": 34.0, "on_pitch": True, "calib_reset": False})
        rows.append({"frame_idx": f, "timestamp_sec": round(f / fps, 3), "track_id": "A1", "class_name": "player", "team": "Team A", "is_predicted": False, "pixel_x": 840.0, "pixel_y": 80.0, "pitch_x": 84.0, "pitch_y": 8.0, "on_pitch": True, "calib_reset": False})
        rows.append({"frame_idx": f, "timestamp_sec": round(f / fps, 3), "track_id": "A2", "class_name": "player", "team": "Team A", "is_predicted": False, "pixel_x": 950.0, "pixel_y": 320.0, "pitch_x": 95.0, "pitch_y": 32.0, "on_pitch": True, "calib_reset": False})
        if f <= 6:
            bx, by = 84.0, 8.0
        elif f < 24:
            frac = (f - 6) / 18.0
            bx, by = 84.0 + frac * 11.0, 8.0 + frac * 24.0
        else:
            bx, by = 95.0, 32.0
        rows.append({"frame_idx": f, "timestamp_sec": round(f / fps, 3), "track_id": "ball", "class_name": "ball", "team": None, "is_predicted": False, "pixel_x": bx * 10.0, "pixel_y": by * 10.0, "pitch_x": bx, "pitch_y": by, "on_pitch": True, "calib_reset": False})

    cal_dir = tmp_path / "cal_run"
    cal_sum = MatchAnalyzer(pd.DataFrame(rows), fps=fps).export_all(
        output_dir=str(cal_dir), generate_heatmaps=False
    )
    adv = cal_sum["advanced_passing"]
    assert adv["status"] == "ok"
    assert adv["team_stats"]["Team A"]["crosses"] == 1
    assert adv["team_stats"]["Team A"]["crosses_completed"] == 1
    assert adv["team_stats"]["Team A"]["cross_accuracy_pct"] == 100.0
    assert adv["team_stats"]["Team A"]["box_entries"] == 1
    assert adv["team_stats"]["Team A"]["progressive_passes"] == 1
    assert adv["team_stats"]["Team B"]["cross_accuracy_pct"] is None
    assert len(adv["player_stats"]) == 1
    assert adv["player_stats"][0]["track_id"] == "A1"
