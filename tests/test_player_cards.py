"""Oyuncu kartları ve güven kutusu: kart şartları, dürüstlük kapıları, kaçış ve tarayıcıda çizim."""

import json
import os
import subprocess
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.report.builder import build_match_report
from modules.report.player_cards import GRID_X, GRID_Y, MAX_CARDS_PER_TEAM, build_player_cards
from tests.test_report_tactics import _browser, _data, make_run

FPS = 10.0


def _track(tid, team, x, y, sec=30, start=0, **extra):
    return [{"frame_idx": start + i, "timestamp_sec": (start + i) / FPS, "track_id": tid, "class_name": "player",
             "team": team, "is_predicted": False, "pitch_x": x, "pitch_y": y, **extra} for i in range(int(sec * FPS))]


def _analytics(controlled=600, total=1000, dirs=("+x", "-x"), events=()):
    return {"fps": FPS, "is_calibrated": True,
            "possession": {"total_frames": total, "controlled_frames": controlled},
            "passes": {"events": list(events)},
            "team_shape": {"by_half": [{"start_frame": 0, "detection_reason": "initial",
                                        "attack_directions": {"Team A": dirs[0], "Team B": dirs[1]}}]}}


def _cards(tmp_path, rows, physical=None, **kw):
    pd.DataFrame(rows).to_csv(tmp_path / "tracking_data.csv", index=False)
    if physical:
        pd.DataFrame(physical).to_csv(tmp_path / "player_distance_summary.csv", index=False)
    return build_player_cards(str(tmp_path), _analytics(**kw))


def test_kisa_tahmini_hakem_ve_takimi_degisen_iz_kart_almaz(tmp_path):
    rows = (_track("1", "Team A", 80, 10) + _track("2", "Team A", 50, 30, sec=19)
            + _track("3", "Referee", 50, 30) + _track("4", "Team A", 40, 30, sec=20)
            + _track("4", "Team B", 40, 30, sec=15, start=200)
            + _track("5", "Team B", 40, 30, sec=30, is_predicted=True) + _track("6", "Team B", 20, 60))
    pc = _cards(tmp_path, rows)["player_cards"]
    assert {t: [c["track_id"] for c in cs] for t, cs in pc["teams"].items()} == {"Team A": ["1"], "Team B": ["6"]}
    assert pc["hidden"] == {"short": 1, "mixed_team": 1, "over_limit": 0}
    assert pc["teams"]["Team A"][0]["seen_sec"] == 30.0


def test_isi_haritasi_hucum_yonune_cevrilir(tmp_path):
    pc = _cards(tmp_path, _track("1", "Team A", 82, 10) + _track("6", "Team B", 23, 58))["player_cards"]
    a, b = pc["teams"]["Team A"][0], pc["teams"]["Team B"][0]
    # B ters yöne oynuyor: (23, 58) -> (82, 10); iki kart da aynı yeri göstermeli
    assert a["heat"].index(100) == b["heat"].index(100) == int(10 / 68 * GRID_Y) * GRID_X + int(82 / 105 * GRID_X)
    assert a["main_area"] == b["main_area"] == "Sol kanat / Hücum bölümü"
    pc = _cards(tmp_path, _track("1", "Team A", 80, 10), dirs=(None, None))["player_cards"]
    assert pc["teams"]["Team A"][0]["oriented"] is False and pc["teams"]["Team A"][0]["main_area"] is None


def test_mesafe_ve_pas_mevcut_dosyalardan_gelir_guvenilmeyen_verilmez(tmp_path):
    ev = [{"event_type": "completed_pass", "from_track_id": "1", "to_track_id": "2"},
          {"event_type": "turnover", "from_track_id": "1", "to_track_id": "6"}]
    phys = [{"track_id": 1, "active_time_sec": 28, "total_distance_m": 70.0, "avg_speed_kmh": 9.0, "max_speed_kmh": 37.5},
            {"track_id": 2, "active_time_sec": 10, "total_distance_m": 20.0, "avg_speed_kmh": 7.2, "max_speed_kmh": 12.0}]
    rows = _track("1", "Team A", 80, 10) + _track("2", "Team A", 50, 30)
    one, two = _cards(tmp_path, rows, phys, events=ev)["player_cards"]["teams"]["Team A"]
    assert one["physical"]["distance_m"] == 70.0 and one["physical"]["max_speed_kmh"] is None  # insan üstü hız
    assert two["physical"] is None  # sürenin yarısından azı ölçülmüş
    assert one["passes"] == {"given": 1, "received": 0, "lost": 1} and two["passes"]["received"] == 1


def test_guven_kapilari(tmp_path):
    good = _track("1", "Team A", 80, 10)
    assert _cards(tmp_path, good)["trust"]["warnings"] == []
    out = _cards(tmp_path, good, controlled=100)
    assert out["trust"]["ball"]["status"] == "bad" and out["player_cards"]["teams"]["Team A"][0]["passes"] is None
    # saha oturmadı: konum yok ya da saha dışına fırlamış
    out = _cards(tmp_path, good + _track("2", "Team B", None, None) + _track("3", "Team B", 9000, 5))
    assert out["trust"]["pitch"]["status"] == "bad" and out["player_cards"]["status"] == "insufficient"
    out = _cards(tmp_path, good + _track("4", "Team A", 40, 30, sec=20) + _track("4", "Team B", 40, 30, 15, 200))
    assert out["trust"]["team"]["status"] == "warn"


def test_parca_parca_okuma_ve_atlanan_kare(tmp_path, monkeypatch):
    rows = [r for r in _track("1", "Team A", 80, 10, sec=60) if r["frame_idx"] % 2 == 0]
    whole = _cards(tmp_path, rows)
    monkeypatch.setattr("modules.report.player_cards._CHUNK", 37)
    assert _cards(tmp_path, rows) == whole
    assert whole["player_cards"]["teams"]["Team A"][0]["seen_sec"] == 60.0


def test_kart_siniri(tmp_path):
    rows = [r for i in range(MAX_CARDS_PER_TEAM + 2) for r in _track(str(i), "Team A", 50, 30, sec=20 + i)]
    pc = _cards(tmp_path, rows)["player_cards"]
    assert len(pc["teams"]["Team A"]) == MAX_CARDS_PER_TEAM and pc["hidden"]["over_limit"] == 2
    assert pc["teams"]["Team A"][0]["track_id"] == str(MAX_CARDS_PER_TEAM + 1)  # en uzun önce


def test_takip_verisi_yoksa_eski_rapor_degismez(tmp_path):
    data = _data(open(build_match_report(str(make_run(tmp_path))), encoding="utf-8").read())
    assert data["trust"] is None and data["player_cards"]["status"] == "not_available"


@pytest.mark.skipif(_browser() is None, reason="Chrome/Edge yok")
def test_tarayicida_kart_uyari_ve_kacis(tmp_path):
    evil = '<img src=x onerror="alert(1)">'
    rows = _track(evil, "Team A", 80, 10) + _track("6", "Team B", 20, 60)
    for i, (controlled, placed, n_cards, texts) in enumerate((
            (900, True, 2, ["Göründüğü süre"]),
            (100, True, 2, ["Topun kimde olduğu", "Bu ekran gösterilmiyor"]),
            (900, False, 0, ["Saha çizgileri bu görüntüye oturtulamadı", "Oyuncu kartı çıkarılamadı"]))):
        run = make_run(tmp_path, name=f"r{i}")
        pd.DataFrame(rows if placed else [{**r, "pitch_x": None} for r in rows]).to_csv(run / "tracking_data.csv", index=False)
        path = run / "match_analytics_summary.json"
        path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), **_analytics(controlled)}), encoding="utf-8")
        out = build_match_report(str(run))
        dom = subprocess.run([_browser(), "--headless=new", "--disable-gpu", "--no-sandbox",
                              f"--user-data-dir={tmp_path / ('prof%d' % i)}", "--dump-dom", "file:///" + out.replace("\\", "/")],
                             capture_output=True, text=True, timeout=90, encoding="utf-8").stdout
        assert dom.count('class="pc-card"') == n_cards, dom[-500:]
        assert "<img src=x" not in dom
        for t in texts:
            assert t in dom.split('id="match-report-data"')[0], t
