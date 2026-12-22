"""zone_stats.py testleri: sentetik küçük koşu klasörleriyle (gerçek veri dosyalarına dokunmaz)."""
import json
import math
import os

import pandas as pd
import pytest

from modules.zone_stats import _cell, _orient, _half_table, compute_zone_summary, write_zone_summary
import numpy as np


def _ev(kind, ft, tt, sx, sy, ex, ey, sf, ef, fps=50.0):
    return {"event_type": kind, "from_team": ft, "to_team": tt, "start_frame": sf, "end_frame": ef,
            "start_time_sec": round(sf / fps, 3), "end_time_sec": round(ef / fps, 3),
            "start_x": sx, "start_y": sy, "end_x": ex, "end_y": ey}


def _make_run(tmp_path, events, halves=None, step=1, fps=50.0, calibrated=True, n_rows=200):
    halves = halves or [{"period": 1, "start_frame": 0, "end_frame": 10 ** 6, "detection_reason": "initial",
                         "attack_directions": {"Team A": "+x", "Team B": "-x"}}]
    summary = {"fps": fps, "is_calibrated": calibrated,
               "team_shape": {"by_half": halves}, "passes": {"events": events}}
    (tmp_path / "match_analytics_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    frames = np.arange(0, n_rows * step, step)
    # Team A topu kendi yarı sahasında (ham x=10, y=5) kontrol eder
    pd.DataFrame({"frame_idx": frames, "timestamp_sec": frames / fps, "ball_x": 10.0, "ball_y": 5.0,
                  "smoothed_team": "Team A"}).to_csv(tmp_path / "possession_timeline.csv", index=False)
    rows = []
    for f in frames:
        rows.append((f, "player", "Team A", 20.0, 10.0, True))
        rows.append((f, "player", "Team B", 80.0, 60.0, True))
        rows.append((f, "referee", "Referee", 50.0, 30.0, True))
    pd.DataFrame(rows, columns=["frame_idx", "class_name", "team", "pitch_x", "pitch_y", "on_pitch"]
                 ).to_csv(tmp_path / "tracking_data.csv", index=False)
    return str(tmp_path)


def _zone(res, team, lane, third):
    return next(z for z in res["teams"][team]["zones"] if z["lane"] == lane and z["third"] == third)


def test_bolge_sinirlari():
    ox = np.array([0.0, 34.9, 35.0, 69.9, 70.0, 105.0, 50.0, 50.0])
    oy = np.array([0.0, 13.5, 13.6, 27.1, 27.2, 68.0, 40.8, 67.0])
    c = _cell(ox, oy)
    assert list(c[:6]) == [0, 0, 1 * 3 + 1, 1 * 3 + 1, 2 * 3 + 2, 4 * 3 + 2]
    assert c[6] == 3 * 3 + 1 and c[7] == 4 * 3 + 1
    assert _cell(np.array([120.0]), np.array([10.0]))[0] == -1  # saha dışı
    assert _cell(np.array([np.nan]), np.array([10.0]))[0] == -1


def test_yon_cevirme_ve_devre_degisimi():
    halves = [
        {"start_frame": 0, "end_frame": 99, "attack_directions": {"Team A": "+x", "Team B": "-x"}},
        {"start_frame": 100, "end_frame": 200, "attack_directions": {"Team A": "-x", "Team B": "+x"}},
    ]
    starts, dirs = _half_table({"team_shape": {"by_half": halves}})
    fr = np.array([50, 150])
    x, y = np.array([10.0, 10.0]), np.array([5.0, 5.0])
    ax, ay = _orient("Team A", fr, x, y, starts, dirs)
    assert (ax[0], ay[0]) == (10.0, 5.0)            # 1. devre: çevrilmez
    assert (ax[1], ay[1]) == (95.0, 63.0)           # 2. devre: iki eksen de çevrilir
    bx, _ = _orient("Team B", fr, x, y, starts, dirs)
    assert (bx[0], bx[1]) == (95.0, 10.0)


def test_yuzdeler_ve_sayimlar_kaynakla_tutar(tmp_path):
    ev = [_ev("completed_pass", "Team A", "Team A", 10, 5, 30, 20, 10, 40),
          _ev("completed_pass", "Team A", "Team A", 12, 6, 30, 20, 50, 80),
          _ev("turnover", "Team A", "Team B", 60, 30, 61, 31, 100, 130),
          _ev("turnover", "Team B", "Team A", 80, 10, 82, 12, 150, 180)]
    res = compute_zone_summary(_make_run(tmp_path, ev))
    assert res["status"] == "ok"
    for t in ("Team A", "Team B"):
        zs = res["teams"][t]["zones"]
        assert len(zs) == 15
        if t == "Team A":  # topa yalnız Team A sahip
            assert sum(z["possession_pct"] for z in zs) == pytest.approx(100, abs=0.1)
        assert sum(z["presence_pct"] for z in zs) == pytest.approx(100, abs=0.1)
    a = res["teams"]["Team A"]["zones"]
    assert sum(z["passes"] for z in a) == 3 and sum(z["passes_completed"] for z in a) == 2
    assert sum(z["turnovers"] for z in a) == 1 and sum(z["regains"] for z in a) == 1
    b = res["teams"]["Team B"]["zones"]
    assert sum(z["passes"] for z in b) == 1 and sum(z["turnovers"] for z in b) == 1 and sum(z["regains"] for z in b) == 1
    # Team A ham (10,5) -> sol kanat / savunma; ham (60,30) kayıp -> merkez / orta
    assert _zone(res, "Team A", "left_wing", "def")["possession_pct"] == pytest.approx(100, abs=0.1)
    assert _zone(res, "Team A", "center", "mid")["turnovers"] == 1
    # Team B (80,60) çevrilince (25,8): sol kanat / savunma; Team B kazanma (82,12)'de değil, A'nın turnover'ı (61,31)
    assert _zone(res, "Team B", "center", "mid")["regains"] == 1


def test_az_kanitta_bulgu_yok(tmp_path):
    ev = [_ev("turnover", "Team A", "Team B", 60, 30, 61, 31, 100 + i, 120 + i) for i in range(4)]
    res = compute_zone_summary(_make_run(tmp_path, ev))
    assert res["teams"]["Team A"]["insights"] == []
    assert res["teams"]["Team B"]["insights"] == []


def test_yeterli_kanitta_bulgu_var(tmp_path):
    ev = [_ev("turnover", "Team A", "Team B", 60, 30, 61, 31, 100 + 10 * i, 120 + 10 * i) for i in range(6)]
    res = compute_zone_summary(_make_run(tmp_path, ev))
    ins = res["teams"]["Team A"]["insights"]
    assert ins and ins[0]["evidence_count"] == 6 and len(ins[0]["times_sec"]) == 6
    assert len(ins) <= 4 and all("text" in i for i in ins)


def test_eksik_dosya_ve_kalibrasyonsuz(tmp_path):
    assert write_zone_summary(str(tmp_path / "yok")) is None
    res = compute_zone_summary(str(tmp_path))
    assert res["status"] == "insufficient" and res["reason"]
    p = write_zone_summary(str(tmp_path))
    assert p and json.load(open(p, encoding="utf-8"))["status"] == "insufficient"
    d = tmp_path / "k"
    d.mkdir()
    res = compute_zone_summary(_make_run(d, [], calibrated=False))
    assert res["status"] == "insufficient"


def test_nan_yok_ve_dosya_yazilir(tmp_path):
    ev = [_ev("completed_pass", "Team A", "Team A", 10, 5, 30, 20, 10, 40)]
    run = _make_run(tmp_path, ev)
    p = write_zone_summary(run)
    txt = open(p, encoding="utf-8").read()
    assert "NaN" not in txt and "Infinity" not in txt
    json.loads(txt, parse_constant=lambda c: pytest.fail("NaN/Inf: " + c))


def test_frame_step_sure_dogru(tmp_path):
    d1 = tmp_path / "a"
    d1.mkdir()
    res1 = compute_zone_summary(_make_run(d1, [], step=1, n_rows=100))
    d5 = tmp_path / "b"
    d5.mkdir()
    res5 = compute_zone_summary(_make_run(d5, [], step=5, n_rows=100))
    s1 = _zone(res1, "Team A", "left_wing", "def")["possession_sec"]
    s5 = _zone(res5, "Team A", "left_wing", "def")["possession_sec"]
    assert s1 == pytest.approx(100 / 50.0)          # 100 satır x 1 kare / 50 fps
    assert s5 == pytest.approx(100 * 5 / 50.0)      # 100 satır x 5 kare / 50 fps
    assert not math.isnan(s5)
