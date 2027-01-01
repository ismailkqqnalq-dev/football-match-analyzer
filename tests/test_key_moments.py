"""Önemli an bulucu: santra/bütçe kuralları, kamera geometrisi, güvenli başarısızlık ve rapor bağlantısı."""
import json
import os

import cv2
import numpy as np
import pandas as pd
import pytest

from config import config
from modules.key_moments import background_pitch as bp
from modules.key_moments import finder, runner


def _view(heading_deg, focal=2000.0):
    r = cv2.Rodrigues(np.array([0.0, np.radians(heading_deg), 0.0]))[0]
    return np.r_[cv2.Rodrigues(r)[0].ravel(), np.log(focal)]


# --- liste kuralları ---
def test_kickoffs_ignore_match_start_and_second_half_start():
    scores = np.zeros(4000)
    scores[[10, 900, 905, 2000]] = [0.9, 0.8, 0.95, 0.99]
    assert finder.pick_kickoffs(scores, 0.5, half=2050) == [905]
    assert finder.pick_kickoffs(scores, 0.5, half=None) == [905, 2000]


def test_goal_moment_weighs_danger_by_usual_kickoff_delay():
    puan, danger = np.zeros(300), np.zeros(300)
    puan[130] = 1.0
    danger[[125, 162, 195]] = [0.8, 0.7, 0.99]       # 125: 75 sn önce, fazla erken; 195: santraya çok yakın
    goals = finder.likely_goals(pd.DataFrame({"puan": puan}), danger, [200])
    assert [(g["time_sec"], g["kickoff_sec"]) for g in goals] == [(162.5, 200)]


def test_kickoff_without_attack_is_not_a_goal():
    puan, danger = np.zeros(300), np.full(300, 0.5)
    puan[195] = 1.0
    assert finder.likely_goals(pd.DataFrame({"puan": puan}), danger, [200]) == []


def test_goals_come_first_and_moments_keep_distance():
    danger = np.zeros(200)
    danger[[50, 60, 120]] = [0.9, 0.8, 0.7]
    out = finder.rank_moments(danger, [{"time_sec": 150.5, "likely_goal": True, "score": 1.0, "kickoff_sec": 190}])
    assert [m["time_sec"] for m in out[:3]] == [150.5, 50.5, 120.5]
    times = sorted(m["time_sec"] for m in out)
    assert min(b - a for a, b in zip(times, times[1:])) >= finder.MIN_GAP


def test_clip_budget_counts_seconds():
    m = [{"time_sec": 5.0, "likely_goal": True}] + [{"time_sec": 100.0 * i, "likely_goal": False} for i in range(1, 9)]
    out = finder.select_clips(m, duration=600, per_10min=5)      # 75 sn: 25 + 3 x 15
    assert len(out) == 4
    assert (out[0]["clip_start_sec"], out[0]["clip_end_sec"]) == (0.0, 20.0)


def test_tampered_model_is_not_opened(tmp_path):
    path = tmp_path / "model.joblib"
    path.write_bytes(b"baska dosya")
    with pytest.raises(ValueError, match="parmak izi"):
        finder.load_models(str(path))


# --- kamera geometrisi ---
def test_alignment_recovers_view():
    q = _view(12)
    uv = np.random.default_rng(0).uniform([100, 100], [1800, 900], (60, 2))
    err, found = bp._best_align(bp._rays(uv, q), uv, [1000, 2000, 4000])
    assert err < 1e-6
    np.testing.assert_allclose(found, q, atol=1e-6)


def test_heading_gap_wraps_around():
    assert bp._heading_gap(359, 2) == pytest.approx(3)


def test_camera_solution_interpolates_short_gaps_only():
    pitch = np.array([0, 0, 0, 0, 38, -5, 105, 68], float)
    look = np.r_[bp.ptz._look_at(np.array([0, 38, -5.0]), np.zeros(3)), np.log(1500)]
    track = {"times": np.array([1.0, 1.7, 5.0]), "q": np.tile(look, (3, 1))}
    sol = bp.camera_solution(track, pitch, 60, 10.0, (1920, 1080))
    assert sol.valid[10:18].all()
    assert not sol.valid[:10].any() and not sol.valid[18:50].any() and sol.valid[50]
    x, y = sol.project([13], [960], [540])                        # kamera saha ortasına bakıyor
    assert (x[0], y[0]) == pytest.approx((52.5, 34.0), abs=0.05)


# --- çalıştırıcı ---
@pytest.mark.parametrize("text, sec", [("48:30", 2910), ("1:02:10", 3730), ("90", 90)])
def test_parse_clock(text, sec):
    assert runner.parse_clock(text) == sec


def test_failure_leaves_outputs_and_removes_stale_list(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "KEY_MOMENTS_MODEL_PATH", str(tmp_path / "yok.joblib"))
    csv = tmp_path / config.EXPORT_CSV_FILENAME
    csv.write_text("frame_idx\n1\n", encoding="utf-8")
    stale = tmp_path / "key_moments" / "key_moments.json"
    stale.parent.mkdir()
    stale.write_text("{}", encoding="utf-8")
    assert runner.run_key_moments("yok.mp4", str(tmp_path)) is None
    assert "liste çıkarılmadı" in capsys.readouterr().out
    assert not stale.exists() and csv.read_text(encoding="utf-8") == "frame_idx\n1\n"


def test_box_pixels_use_the_analysed_video_size(tmp_path, monkeypatch):
    """540p kopya verilse de kutular analizdeki 1080p boyutuyla çevrilir (hata: sessizce boş liste çıkıyordu)."""
    points = tmp_path / "pitch_keypoints_rfdetr.json"
    points.write_text(json.dumps({"format": "rfdetr_pitch_keypoints_v1", "num_keypoints": 19, "frame_width": 1920,
                                  "frame_height": 1080, "fps": 25, "step": 20,
                                  "frames": {"0": [[1.0, 1.0, 0.9]] * 19}}), encoding="utf-8")
    video = tmp_path / "kucuk.mp4"
    video.write_bytes(b"x")
    seen = {}
    monkeypatch.setattr(finder, "load_models", lambda path: {})
    monkeypatch.setattr(bp, "locate_pitch", lambda *a: {"pitch": None, "fit": 0.9})
    monkeypatch.setattr(bp, "write_positions", lambda *a: seen.update(size=tuple(a[-1])))
    monkeypatch.setattr(runner, "find_moments", lambda *a: {"status": "ok", "moments": []})
    assert runner.run_key_moments(str(video), str(tmp_path), clips=False) is not None
    assert seen["size"] == (1920, 1080)


def test_clips_are_cut_to_the_window(tmp_path):
    video = str(tmp_path / "v.mp4")
    w = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(300):
        w.write(np.full((48, 64, 3), i % 255, np.uint8))
    w.release()
    moments = [{"rank": 1, "time_sec": 15.5, "likely_goal": True, "clip_start_sec": 5.5, "clip_end_sec": 25.5}]
    runner._write_clips(video, str(tmp_path), moments)
    assert moments[0]["clip"] == "01_00-16_gol.mp4"
    cap = cv2.VideoCapture(str(tmp_path / "clips" / moments[0]["clip"]))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 201
    cap.release()


# --- bağlantılar ---
def test_off_by_default():
    import main

    args = main.parse_args([])
    assert config.KEY_MOMENTS_ENABLED is False and args.key_moments is None
    assert main.parse_args(["--key-moments", "--second-half-start", "48:30"]).second_half_start == 2910


def test_report_gets_list_only_when_it_exists(tmp_path):
    from modules.report.builder import build_report_payload

    (tmp_path / config.EXPORT_ANALYTICS_SUMMARY_FILENAME).write_text('{"fps": 25}', encoding="utf-8")
    assert "key_moments" not in build_report_payload(str(tmp_path))
    os.makedirs(tmp_path / "key_moments")
    data = {"status": "ok", "moments": [{"rank": 1}]}
    (tmp_path / "key_moments" / "key_moments.json").write_text(json.dumps(data), encoding="utf-8")
    assert build_report_payload(str(tmp_path))["key_moments"] == data
