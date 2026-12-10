"""
test_frame_step.py
------------------
--frame-step N (kare atlama) ve tekil etkin FPS (= kaynak_fps / N) sözleşme testleri:
  - CLI argüman ayrıştırma ve doğrulama
  - VideoProcessor etkin FPS, alt-örnekleme ve çıktı videosu FPS tutarlılığı
  - Sentetik izde N=1 (50 fps) ve N=2 (25 etkin fps) hız/mesafe/0,5 sn azami hız eşitliği
  - Zaman damgaları, pas, pres/karşı pres (5 sn), HTML rapor süresi ve kaynak videodan klip kesimi
  - HybridPitchCalibrator yumuşak geçişinin etkin FPS ile <= 1 sn sınırına uyması
  - evaluate_homography frame_step eşleştirmesi ve API frame_step parametresi
"""

import json
import os
import sys
import threading
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main as main_module
import utils.calibrate_homography as ch
import utils.evaluate_homography as ev
from config import config
from modules.data_exporter import DataExporter
from modules.match_analytics import MatchAnalyzer
from modules.ml_analyzer import MLAnalyzer
from modules.perspective_transformer import PerspectiveTransformer
from modules.pitch_calibrator import (
    AutoPitchCalibrator,
    CalibrationResult,
    HomographyLogWriter,
    HybridPitchCalibrator,
)
from modules.report.builder import build_report_payload
from modules.report.clip_exporter import extract_event_clip
from modules.video_processor import VideoProcessor


def _write_synthetic_video(path: Path, n_frames: int, fps: float = 50.0, size=(160, 120)) -> Path:
    """Her karenin sol üst pikselinde kare indeksini (mod 255) kodlayan sentetik MP4 yazar."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    w, h = size
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (w, h))
    assert writer.isOpened(), f"VideoWriter açılamadı: {path}"
    try:
        for i in range(n_frames):
            # Her kareyi benzersiz tekdüze renkle doldur (mp4v sıkıştırmasına dayanıklı)
            val = int((i * 11) % 240)
            frame = np.full((h, w, 3), val, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    return path


# ------------------------------------------------------------------
# 1. CLI argüman ayrıştırma
# ------------------------------------------------------------------
def test_parse_args_frame_step_default_and_validation():
    default_args = main_module.parse_args([])
    assert default_args.frame_step == 1

    step2 = main_module.parse_args(["--frame-step", "2"])
    assert step2.frame_step == 2

    step4 = main_module.parse_args(["--frame-step", "4"])
    assert step4.frame_step == 4

    for bad in ("0", "-1", "-5", "abc"):
        with pytest.raises(SystemExit):
            main_module.parse_args(["--frame-step", bad])


# ------------------------------------------------------------------
# 2. VideoProcessor: N=2'de etkin FPS yarıya iner ve her 2. kare okunur
# ------------------------------------------------------------------
def test_video_processor_frame_step_halves_effective_fps_and_subsamples(tmp_path):
    src_mp4 = _write_synthetic_video(tmp_path / "src_50fps.mp4", n_frames=20, fps=50.0)
    out_mp4 = tmp_path / "out_step2.mp4"

    with VideoProcessor(str(src_mp4), output_path=None, frame_step=1) as vp1:
        assert vp1.source_fps == pytest.approx(50.0, abs=0.5)
        assert vp1.fps == pytest.approx(50.0, abs=0.5)
        assert vp1.total_frames == 20
        frames_n1 = [(idx, float(f.mean())) for idx, f in vp1.read_frames()]

    assert [idx for idx, _ in frames_n1] == list(range(20))

    with VideoProcessor(str(src_mp4), output_path=str(out_mp4), frame_step=2) as vp2:
        assert vp2.frame_step == 2
        assert vp2.source_fps == pytest.approx(50.0, abs=0.5)
        assert vp2.fps == pytest.approx(vp2.source_fps / 2.0, abs=1e-6)
        assert vp2.source_total_frames == 20
        assert vp2.total_frames == 10
        frames_n2 = []
        for idx, frm in vp2.read_frames():
            frames_n2.append((idx, float(frm.mean())))
            vp2.write_frame(frm)

    # İşlenen kare indeksleri ardışık 0..9 olmalı ve içerik kaynak 0, 2, 4, ..., 18 ile eşleşmeli
    assert [idx for idx, _ in frames_n2] == list(range(10))
    for k, (_idx, mean_val) in enumerate(frames_n2):
        expected_mean = frames_n1[k * 2][1]
        assert mean_val == pytest.approx(expected_mean, abs=2.5)

    # Çıktı videosu etkin FPS (25.0) ve 10 kare ile yazılmış olmalı
    cap = cv2.VideoCapture(str(out_mp4))
    try:
        assert cap.isOpened()
        assert cap.get(cv2.CAP_PROP_FPS) == pytest.approx(25.0, abs=0.5)
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 10
    finally:
        cap.release()

    for bad_step in (0, -2, True):
        with pytest.raises(ValueError):
            VideoProcessor(str(src_mp4), frame_step=bad_step)


# ------------------------------------------------------------------
# 3. Sentetik izde hız / mesafe hesabı N=1 ve N=2'de aynı km/sa çıkar
# ------------------------------------------------------------------
def test_synthetic_track_speed_matches_between_n1_and_n2(tmp_path, monkeypatch):
    """5.0 m/sn (= 18.0 km/sa) sabit hızla koşan oyuncu N=1 (50 fps) ve N=2 (25 fps)'de aynı hızı verir."""
    source_fps = 50.0
    duration_sec = 8.0
    speed_mps = 5.0  # 18.0 km/sa
    expected_kmh = speed_mps * 3.6
    n_source_frames = int(round(source_fps * duration_sec))  # 400 kare

    def _run_exporter(step: int, tag: str) -> tuple[pd.DataFrame, pd.DataFrame, MLAnalyzer]:
        eff_fps = source_fps / step
        exp = DataExporter(
            fps=eff_fps,
            output_dir=str(tmp_path / f"{tag}_step_{step}"),
            flush_interval=0,
            enable_csv=True,
            enable_sql=False,
        )
        for proc_idx, src_idx in enumerate(range(0, n_source_frames, step)):
            t_sec = src_idx / source_fps
            px_m = 20.0 + speed_mps * t_sec
            py_m = 34.0
            det = {
                "bbox": [400.0 + proc_idx, 300.0, 440.0 + proc_idx, 380.0],
                "track_id": 7,
                "class_name": "player",
                "team": "Team A",
                "confidence": 0.95,
                "is_predicted": False,
                "pitch_x": round(px_m, 4),
                "pitch_y": py_m,
                "on_pitch": True,
                "calib_reset": False,
            }
            exp.append_frame_data(proc_idx, [det])
        exp.postprocess()
        csv_path = exp.export_to_csv()
        summary_path = exp.export_distance_summary()
        summary_df = pd.read_csv(summary_path)
        track_df = pd.read_csv(csv_path)
        ml = MLAnalyzer.from_csv(csv_path, fps=None)  # _infer_fps otomatik etkin fps'i bulmalı
        return track_df, summary_df, ml

    # (A) Varsayılan config (SPEED_SMOOTHING_WINDOW_FRAMES=5, SPEED_MAX_WINDOW_SEC=0.5)
    df1, sum1, ml1 = _run_exporter(1, "default")
    df2, sum2, ml2 = _run_exporter(2, "default")

    assert ml1.fps == pytest.approx(50.0, abs=0.05)
    assert ml2.fps == pytest.approx(25.0, abs=0.05)

    # Zaman damgaları: N=2'deki her kare, N=1'deki 2k. karenin saniyesiyle birebir aynı
    assert np.allclose(
        df2["timestamp_sec"].to_numpy(),
        df1["timestamp_sec"].to_numpy()[::2],
        atol=1e-3,
    )

    r1 = sum1.iloc[0]
    r2 = sum2.iloc[0]
    # 0.5 sn sürdürülen azami hız penceresinde kenar etkisi yoktur -> tam 18.0 km/sa
    assert float(r1["max_speed_kmh"]) == pytest.approx(expected_kmh, abs=0.05)
    assert float(r2["max_speed_kmh"]) == pytest.approx(expected_kmh, abs=0.05)
    assert float(r1["max_speed_kmh"]) == pytest.approx(float(r2["max_speed_kmh"]), abs=0.05)
    # Ortalama hız (centered rolling mean uç kırpması payı dahil) N=1 ve N=2'de uyumlu
    assert float(r1["avg_speed_kmh"]) == pytest.approx(expected_kmh, abs=0.25)
    assert float(r2["avg_speed_kmh"]) == pytest.approx(expected_kmh, abs=0.25)
    assert float(r1["avg_speed_kmh"]) == pytest.approx(float(r2["avg_speed_kmh"]), abs=0.2)
    assert float(r1["active_time_sec"]) == pytest.approx(float(r2["active_time_sec"]), abs=0.05)

    # MLAnalyzer adım hızları da N=1 ve N=2'de birebir 18.0 km/sa
    sp1, _ = ml1._compute_player_step_speeds()
    sp2, _ = ml2._compute_player_step_speeds()
    assert float(sp1["speed"].mean()) == pytest.approx(expected_kmh, abs=0.05)
    assert float(sp2["speed"].mean()) == pytest.approx(expected_kmh, abs=0.05)

    # (B) Yumuşatma penceresi = 1 iken N=1 ve N=2 ortalama ve azami hızı birebir 18.00 km/sa
    monkeypatch.setattr(config, "SPEED_SMOOTHING_WINDOW_FRAMES", 1)
    _, sum1_raw, _ = _run_exporter(1, "raw")
    _, sum2_raw, _ = _run_exporter(2, "raw")
    assert float(sum1_raw.iloc[0]["avg_speed_kmh"]) == pytest.approx(expected_kmh, abs=0.02)
    assert float(sum2_raw.iloc[0]["avg_speed_kmh"]) == pytest.approx(expected_kmh, abs=0.02)
    assert float(sum1_raw.iloc[0]["max_speed_kmh"]) == pytest.approx(expected_kmh, abs=0.02)
    assert float(sum2_raw.iloc[0]["max_speed_kmh"]) == pytest.approx(expected_kmh, abs=0.02)


# ------------------------------------------------------------------
# 4. Zaman damgaları, pas, pres/karşı pres, HTML rapor ve klip kesimi
# ------------------------------------------------------------------
def _build_match_scenario_df(step: int, source_fps: float = 50.0) -> pd.DataFrame:
    """
    10 sn (500 kaynak kare @ 50 fps) sentetik maç senaryosu:
      - 0.0 - 2.0 sn: Team A (tid 1) topa sahip (x=30, y=34)
      - 2.0 - 2.6 sn: Top (30,34) -> (45,34) yol alır
      - 2.6 - 4.6 sn: Team A (tid 2) topu alır -> tamamlanan pas (start ~2.0 sn, end ~2.6 sn)
      - 4.6 - 5.2 sn: Top (45,34) -> (55,34) yol alır
      - 5.2 - 8.5 sn: Team B (tid 3) topu kapar -> top kaybı (start ~4.6 sn, end ~5.2 sn)
      - 6.0 - 7.5 sn: Team A (tid 2) 1.5 m mesafede pres yapar -> karşı pres (5 sn pencere içinde!)
    """
    eff_fps = source_fps / step
    n_source = int(round(source_fps * 10.0))  # 500 kare
    rows = []
    for proc_idx, src_idx in enumerate(range(0, n_source, step)):
        t = src_idx / source_fps
        ts = round(proc_idx / eff_fps, 3)

        # Oyuncu konumları
        p1_x, p1_y = 30.0, 34.0
        # tid 2: 6.0-7.5 sn arasında Team B (55, 34) yanına (53.5, 34) gelip pres yapar
        p2_x, p2_y = (53.5, 34.0) if (6.0 <= t <= 7.5) else (45.0, 34.0)
        p3_x, p3_y = 55.0, 34.0
        p4_x, p4_y = 75.0, 34.0

        # Top konumu
        if t < 2.0:
            bx, by = 30.5, 34.0
        elif t < 2.6:
            a = (t - 2.0) / 0.6
            bx, by = 30.5 + a * (44.5 - 30.5), 34.0
        elif t < 4.6:
            bx, by = 44.8, 34.0
        elif t < 5.2:
            a = (t - 4.6) / 0.6
            bx, by = 44.8 + a * (54.8 - 44.8), 34.0
        else:
            bx, by = 54.8, 34.0

        for tid, team, x, y in (
            ("1", "Team A", p1_x, p1_y),
            ("2", "Team A", p2_x, p2_y),
            ("3", "Team B", p3_x, p3_y),
            ("4", "Team B", p4_x, p4_y),
        ):
            rows.append({
                "frame_idx": proc_idx,
                "timestamp_sec": ts,
                "track_id": tid,
                "class_name": "player",
                "team": team,
                "is_predicted": False,
                "pixel_x": x * 10.0,
                "pixel_y": y * 10.0,
                "pitch_x": x,
                "pitch_y": y,
                "on_pitch": True,
                "calib_reset": False,
            })
        rows.append({
            "frame_idx": proc_idx,
            "timestamp_sec": ts,
            "track_id": "ball",
            "class_name": "ball",
            "team": None,
            "is_predicted": False,
            "pixel_x": bx * 10.0,
            "pixel_y": by * 10.0,
            "pitch_x": bx,
            "pitch_y": by,
            "on_pitch": True,
            "calib_reset": False,
        })
    return pd.DataFrame(rows)


def test_timestamps_events_pressing_report_and_clips_stay_accurate_at_n2(tmp_path):
    df1 = _build_match_scenario_df(step=1, source_fps=50.0)
    df2 = _build_match_scenario_df(step=2, source_fps=50.0)

    # _infer_fps kontrolü (fps=None)
    ma1 = MatchAnalyzer(df1, fps=None)
    ma2 = MatchAnalyzer(df2, fps=None)
    assert ma1.fps == pytest.approx(50.0, abs=0.05)
    assert ma2.fps == pytest.approx(25.0, abs=0.05)

    out1 = tmp_path / "run_n1"
    out2 = tmp_path / "run_n2"
    sum1 = ma1.export_all(output_dir=str(out1), generate_heatmaps=False)
    sum2 = ma2.export_all(output_dir=str(out2), generate_heatmaps=False)

    # Pas ve top kaybı sayıları + saniye cinsinden zaman damgaları eşleşmeli
    assert sum1["passes"]["total_completed_passes"] == 1
    assert sum2["passes"]["total_completed_passes"] == 1
    assert sum1["passes"]["total_turnovers"] == 1
    assert sum2["passes"]["total_turnovers"] == 1

    ev1 = sum1["passes"]["events"][0]
    ev2 = sum2["passes"]["events"][0]
    assert ev1["start_time_sec"] == pytest.approx(2.0, abs=0.15)
    assert ev2["start_time_sec"] == pytest.approx(2.0, abs=0.15)
    assert ev1["end_time_sec"] == pytest.approx(2.6, abs=0.15)
    assert ev2["end_time_sec"] == pytest.approx(2.6, abs=0.15)

    # Pres ve karşı pres (5 sn penceresi) saniye cinsinden doğru kalmalı
    pr1 = sum1["pressing"]
    pr2 = sum2["pressing"]
    assert pr1["team_stats"]["Team A"]["counterpress_count"] == 1
    assert pr2["team_stats"]["Team A"]["counterpress_count"] == 1
    pe1 = pr1["events"][0]
    pe2 = pr2["events"][0]
    assert pe1["is_counterpress"] is True
    assert pe2["is_counterpress"] is True
    assert pe1["time_sec"] == pytest.approx(6.0, abs=0.15)
    assert pe2["time_sec"] == pytest.approx(6.0, abs=0.15)
    assert pe1["duration_sec"] == pytest.approx(1.5, abs=0.15)
    assert pe2["duration_sec"] == pytest.approx(1.5, abs=0.15)

    # HTML rapor payload süresi her iki modda ~10.0 sn olmalı
    p1 = build_report_payload(str(out1))
    p2 = build_report_payload(str(out2))
    assert p1["meta"]["fps"] == pytest.approx(50.0, abs=0.05)
    assert p2["meta"]["fps"] == pytest.approx(25.0, abs=0.05)
    assert p1["meta"]["duration_sec"] == pytest.approx(10.0, abs=0.1)
    assert p2["meta"]["duration_sec"] == pytest.approx(10.0, abs=0.1)

    # Klip kesici: N=2'de üretilen olayı kaynak 50 fps videodan doğru saniyede kesmeli
    src_video = _write_synthetic_video(tmp_path / "match_50fps.mp4", n_frames=500, fps=50.0)
    clip_info = extract_event_clip(
        video_path=str(src_video),
        event=ev2,
        output_path=str(tmp_path / "pass_clip.mp4"),
        pre_sec=1.0,
        post_sec=1.0,
        draw_banner=False,
    )
    assert clip_info["fps"] == pytest.approx(50.0, abs=0.5)
    assert clip_info["start_sec"] == pytest.approx(ev2["start_time_sec"] - 1.0, abs=0.1)
    assert clip_info["end_sec"] == pytest.approx(ev2["end_time_sec"] + 1.0, abs=0.1)


# ------------------------------------------------------------------
# 5. HybridPitchCalibrator yumuşak geçişi etkin FPS ile <= 1 sn sürer
# ------------------------------------------------------------------
def test_hybrid_calibrator_blend_duration_uses_effective_fps():
    src_m = np.array([[0.0, 0.0], [105.0, 0.0], [105.0, 68.0], [0.0, 68.0]])
    dst_px = np.array([[180.0, 160.0], [1100.0, 160.0], [1230.0, 630.0], [50.0, 630.0]])
    H_m_to_px, _ = cv2.findHomography(src_m, dst_px, method=0)
    H_base = np.linalg.inv(H_m_to_px)
    shift_08m = np.array([[1.0, 0.0, 0.8], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    H_shifted = shift_08m @ H_base

    class DummyFlow:
        scene_cut_detected = False
        recovered_this_frame = False

        def update(self, frame, dets=None):
            return np.eye(3)

        def reanchor(self, frame, dets=None, keep_keyframe_bank=True, prev_cumulative=None):
            return np.eye(3)

    class DummyCal:
        is_available = True

        def calibrate_frame(self, frame):
            return CalibrationResult(success=True, homography_matrix=H_base, num_keypoints=10)

    dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    for eff_fps in (50.0, 25.0, 10.0):
        pt = PerspectiveTransformer(source_points={}, quiet=True)
        hyb = HybridPitchCalibrator(
            calibrator=DummyCal(),
            transformer=pt,
            motion_tracker=DummyFlow(),
            profile="broadcast",
        )
        hyb.set_fps(eff_fps)
        assert hyb.blend_step_m == pytest.approx(min(hyb.blend_max_step_m, hyb.blend_max_speed_mps / eff_fps))
        # İlk kilidi kur, ardından 0.8 m'lik yumuşak geçiş tetikle
        hyb._accept_blend(dummy_frame, [], np.eye(3), H_base, H_shifted, 0.8, "test")
        blend_duration_sec = hyb._blend_total / eff_fps
        assert blend_duration_sec <= hyb.blend_max_sec + 1e-6


# ------------------------------------------------------------------
# 6. evaluate_homography frame_step desteği
# ------------------------------------------------------------------
def test_evaluate_homography_supports_frame_step(tmp_path):
    src = np.array([[0.0, 0.0], [105.0, 0.0], [105.0, 68.0], [0.0, 68.0]])
    dst = np.array([[180.0, 160.0], [1100.0, 160.0], [1230.0, 630.0], [50.0, 630.0]])
    H_m_to_px, _ = cv2.findHomography(src, dst, method=0)
    H_px_to_m = np.linalg.inv(H_m_to_px)

    lm = ev.label_landmarks_meters()
    names = ["top_left_corner", "halfway_top", "center_spot", "left_penalty_spot"]
    label_rows = []
    for src_f in (100, 200):
        for name in names:
            px = cv2.perspectiveTransform(np.array([[lm[name]]], dtype=np.float64), H_m_to_px)[0, 0]
            label_rows.append((src_f, name, px[0], px[1]))
    labels_path = tmp_path / "labels.csv"
    ch.write_labels_csv(str(labels_path), label_rows)

    # N=2: kaynak kare 100 ve 200 -> log'da işlenen kare 50 ve 100
    log_path = tmp_path / "homography_log.csv"
    with HomographyLogWriter(log_path) as log:
        log.write(50, {"source": "flow", "profile": "fixed"}, H_px_to_m)
        log.write(100, {"source": "flow", "profile": "fixed"}, H_px_to_m)

    res = ev.evaluate(pd.read_csv(log_path), pd.read_csv(labels_path), frame_step=2)
    assert res["valid_table_ratio"] == 1.0
    assert res["median_error_m"] < 0.05


# ------------------------------------------------------------------
# 7. API opsiyonel frame_step parametresi ve alt süreç komutu
# ------------------------------------------------------------------
def test_api_submit_job_frame_step_and_default_executor(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import api.app as api_app_module

    valid_mp4 = _write_synthetic_video(tmp_path / "api_clip.mp4", n_frames=10, fps=50.0, size=(320, 240))
    captured = {}
    done = threading.Event()

    def spy_executor(in_p: Path, out_d: Path, tracker: str, flush: int, frame_step: int = 1) -> None:
        captured["tracker"] = tracker
        captured["flush"] = flush
        captured["frame_step"] = frame_step
        done.set()

    app = api_app_module.create_app(
        jobs_dir=tmp_path / "jobs",
        api_key="test-key-1234567890",
        jwt_secret="test-secret-012345678901234567890123456789",
        rate_limit_per_min=50,
        upload_rate_limit_per_min=50,
        job_executor=spy_executor,
    )
    headers = {"X-API-Key": "test-key-1234567890"}

    with TestClient(app) as client:
        bad = client.post(
            "/api/v1/jobs",
            headers=headers,
            data={"frame_step": "0"},
            files={"file": ("clip.mp4", valid_mp4.read_bytes(), "video/mp4")},
        )
        assert bad.status_code == 400

        ok = client.post(
            "/api/v1/jobs",
            headers=headers,
            data={"tracker": "bytetrack", "flush_interval": "10", "frame_step": "2"},
            files={"file": ("clip.mp4", valid_mp4.read_bytes(), "video/mp4")},
        )
        assert ok.status_code == 202
        assert ok.json()["frame_step"] == 2
        assert done.wait(timeout=3.0)
        assert captured == {"tracker": "bytetrack", "flush": 10, "frame_step": 2}

    # _default_pipeline_executor komut satırı kontrolü
    recorded_cmds = []

    class _FakeRes:
        returncode = 0

    def _fake_run(cmd, **kwargs):
        recorded_cmds.append(list(cmd))
        return _FakeRes()

    monkeypatch.setattr(api_app_module.subprocess, "run", _fake_run)
    api_app_module._default_pipeline_executor(valid_mp4, tmp_path / "e1", frame_step=1)
    api_app_module._default_pipeline_executor(valid_mp4, tmp_path / "e2", frame_step=2)

    assert "--frame-step" not in recorded_cmds[0]
    assert "--frame-step" in recorded_cmds[1]
    idx_fs = recorded_cmds[1].index("--frame-step")
    assert recorded_cmds[1][idx_fs + 1] == "2"
