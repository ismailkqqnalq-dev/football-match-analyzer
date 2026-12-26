"""Sabit kamera saha hesabı: bilinen sentetik kamera, yedek, dışa aktarma dosyaları (GPU/model yok)."""
import json
import os
import sqlite3
import sys

import cv2
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main as main_module
from config import config
from modules import pitch_keypoint_runner as runner
from modules import ptz_pitch as pp
from modules.data_exporter import DataExporter
from modules.rfdetr_pitch_calibrator import template_world_meters

CAMERA = np.array([52.5, 100.0, -18.0])
WORLD = template_world_meters("L")
FPS = 25.0
SIZE = (1920, 1080)


def _pose(src_frame, size=SIZE):
    """Kameranın o karedeki dönüşü ve odağı: sol yarıda yavaşça sağa sola çevirir, yakınlaştırır."""
    target = np.array([22.0 + 6.0 * np.sin(src_frame / 90.0), 34.0, 0.0])
    z = target - CAMERA
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1.0], z)
    x /= np.linalg.norm(x)
    f = (1800.0 + 100.0 * np.sin(src_frame / 70.0)) * size[0] / 1920
    return np.vstack([x, np.cross(z, x), z]), f


def _image(world_xy, src_frame, size=SIZE):
    R, f = _pose(src_frame, size)
    c = (np.c_[world_xy, np.zeros(len(world_xy))] - CAMERA) @ R.T
    return np.c_[f * c[:, 0] / c[:, 2] + size[0] / 2, f * c[:, 1] / c[:, 2] + size[1] / 2]


def _keypoints(src_frame, size=SIZE, visible=19, seed=0):
    noise = np.random.default_rng(seed + src_frame).normal(0, 0.5 * size[0] / 1920, (19, 2))  # 1080p eşdeğeri 0,5 px
    uv = _image(WORLD, src_frame, size) + noise
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < size[0]) & (uv[:, 1] >= 0) & (uv[:, 1] < size[1])
    conf = np.where(inside & (np.cumsum(inside) <= visible), 0.9, 0.0)
    return np.c_[uv, conf]


def _ground_error(sol, frame, src_frame, size=SIZE):
    """Saha noktalarını doğru kamerayla görüntüye, tabloyla geri sahaya: metre farkı."""
    truth = np.array([(x, y) for x in (10.0, 22.0, 35.0) for y in (20.0, 34.0, 50.0)])
    uv = _image(truth, src_frame, size)
    X, Y = sol.project(np.full(len(truth), frame), uv[:, 0], uv[:, 1])
    return np.linalg.norm(np.c_[X, Y] - truth, axis=1)


@pytest.mark.parametrize("size", [(1920, 1080), (1280, 720), (1440, 1080)])
def test_synthetic_camera_position_error_under_10cm(size):
    n = 300
    points = {f: _keypoints(f, size) for f in range(0, n, 10)}
    sol = pp.solve(points, [(0, n)], FPS, size, 10)

    assert sol.shots[0]["method"] == "ptz"
    np.testing.assert_allclose(sol.shots[0]["camera_m"], CAMERA, atol=1.5)
    assert sol.valid[:291].all()
    worst = max(_ground_error(sol, f, f, size).max() for f in range(0, 291, 7))
    assert worst < 0.1


def test_frame_step_maps_source_frames(tmp_path):
    """--frame-step 2: JSON kaynak kare numaralı, tablo işlenen kare numaralı."""
    path = tmp_path / "kp.json"
    frames = {str(f): _keypoints(f).tolist() for f in range(0, 600, 10)}
    path.write_text(json.dumps({"step": 10, "frame_width": 1920, "frame_height": 1080, "frames": frames}))
    points, step = pp._load_points(str(path), SIZE, 2, 300)

    assert step == 5 and sorted(points) == list(range(0, 300, 5))
    sol = pp.solve(points, [(0, 300)], FPS / 2, SIZE, step)
    assert max(_ground_error(sol, p, 2 * p).max() for p in range(0, 296, 9)) < 0.1


def test_short_shot_uses_fallback():
    points = {f: _keypoints(f) for f in range(0, 40, 10)}  # 6+ noktalı 4 kare < 6
    sol = pp.solve(points, [(0, 40)], FPS, SIZE, 10)

    assert sol.shots[0]["method"] == "fallback" and sol.valid[:31].all()
    assert np.median(_ground_error(sol, 10, 10)) < 0.6


def test_unreliable_fallback_leaves_frames_empty():
    points = {0: _keypoints(0)}  # pencerede tek anahtar kare: ortanca alınamaz
    sol = pp.solve(points, [(0, 100)], FPS, SIZE, 10)

    assert not sol.valid.any() and sol.shots[0]["covered"] == 0.0
    X, Y = sol.project([0, 50, 500], [900, 900, 900], [700, 700, 700])
    assert np.isnan(X).all() and np.isnan(Y).all()


def test_shot_ranges_follow_log_sources():
    src = ["keypoint_lock", "flow", "none", "none", "flow", "keypoint_lock", "flow"]
    assert pp.shot_ranges(src) == [(0, 2), (2, 5), (5, 7)]


def _export(tmp_path, n=200, size=SIZE, log_header=None):
    """main.py'nin yazdığı biçimde küçük bir dışa aktarma klasörü (eski konumlar: hepsi 1,1)."""
    exporter = DataExporter(fps=FPS, output_dir=str(tmp_path), flush_interval=50)
    player = np.array([[22.0, 34.0]])
    for f in range(n):
        u, v = _image(player, f, size)[0]
        dets = [{"track_id": 1, "bbox": [u - 10, v - 60, u + 10, v], "class_name": "player", "team": "Team A",
                 "confidence": 0.9, "pitch_x": 1.0, "pitch_y": 1.0, "on_pitch": True, "calib_reset": f == 100}]
        exporter.set_frame_blend_shift(f, 0.5, 0.0)
        exporter.append_frame_data(f, dets)
    exporter.postprocess()
    u, v = _image(player, 0, size)[0]
    pd.DataFrame({"frame_idx": [0], "x1": [u - 5], "y1": [v - 10], "x2": [u + 5], "y2": [v], "conf": [0.8],
                  "pitch_x": [1.0], "pitch_y": [1.0]}).to_csv(tmp_path / "ball_candidates.csv", index=False)
    (tmp_path / "ball_candidates_meta.json").write_text(json.dumps({"fps": FPS, "break_frames": [100]}))
    log = pd.DataFrame({"frame_idx": range(n), "source": ["keypoint_lock"] + ["flow"] * (n - 1)})
    for i in range(9):
        log[f"h{i // 3}{i % 3}"] = 1.0
    log["blend_dx_m"] = 0.5
    log["blend_dy_m"] = 0.0
    log.to_csv(tmp_path / config.EXPORT_HOMOGRAPHY_LOG_FILENAME, index=False)
    frames = {str(f): _keypoints(f, size).tolist() for f in range(0, n, 10)}
    kp = tmp_path / "kp.json"
    kp.write_text(json.dumps({"step": 10, "frame_width": size[0], "frame_height": size[1], "frames": frames}))
    return exporter, str(kp)


def _files(tmp_path):
    return {p.name: p.read_bytes() for p in tmp_path.iterdir() if not p.name.endswith(("-wal", "-shm"))}


def test_export_files_updated_consistently(tmp_path, monkeypatch):
    monkeypatch.setattr(pp, "CSV_CHUNK", 64)  # parça sınırları
    exporter, kp = _export(tmp_path)
    before = pd.read_csv(tmp_path / config.EXPORT_CSV_FILENAME)

    sol = pp.apply_ptz_export_dir(str(tmp_path), kp, fps=FPS, image_size=SIZE)

    assert sol is not None and sol.valid[:191].all()
    csv = pd.read_csv(tmp_path / config.EXPORT_CSV_FILENAME)
    others = [c for c in csv.columns if c not in ("pitch_x", "pitch_y", "on_pitch", "calib_reset")]
    pd.testing.assert_frame_equal(csv[others], before[others])
    good = csv[csv.frame_idx <= 190]
    assert np.hypot(good.pitch_x - 22, good.pitch_y - 34).max() < 0.1
    assert good.on_pitch.all() and not csv.calib_reset.any()
    with sqlite3.connect(tmp_path / config.EXPORT_SQL_FILENAME) as conn:
        sql = pd.read_sql_query(f'SELECT * FROM "{config.EXPORT_SQL_TABLE_NAME}" ORDER BY frame_idx', conn)
    np.testing.assert_allclose(sql.pitch_x, csv.pitch_x)
    np.testing.assert_allclose(sql.pitch_y, csv.pitch_y)
    assert not sql.calib_reset.any()
    cand = pd.read_csv(tmp_path / "ball_candidates.csv")
    assert (cand.pitch_x[0], cand.pitch_y[0]) == (csv.pitch_x[0], csv.pitch_y[0])
    assert json.loads((tmp_path / "ball_candidates_meta.json").read_text())["break_frames"] == [0]
    log = pd.read_csv(tmp_path / config.EXPORT_HOMOGRAPHY_LOG_FILENAME)
    assert (log.blend_dx_m == 0).all()
    H = log.loc[0, [f"h{i}{j}" for i in range(3) for j in range(3)]].to_numpy(float).reshape(3, 3)
    p = H @ (csv.pixel_x[0], csv.pixel_y[0], 1.0)
    np.testing.assert_allclose(p[:2] / p[2], (csv.pitch_x[0], csv.pitch_y[0]), atol=0.02)
    assert not [p for p in tmp_path.iterdir() if ".ptz_" in p.name]

    # mesafe özeti yeni tabloyu okur, eski blend kaymasını bir daha düşmez (yerinde duran oyuncu ~0 m)
    exporter.clear_frame_blend_shifts()
    summary = pd.read_csv(exporter.export_distance_summary())
    assert summary.total_distance_m[0] < 3.0   # eski kaymalar düşülseydi ~100 m olurdu


def test_k1_table_warns_about_3x3_approximation():
    sol = pp.PtzSolution(1, SIZE)
    M = np.array([[0.05, 0, -48.0], [0, 0.05, -27.0], [0, 0, 1.0]])
    sol.set(0, M, 2000.0, -0.1)
    H, err = sol.homographies([0])
    assert err[0] > 0.05
    X, _ = sol.project([0], [1720], [1000])
    q = H[0] @ (1720, 1000, 1)
    assert abs(q[0] / q[2] - X[0]) <= err[0] + 0.01


@pytest.mark.parametrize("break_it", ["no_json", "sparse", "solver", "replace", "no_log"])
def test_failure_leaves_files_unchanged(tmp_path, monkeypatch, capsys, break_it):
    _, kp = _export(tmp_path)
    if break_it == "no_json":
        kp = None
    elif break_it == "sparse":
        data = json.loads(open(kp).read())
        data["step"] = 20
        open(kp, "w").write(json.dumps(data))
    elif break_it == "solver":
        monkeypatch.setattr(pp, "solve", lambda *a, **k: (_ for _ in ()).throw(np.linalg.LinAlgError("tekil")))
    elif break_it == "no_log":
        os.remove(tmp_path / config.EXPORT_HOMOGRAPHY_LOG_FILENAME)
    else:  # hedeflerden biri yazılamıyor (ör. Excel'de açık): önce değişenler geri gelir
        real = os.replace

        def failing(src, dst):
            if str(dst).endswith(config.EXPORT_HOMOGRAPHY_LOG_FILENAME) and str(src).endswith(".ptz_tmp"):
                raise PermissionError("kilitli")
            real(src, dst)

        monkeypatch.setattr(os, "replace", failing)
    before = _files(tmp_path)

    assert pp.apply_ptz_export_dir(str(tmp_path), kp, fps=FPS, image_size=SIZE) is None
    assert _files(tmp_path) == before
    assert "[Sabit Kamera] UYARI" in capsys.readouterr().out


def test_runner_splits_ready_json_only_when_enabled(tmp_path, monkeypatch):
    path = tmp_path / "kp2.json"
    frames = {str(f): _keypoints(f).tolist() for f in range(0, 60, 2)}
    path.write_text(json.dumps({"step": 2, "sampled_frames": 30, "frames": frames}))
    argv = ["--pitch-keypoints-json", str(path)]
    args = main_module.parse_args(argv)
    before = dict(vars(args))
    assert runner.prepare_pitch_keypoints(args, str(tmp_path)) is None and vars(args) == before

    monkeypatch.setattr(config, "PITCH_FIXED_CAMERA_ENABLED", True)
    assert runner.prepare_pitch_keypoints(args, str(tmp_path)) is None
    assert args.ptz_keypoints_json == str(path)
    live = json.loads(open(args.pitch_keypoints_json).read())
    assert sorted(map(int, live["frames"])) == [0, 20, 40]
    assert (live["step"], live["sampled_frames"], live["detected_frames"]) == (20, 3, 3)


def test_runner_generates_dense_points_and_live_subset(tmp_path, monkeypatch):
    calls = []

    def fake_run(script, video, output, weights, step, max_frames=None):
        calls.append(step)
        frames = {str(f): _keypoints(f).tolist() for f in range(0, 100, step)}
        output.write_text(json.dumps({"step": step, "frames": frames}))
        return "w.pth"

    monkeypatch.setattr(runner, "run_rfdetr_script", fake_run)
    monkeypatch.setattr(config, "PITCH_FIXED_CAMERA_ENABLED", True)
    args = main_module.parse_args(["--input", "m.mp4", "--pitch-keypoint-source", "rfdetr"])
    runner.prepare_pitch_keypoints(args, str(tmp_path))

    assert calls == [10]
    read = lambda p: sorted(map(int, json.loads(open(p).read())["frames"]))
    assert read(args.ptz_keypoints_json) == list(range(0, 100, 10))
    assert read(args.pitch_keypoints_json) == list(range(0, 100, 20))


@pytest.mark.parametrize("enabled", [False, True])
def test_main_calls_step_only_when_enabled(tmp_path, monkeypatch, enabled):
    from tests import test_video_ball_path as harness

    calls = []

    def fake_apply(export_dir, keypoints_json, **kwargs):
        calls.append((export_dir, keypoints_json, kwargs))
        return None

    monkeypatch.setattr(pp, "apply_ptz_export_dir", fake_apply)
    monkeypatch.setattr(config, "PITCH_FIXED_CAMERA_ENABLED", enabled)
    _, _, exp = harness._run(monkeypatch, tmp_path)

    assert len(calls) == int(enabled)
    if enabled:
        assert calls[0][1] is None and calls[0][2]["image_size"] == (harness.W, harness.H)
    assert (exp / config.EXPORT_CSV_FILENAME).is_file()
