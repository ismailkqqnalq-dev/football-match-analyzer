"""`BALL_PATH_RFDETR_ENABLED`: top adaylarının ayrı ortamda üretilmesi (alt süreç taklidiyle)."""

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import main as main_module
from config import config
from modules import ball_candidate_runner as runner
from modules.ball_path import SUMMARY_FILENAME
from utils import ball_candidates_rfdetr as script
from utils import rfdetr_video

ROW = [10.0, 20.0, 20.0, 30.0, 0.5]
GOOD = json.dumps({"sampled_frames": 2, "detected_frames": 2, "model_sha256": "ab", "frames": {"0": [ROW], "12": [ROW, ROW]}})


@pytest.fixture
def env(tmp_path, monkeypatch):
    models = tmp_path / "models"
    models.mkdir()
    (models / "top.pth").write_bytes(b"x")
    (tmp_path / "python.exe").write_bytes(b"")
    monkeypatch.setattr(config, "MODELS_DIR", str(models))
    monkeypatch.setattr(config, "RFDETR_BALL_MODEL_PATH", str(models / "top.pth"))
    monkeypatch.setattr(config, "RFDETR_PYTHON_PATH", str(tmp_path / "python.exe"))
    monkeypatch.setattr(config, "BALL_PATH_RFDETR_ENABLED", True)
    monkeypatch.setattr(config, "BALL_PATH_HI_STRIDE", 2)
    calls = []

    def child(content=GOOD, returncode=0, stderr=""):
        def _run(cmd, **kwargs):
            calls.append((cmd, kwargs))
            if content is not None:
                Path(cmd[cmd.index("--output") + 1]).write_text(content, encoding="utf-8")
            return subprocess.CompletedProcess(cmd, returncode, "", stderr)

        monkeypatch.setattr(subprocess, "run", _run)

    child()
    return SimpleNamespace(tmp=tmp_path, models=models, calls=calls, child=child)


def _prepare(env, *extra):
    return runner.prepare_ball_candidates(main_module.parse_args(["--input", "mac.mp4", *extra]), str(env.tmp))


def _summary(env, run):
    (env.tmp / SUMMARY_FILENAME).write_text('{"n_selected": 3}', encoding="utf-8")
    run.write_summary(str(env.tmp))
    data = json.loads((env.tmp / SUMMARY_FILENAME).read_text(encoding="utf-8"))
    assert data["n_selected"] == 3  # top yolu özeti korunur
    return data["ball_model"]


def test_success_maps_source_frames_to_processed_frames(env):
    run = _prepare(env, "--frame-step", "3", "--max-frames", "10")
    cmd, kwargs = env.calls[0]
    assert kwargs["shell"] is False
    assert cmd[cmd.index("--step") + 1] == "6" and cmd[cmd.index("--max-frames") + 1] == "30"
    assert cmd[cmd.index("--conf") + 1] == str(config.BALL_PATH_RFDETR_CONF)
    assert {k: v.shape for k, v in run.boxes.items()} == {0: (1, 5), 4: (2, 5)}
    s = _summary(env, run)
    assert (s["used"], s["model_sha256"], s["fallback_reason"]) == ("yolo+rfdetr", "ab", None)


def _assert_fallback(env, capsys, expected):
    run = _prepare(env)
    out = capsys.readouterr().out
    assert "[UYARI]" in out and "ESKİ top yoluna" in out and expected in out
    assert run.boxes == {} and run.weights_path is None
    s = _summary(env, run)
    assert s["used"] == "yolo" and expected in s["fallback_reason"]
    assert "ESKİ top yolu kullanıldı" in capsys.readouterr().out


def test_missing_weights(env, capsys):
    (env.models / "top.pth").unlink()
    _assert_fallback(env, capsys, "ağırlığı kullanılamıyor")
    assert env.calls == []


def test_weights_outside_models_dir_rejected(env, capsys, monkeypatch):
    (env.tmp / "disarida.pth").write_bytes(b"x")
    monkeypatch.setattr(config, "RFDETR_BALL_MODEL_PATH", str(env.tmp / "disarida.pth"))
    _assert_fallback(env, capsys, "Dizin dışına")
    assert env.calls == []


def test_missing_python(env, capsys, monkeypatch):
    monkeypatch.setattr(config, "RFDETR_PYTHON_PATH", str(env.tmp / "yok.exe"))
    _assert_fallback(env, capsys, "Python'u bulunamadı")


def test_child_crash(env, capsys):
    env.child(content=None, returncode=1, stderr="Traceback\nCUDA out of memory")
    _assert_fallback(env, capsys, "CUDA out of memory")


@pytest.mark.parametrize("content", [
    None, "{bozuk", "[]", "{}", '{"frames": {"0": [[1, 2]]}}', '{"frames": {"x": [[1, 2, 3, 4, 0.5]]}}',
    '{"frames": {"0": [[1, 2, 3, 4, NaN]]}}', '{"frames": {"0": [{}]}}',
])
def test_bad_or_stale_output(env, capsys, content):
    (env.tmp / runner.OUTPUT_FILENAME).write_text(GOOD, encoding="utf-8")  # eski koşudan kalan dosya
    env.child(content=content)
    _assert_fallback(env, capsys, "okunamadı")


def test_disabled_does_nothing(env, capsys, monkeypatch):
    assert _prepare(env, "--no-ball-path") is None
    assert _prepare(env, "--no-csv", "--no-sql") is None
    monkeypatch.setattr(config, "BALL_PATH_RFDETR_ENABLED", False)
    assert _prepare(env) is None
    assert env.calls == [] and capsys.readouterr().out == ""


@pytest.mark.parametrize("value, expected", [(None, "True"), ("0", "False")])
def test_default_is_on_and_env_turns_it_off(value, expected):
    child_env = {k: v for k, v in os.environ.items() if k != "FOOTBALL_BALL_PATH_RFDETR"}
    if value is not None:
        child_env["FOOTBALL_BALL_PATH_RFDETR"] = value
    out = subprocess.run([sys.executable, "-c", "from config import config; print(config.BALL_PATH_RFDETR_ENABLED)"],
                         cwd=Path(main_module.__file__).parent, env=child_env, capture_output=True, text=True)
    assert out.stdout.strip() == expected, out.stderr


def test_timeout_stops_and_falls_back(env, capsys, monkeypatch):
    video = _video(env.tmp / "v.mp4", 50)
    seen = []

    def _run(cmd, **kwargs):
        seen.append(kwargs["timeout"])
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", _run)
    for extra, seconds in (([], 2.0), (["--max-frames", "25"], 1.0)):  # sınır işlenecek video süresiyle orantılı
        run = _prepare(env, "--input", str(video), *extra)
        assert seen[-1] == pytest.approx(config.RFDETR_TIMEOUT_BASE_SEC + config.RFDETR_TIMEOUT_VIDEO_FACTOR * seconds)
        assert "sınırı aştı" in run.error and "[UYARI]" in capsys.readouterr().out


def _video(path, n_frames, size=(64, 48), color=(0, 0, 0)):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, size)
    for _ in range(n_frames):
        out.write(np.full((size[1], size[0], 3), color, np.uint8))
    out.release()
    return path


def test_script_full_and_rescan_samples(tmp_path):
    seen = []

    class _Model:
        def predict(self, batch, threshold, include_source_image):
            assert batch.shape[1:] == (3, 640, 640) and threshold == 0.03
            assert batch[:, 0].mean() > 0.9 and batch[:, 2].mean() < 0.1  # BGR kare RGB'ye çevrildi, 0-1 arası
            seen.append(len(batch))
            none = SimpleNamespace(xyxy=np.zeros((0, 4)), confidence=np.zeros(0))
            hit = SimpleNamespace(xyxy=np.array([[300.0, 300.0, 310.0, 310.0]]), confidence=np.array([0.5]))
            full = [none] * 7 + [hit]
            return [hit] + full if len(seen) == 4 else full + [hit] * (len(batch) - 8)  # son partide tek karo önde

    video = _video(tmp_path / "v.mp4", 13, (1920, 1080), color=(0, 0, 255))
    payload = script.extract(video, tmp_path / "o.json", _Model(), 2, 0.03, max_frames=12)
    # 0: tam | 4: tam | 8: tam + 2'nin tek karosu | son parti: 6'nın karosu + sağ komşusuz 10 (tam)
    assert seen == [8, 8, 9, 9]
    assert payload["tiles_per_sample"] == round(34 / 6, 2) and payload["sampled_frames"] == 6
    assert set(payload["frames"]) == {"0", "2", "4", "6", "8", "10"}
    assert payload["frames"]["0"] == payload["frames"]["2"] == [[1580.0, 740.0, 1590.0, 750.0, 0.5]]
    assert json.loads((tmp_path / "o.json").read_text(encoding="utf-8")) == payload


def test_tiles_to_rescan_uses_tile_of_top_candidates():
    def row(x, conf, tile):
        return [x, 10.0, x + 9, 19.0, conf, tile]

    weak = [row(100.0 * i, 0.1 - i / 100, (960, 440)) for i in range(1, 9)]
    left = [row(700.0, 0.4, (480, 0)), row(702.0, 0.6, (0, 0))]  # aynı top iki karoda: güvenli olan karo
    assert script.tiles_to_rescan([], []) == []
    assert script.tiles_to_rescan(left, weak[:1]) == [(0, 0), (960, 440)]
    far = [row(50.0 * i, 0.9, (0, 0)) for i in range(script.TRACK_CANDS)] + [row(900.0, 0.05, (1280, 0))]
    assert script.tiles_to_rescan(far) == [(0, 0)]  # sınırın dışında kalan zayıf aday karo açtırmaz


def test_sampled_frames_order_error_and_early_stop(tmp_path, capsys, monkeypatch):
    video = _video(tmp_path / "v.mp4", 20)
    monkeypatch.setattr(rfdetr_video, "PROGRESS_SEC", 0.0)
    reader = rfdetr_video.SampledFrames(video, 3, max_frames=10, label="Deneme")
    assert [i for i, _ in reader] == [0, 3, 6, 9]
    assert (reader.total_frames, reader.sampled) == (10, 4)
    assert "[Deneme] %100" in capsys.readouterr().out
    for _ in rfdetr_video.SampledFrames(video, 1):  # yarıda bırakınca çözücü iş parçacığı asılı kalmaz
        break
    reader = rfdetr_video.SampledFrames(video, 1)
    reader._cap = SimpleNamespace(grab=lambda: 1 / 0, release=lambda: None)
    with pytest.raises(ZeroDivisionError):
        list(reader)


def test_script_missing_weights_returns_error(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("FOOTBALL_RFDETR_PITCH_MODEL_SHA256", "0" * 64)  # saha özeti top modeline uygulanmamalı
    args = ["--input", "yok.mp4", "--output", str(tmp_path / "o.json"), "--weights"]
    assert script.main([*args, str(tmp_path / "yok.pth")]) == 1
    assert "bulunamadı" in capsys.readouterr().err
    (tmp_path / "w.pth").write_bytes(b"x")
    monkeypatch.setattr(script, "load_ball_model", lambda *a: None)
    assert script.main([*args, str(tmp_path / "w.pth"), "--device", "cpu"]) == 1
    assert "Video açılamadı" in capsys.readouterr().err
