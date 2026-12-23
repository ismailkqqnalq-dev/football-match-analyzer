"""`BALL_PATH_RFDETR_ENABLED`: top adaylarının ayrı ortamda üretilmesi (alt süreç taklidiyle)."""

import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import main as main_module
from config import config
from modules import ball_candidate_runner as runner
from modules.ball_path import SUMMARY_FILENAME
from utils import ball_candidates_rfdetr as script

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


def test_default_is_off():
    assert config.BALL_PATH_RFDETR_ENABLED is False


def test_script_tiles_and_offsets(tmp_path):
    seen = []

    class _Model:
        def predict(self, tiles, threshold, include_source_image):
            seen.append((len(tiles), {t.shape for t in tiles}, threshold))
            none = SimpleNamespace(xyxy=np.zeros((0, 4)), confidence=np.zeros(0))
            hit = SimpleNamespace(xyxy=np.array([ROW[:4]]), confidence=np.array([0.5]))
            return [none] * (len(tiles) - 1) + [hit]

    video = tmp_path / "v.mp4"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25, (1920, 1080))
    for _ in range(5):
        out.write(np.zeros((1080, 1920, 3), np.uint8))
    out.release()
    payload = script.extract(video, tmp_path / "o.json", _Model(), 2, 0.03, max_frames=4)
    assert seen == [(8, {(640, 640, 3)}, 0.03)] * 2
    # son karo (1280, 440): kutular kare pikseline kaydırılır
    assert payload["frames"] == {k: [[1290.0, 460.0, 1300.0, 470.0, 0.5]] for k in ("0", "2")}


def test_script_missing_weights_returns_error(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("FOOTBALL_RFDETR_PITCH_MODEL_SHA256", "0" * 64)  # saha özeti top modeline uygulanmamalı
    args = ["--input", "yok.mp4", "--output", str(tmp_path / "o.json"), "--weights"]
    assert script.main([*args, str(tmp_path / "yok.pth")]) == 1
    assert "bulunamadı" in capsys.readouterr().err
    (tmp_path / "w.pth").write_bytes(b"x")
    monkeypatch.setattr(script, "load_ball_model", lambda *a: None)
    assert script.main([*args, str(tmp_path / "w.pth"), "--device", "cpu"]) == 1
    assert "Video açılamadı" in capsys.readouterr().err
