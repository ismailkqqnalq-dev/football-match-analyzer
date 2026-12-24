"""`--pitch-keypoint-source rfdetr`: alt süreç taklidiyle başarı ve başarısızlık yolları."""

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import main as main_module
from config import config
from modules import pitch_keypoint_runner as runner

KPS = [[float(i), float(i), 0.9] for i in range(19)]
GOOD = json.dumps({"sampled_frames": 1, "detected_frames": 1, "model_sha256": "ab", "frames": {"0": KPS}})


@pytest.fixture
def env(tmp_path, monkeypatch):
    models = tmp_path / "models"
    models.mkdir()
    (models / "v7.pth").write_bytes(b"x")
    python_exe = tmp_path / "python.exe"
    python_exe.write_bytes(b"")
    monkeypatch.setattr(config, "MODELS_DIR", str(models))
    monkeypatch.setattr(config, "RFDETR_PITCH_LOCAL_MODEL_PATH", str(models / "v7.pth"))
    monkeypatch.setattr(config, "RFDETR_PYTHON_PATH", str(python_exe))
    monkeypatch.setattr(config, "PITCH_KEYPOINT_SOURCE", "yolo_pose")
    monkeypatch.setattr(config, "SOURCE_CALIBRATION_POINTS", {})
    calls = []

    def fake_child(content=GOOD, returncode=0, stderr=""):
        def _run(cmd, **kwargs):
            calls.append((cmd, kwargs))
            if content is not None:
                Path(cmd[cmd.index("--output") + 1]).write_text(content, encoding="utf-8")
            return subprocess.CompletedProcess(cmd, returncode, "", stderr)

        monkeypatch.setattr(subprocess, "run", _run)

    fake_child()
    return SimpleNamespace(tmp=tmp_path, models=models, calls=calls, child=fake_child)


def _args(*extra):
    return main_module.parse_args(["--input", "mac & del.mp4", "--pitch-keypoint-source", "rfdetr", *extra])


def test_success_switches_to_generated_json(env):
    args = _args("--max-frames", "10", "--frame-step", "3")
    run = runner.prepare_pitch_keypoints(args, str(env.tmp))

    assert args.pitch_keypoint_source == "rfdetr_json"
    assert args.pitch_keypoints_json == str(env.tmp.resolve() / runner.OUTPUT_FILENAME)
    cmd, kwargs = env.calls[0]
    assert isinstance(cmd, list) and kwargs["shell"] is False
    assert cmd[cmd.index("--input") + 1].endswith("mac & del.mp4")
    assert cmd[cmd.index("--max-frames") + 1] == "30"
    s = run.summary({"model_calls": 90, "model_success": 45})
    assert (s["used"], s["model_sha256"], s["calibration_success_pct"]) == ("rfdetr", "ab", 50.0)


def _assert_loud_fallback(env, capsys, expected):
    args = _args()
    run = runner.prepare_pitch_keypoints(args, str(env.tmp))
    out = capsys.readouterr().out
    assert args.pitch_keypoint_source == "yolo_pose" and args.pitch_keypoints_json is None
    assert "[UYARI]" in out and "ESKİ YOLO" in out and expected in out
    run.print_summary({"model_calls": 3328, "model_success": 7})
    out = capsys.readouterr().out
    assert "ESKİ YOLO" in out and "%0.2 (7/3328)" in out and expected in out
    assert run.summary()["used"] == "yolo_pose" and run.weights_path is None


def test_missing_weights(env, capsys):
    (env.models / "v7.pth").unlink()
    _assert_loud_fallback(env, capsys, "ağırlığı kullanılamıyor")
    assert env.calls == []


def test_weights_outside_models_dir_rejected(env, capsys, monkeypatch):
    outside = env.tmp / "disarida.pth"
    outside.write_bytes(b"x")
    monkeypatch.setattr(config, "RFDETR_PITCH_LOCAL_MODEL_PATH", str(outside))
    _assert_loud_fallback(env, capsys, "Dizin dışına")
    assert env.calls == []


def test_missing_python(env, capsys, monkeypatch):
    monkeypatch.setattr(config, "RFDETR_PYTHON_PATH", str(env.tmp / "yok.exe"))
    _assert_loud_fallback(env, capsys, "Python'u bulunamadı")


def test_child_crash(env, capsys):
    env.child(content=None, returncode=1, stderr="Traceback\nCUDA out of memory")
    _assert_loud_fallback(env, capsys, "CUDA out of memory")


@pytest.mark.parametrize("content", ["{bozuk", "[]", '{"frames": {"0": [[{}]]}}', '{"frames": {}}'])
def test_bad_json(env, capsys, content):
    env.child(content=content)
    _assert_loud_fallback(env, capsys, "RF-DETR")


def test_stale_output_not_reused(env, capsys):
    (env.tmp / runner.OUTPUT_FILENAME).write_text(GOOD, encoding="utf-8")
    env.child(content=None)
    _assert_loud_fallback(env, capsys, "okunamadı")


@pytest.mark.parametrize("extra", [[], ["--pitch-keypoint-source", "yolo_pose"], ["--pitch-keypoints-json", "k.json"]])
def test_other_sources_untouched(env, capsys, extra):
    args = main_module.parse_args(extra)
    before = dict(vars(args))
    assert runner.prepare_pitch_keypoints(args, str(env.tmp)) is None
    assert vars(args) == before and env.calls == [] and capsys.readouterr().out == ""


def test_config_source_enables_and_explicit_json_wins(env, monkeypatch):
    monkeypatch.setattr(config, "PITCH_KEYPOINT_SOURCE", "rfdetr")
    assert runner.prepare_pitch_keypoints(main_module.parse_args(["--pitch-keypoints-json", "k.json"]), str(env.tmp)) is None
    assert runner.prepare_pitch_keypoints(main_module.parse_args([]), str(env.tmp)) is not None


@pytest.mark.parametrize("value, expected", [(None, "auto"), ("yolo_pose", "yolo_pose"), ("rfdetr", "rfdetr")])
def test_default_source_is_auto_and_env_wins(value, expected):
    child_env = {k: v for k, v in os.environ.items() if k != "FOOTBALL_PITCH_KEYPOINT_SOURCE"}
    if value:
        child_env["FOOTBALL_PITCH_KEYPOINT_SOURCE"] = value
    out = subprocess.run([sys.executable, "-c", "from config import config; print(config.PITCH_KEYPOINT_SOURCE)"],
                         cwd=Path(main_module.__file__).parent, env=child_env, capture_output=True, text=True, check=True)
    assert out.stdout.split() == [expected]


def test_auto_uses_rfdetr_when_weights_and_python_exist(env, monkeypatch, capsys):
    monkeypatch.setattr(config, "PITCH_KEYPOINT_SOURCE", "auto")
    args = main_module.parse_args(["--input", "mac.mp4"])
    run = runner.prepare_pitch_keypoints(args, str(env.tmp))
    assert args.pitch_keypoint_source == "rfdetr_json" and len(env.calls) == 1
    assert run.summary()["used"] == "rfdetr" and "[UYARI]" not in capsys.readouterr().out


@pytest.mark.parametrize("missing, expected", [("weights", "ağırlığı yok"), ("python", "ortamı"), ("outside", "ağırlığı yok")])
def test_auto_falls_back_with_one_line_warning(env, monkeypatch, capsys, missing, expected):
    monkeypatch.setattr(config, "PITCH_KEYPOINT_SOURCE", "auto")
    if missing == "weights":
        (env.models / "v7.pth").unlink()
    elif missing == "python":
        monkeypatch.setattr(config, "RFDETR_PYTHON_PATH", str(env.tmp / "yok.exe"))
    else:  # models/ dışındaki ağırlık kabul edilmez
        (env.tmp / "disarida.pth").write_bytes(b"x")
        monkeypatch.setattr(config, "RFDETR_PITCH_LOCAL_MODEL_PATH", str(env.tmp / "disarida.pth"))
    args = main_module.parse_args(["--input", "mac.mp4"])
    run = runner.prepare_pitch_keypoints(args, str(env.tmp))
    out = capsys.readouterr().out
    assert args.pitch_keypoint_source == "yolo_pose" and env.calls == []
    assert out.count("\n") == 1 and out.startswith("[UYARI]") and expected in out
    assert run.summary()["used"] == "yolo_pose"


@pytest.mark.parametrize("extra, called", [
    (["--pitch-keypoint-source", "yolo_pose"], False), (["--pitch-keypoints-json", "k.json"], False),
    (["--pitch-keypoint-source", "rfdetr"], True), (["--no-auto-calibrate"], False),
])
def test_explicit_choice_beats_auto(env, monkeypatch, capsys, extra, called):
    monkeypatch.setattr(config, "PITCH_KEYPOINT_SOURCE", "auto")
    args = main_module.parse_args(["--input", "mac.mp4", *extra])
    runner.prepare_pitch_keypoints(args, str(env.tmp))
    assert bool(env.calls) is called and "[UYARI]" not in capsys.readouterr().out


def test_no_auto_calibrate_skips_child_and_json_conflict_exits(env):
    args = _args("--no-auto-calibrate")
    assert runner.prepare_pitch_keypoints(args, str(env.tmp)) is None
    assert args.pitch_keypoint_source == "yolo_pose" and env.calls == []
    with pytest.raises(SystemExit):
        runner.prepare_pitch_keypoints(_args("--pitch-keypoints-json", "k.json"), str(env.tmp))


@pytest.mark.parametrize("argv, expected", [([], None), (["--pitch-keypoint-source", "rfdetr"], "rfdetr")])
def test_start_ui_passes_source_to_analysis_env(monkeypatch, argv, expected):
    import uvicorn
    from utils import start_ui

    monkeypatch.setattr(os, "environ", {k: v for k, v in os.environ.items() if k != "FOOTBALL_PITCH_KEYPOINT_SOURCE"})
    monkeypatch.setattr(uvicorn, "Config", lambda *a, **k: None)
    monkeypatch.setattr(uvicorn, "Server", lambda cfg: SimpleNamespace(run=lambda: None))
    monkeypatch.setattr(start_ui, "_wait_ready", lambda port: False)
    assert start_ui.main(["--no-browser", *argv]) == 0
    assert os.environ.get("FOOTBALL_PITCH_KEYPOINT_SOURCE") == expected


def _hybrid_stats(tmp_path, frames, meta, idxs, **cal_kwargs):
    """Verilen karelerde kalibrasyon dener; nokta JSON'ında yalnız `frames` kareleri vardır."""
    from modules.perspective_transformer import PerspectiveTransformer
    from modules.pitch_calibrator import HybridPitchCalibrator
    from modules.rfdetr_pitch_calibrator import RFDETRPitchCalibrator

    path = tmp_path / "kp.json"
    path.write_text(json.dumps({**meta, "frames": {str(i): KPS for i in frames}}), encoding="utf-8")
    cal = RFDETRPitchCalibrator(json_path=path, line_refine=False, **cal_kwargs)
    hybrid = HybridPitchCalibrator(cal, PerspectiveTransformer(source_points={}, quiet=True), SimpleNamespace())
    for i in idxs:
        cal.set_frame_index(i)
        hybrid._calibrate(np.zeros((1080, 1920, 3), dtype=np.uint8))
    return hybrid.stats


def test_success_rate_ignores_only_frames_where_model_never_ran(tmp_path):
    # Adım 5: 0 ve 10'da nokta var, 5'te arandı ama bulunamadı, kalan 9 karede hiç aranmadı
    stats = _hybrid_stats(tmp_path, [0, 10], {"step": 5}, range(12))
    assert (stats["model_calls"], stats["model_unsampled"], stats["model_success"]) == (12, 9, 0)

    s = runner.PitchModelRun().summary({**stats, "model_success": 1})
    assert (s["calibration_calls"], s["calibration_unsampled"], s["calibration_success_pct"]) == (3, 9, 33.3)


def test_unsampled_check_uses_frame_step_and_frame_gap(tmp_path):
    # Analiz 3 karede bir çalışıyor: analiz karesi i, videonun 3*i. karesi
    stats = _hybrid_stats(tmp_path, [0], {"step": 6}, range(5), frame_step=3)
    assert stats["model_unsampled"] == 2
    # En çok 1 kare uzaktaki nokta kullanılabiliyorsa 4, 5, 6 numaralı kareler aranmış sayılır
    stats = _hybrid_stats(tmp_path, [0], {"step": 5}, range(2, 7), max_frame_gap=1)
    assert stats["model_unsampled"] == 2


def test_missing_points_count_as_failure_when_step_is_unknown(tmp_path):
    assert _hybrid_stats(tmp_path, [0], {}, range(4))["model_unsampled"] == 0


def test_print_summary_names_weights_file_and_unsampled_frames(capsys):
    run = runner.PitchModelRun(weights_path=os.path.join("models", "saha_v12.pth"))
    run.print_summary({"model_calls": 65, "model_success": 5, "model_unsampled": 57})
    out = capsys.readouterr().out
    assert "RF-DETR (saha_v12)" in out and "%62.5 (5/8)" in out and "57 karedeki" in out
    runner.PitchModelRun().print_summary({"model_calls": 4, "model_unsampled": 4})
    assert "ölçülemedi" in capsys.readouterr().out
