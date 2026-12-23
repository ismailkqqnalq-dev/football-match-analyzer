"""Web arayüzü: saha modeli seçimi, güven özeti ve manifestteki saha modeli kaydı."""

import json
from pathlib import Path
import time

import pytest
from fastapi.testclient import TestClient

import api.app as api_app
from config import config
from modules.model_manifest import resolve_pitch_model_path, write_model_manifest
from modules.report.builder import build_match_report

KEY = "test-anahtar-123"


def test_manifest_rfdetr_json_without_env_does_not_record_yolo_model(tmp_path, monkeypatch):
    yolo = tmp_path / "football_pitch_pose.pt"
    yolo.write_bytes(b"eski")
    monkeypatch.setattr(config, "PITCH_KEYPOINT_MODEL_PATH", str(yolo))
    monkeypatch.setattr(config, "RFDETR_PITCH_MODEL_PATH", "")
    path = write_model_manifest(str(tmp_path), pitch_model_path=resolve_pitch_model_path("rfdetr_json"),
                                extra={"pitch_keypoint_source": "rfdetr_json"})  # main.py ile aynı çağrı
    pitch = json.loads(Path(path).read_text(encoding="utf-8"))["models"]["pitch_calibrator"]
    assert pitch["filename"] is None and pitch["sha256"] is None


@pytest.fixture
def rfdetr(tmp_path, monkeypatch):
    """İyi saha modeli kurulu gibi: sahte Python ve ağırlık."""
    models = tmp_path / "models"
    models.mkdir()
    weights = models / "v7.pth"
    weights.write_bytes(b"x")
    python_exe = tmp_path / "python.exe"
    python_exe.write_bytes(b"")
    monkeypatch.setattr(config, "MODELS_DIR", str(models))
    monkeypatch.setattr(config, "RFDETR_PITCH_LOCAL_MODEL_PATH", str(weights))
    monkeypatch.setattr(config, "RFDETR_PYTHON_PATH", str(python_exe))
    return {"weights": weights, "python": python_exe}


def _submit(tmp_path, monkeypatch, data):
    """Varsayılan yürütücüyle iş gönderir; analiz alt süreci taklit edilir."""
    cmds = []

    def fake_run(cmd, **kwargs):
        cmds.append(list(cmd))
        return type("R", (), {"returncode": 0})()

    monkeypatch.setattr(api_app.subprocess, "run", fake_run)
    monkeypatch.setattr(api_app, "validate_video_file", lambda *a, **k: {"ok": True})
    app = api_app.create_app(jobs_dir=tmp_path / "jobs", api_key=KEY)
    with TestClient(app) as client:
        r = client.post("/api/v1/jobs", headers={"X-API-Key": KEY}, data=data,
                        files={"file": ("a.mp4", b"x" * 100, "video/mp4")})
        if r.status_code == 202:
            for _ in range(50):
                if cmds:
                    break
                time.sleep(0.1)
    return r, cmds


@pytest.mark.parametrize("data", [{}, {"pitch_model": "default"}])
def test_default_command_unchanged(tmp_path, monkeypatch, rfdetr, data):
    r, cmds = _submit(tmp_path, monkeypatch, data)
    assert r.status_code == 202, r.text
    assert "--pitch-keypoint-source" not in cmds[0]
    assert cmds[0][-2:] == ["--tracker", config.TRACKER_TYPE]


def test_rfdetr_choice_adds_flag(tmp_path, monkeypatch, rfdetr):
    r, cmds = _submit(tmp_path, monkeypatch, {"pitch_model": "rfdetr"})
    assert r.status_code == 202, r.text
    assert cmds[0][-2:] == ["--pitch-keypoint-source", "rfdetr"]


@pytest.mark.parametrize("value", ["rfdetr_json", "yolo_pose", "rfdetr --no-video", "x & del"])
def test_invalid_choice_rejected(tmp_path, monkeypatch, rfdetr, value):
    r, cmds = _submit(tmp_path, monkeypatch, {"pitch_model": value})
    assert r.status_code == 400 and cmds == []


@pytest.mark.parametrize("missing, reason", [("weights", "ağırlığı"), ("python", "ortamı")])
def test_rfdetr_unavailable(tmp_path, monkeypatch, rfdetr, missing, reason):
    rfdetr[missing].unlink()
    r, cmds = _submit(tmp_path, monkeypatch, {"pitch_model": "rfdetr"})
    assert r.status_code == 409 and reason in r.json()["detail"] and cmds == []
    page = TestClient(api_app.create_app(jobs_dir=tmp_path / "j2", api_key=KEY, local_ui=True)).get("/").text
    assert 'name="rfdetr-unavailable"' in page and reason in page
    assert str(tmp_path) not in page  # sunucudaki dosya yolu sayfaya sızmaz


def test_page_has_no_unavailable_meta_when_ready(tmp_path, rfdetr):
    page = TestClient(api_app.create_app(jobs_dir=tmp_path / "j", api_key=KEY, local_ui=True)).get("/").text
    assert 'name="rfdetr-unavailable" content=' not in page


def test_report_writes_same_trust_summary(tmp_path):
    (tmp_path / config.EXPORT_ANALYTICS_SUMMARY_FILENAME).write_text(
        json.dumps({"fps": 25, "possession": {"total_frames": 100, "controlled_frames": 5}}), encoding="utf-8")
    rows = "".join(f"{f},{f / 25},1,player,Team A,,\n" for f in range(100))
    (tmp_path / config.EXPORT_CSV_FILENAME).write_text(
        "frame_idx,timestamp_sec,track_id,class_name,team,pitch_x,pitch_y\n" + rows, encoding="utf-8")
    html = Path(build_match_report(str(tmp_path))).read_text(encoding="utf-8")
    trust = json.loads((tmp_path / "trust_summary.json").read_text(encoding="utf-8"))
    assert {w["kind"] for w in trust["warnings"]} == {"pitch", "ball"}
    assert all(w["text"] in html for w in trust["warnings"])
    assert api_app._is_allowed_artifact_name("trust_summary.json")
