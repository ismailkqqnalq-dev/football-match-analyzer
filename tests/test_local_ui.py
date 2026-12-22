"""Yerel web arayüzü (local_ui) ve varsayılan takipçi testleri."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from api.app import create_app  # noqa: E402
from config import config  # noqa: E402

KEY = "test-anahtar-123"


def _client(tmp_path, local_ui, host="127.0.0.1", **kw):
    app = create_app(jobs_dir=tmp_path / "jobs", api_key=KEY, local_ui=local_ui, **kw)
    return TestClient(app, client=(host, 50000), base_url="http://127.0.0.1:8000")


def test_local_ui_loopback_embeds_key(tmp_path):
    with _client(tmp_path, True) as c:
        r = c.get("/")
        assert r.status_code == 200
        assert f'<meta name="api-key" content="{KEY}">' in r.text
        assert r.headers["cache-control"] == "no-store"
        # Rapor blob olarak açılınca CSP miras kalır; yerel maç videosu oynatılabilmeli
        assert "media-src blob:" in r.headers["content-security-policy"]


def test_local_ui_non_loopback_no_key(tmp_path):
    with _client(tmp_path, True, host="192.168.1.20") as c:
        r = c.get("/")
        assert r.status_code == 200
        assert KEY not in r.text


def test_local_ui_foreign_host_header_no_key(tmp_path):
    with _client(tmp_path, True) as c:
        r = c.get("/", headers={"Host": "evil.example.com"})
        assert KEY not in r.text


def test_local_ui_off_does_not_leak(tmp_path):
    with _client(tmp_path, False) as c:
        r = c.get("/")
        assert r.status_code == 404
        assert KEY not in r.text


def test_default_tracker_from_config(tmp_path, monkeypatch):
    seen = {}

    def fake_exec(input_path, export_dir, tracker, flush_interval, frame_step):
        seen["tracker"] = tracker

    monkeypatch.setattr(config, "TRACKER_TYPE", "bytetrack")
    monkeypatch.setattr("api.app.validate_video_file", lambda *a, **k: {"ok": True})
    with _client(tmp_path, False, job_executor=fake_exec) as c:
        r = c.post(
            "/api/v1/jobs",
            headers={"X-API-Key": KEY},
            files={"file": ("a.mp4", b"x" * 100, "video/mp4")},
        )
        assert r.status_code == 202, r.text
        import time
        for _ in range(50):
            if "tracker" in seen:
                break
            time.sleep(0.1)
    assert seen["tracker"] == "bytetrack"
