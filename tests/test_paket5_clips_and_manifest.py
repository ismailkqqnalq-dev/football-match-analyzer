"""
Paket 5 birim testleri:
- P5-1: Model SHA-256 parmak izi manifesti (model_manifest.json), API beyaz listesi ve rapora gomme
- P5-2: Video klip kesici, toplanti klibi (MP4 playlist) ve CLI
- P5-3: Haritadan klip oynatma / toplanti listesi / tek sayfa yazdirilabilir PDF ozeti
"""

import hashlib
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.app import _is_allowed_artifact_name
from modules.match_analytics import MatchAnalyzer
from modules.model_manifest import build_model_manifest, compute_file_sha256, write_model_manifest
from modules.report.builder import build_match_report


def _extract_embedded_json(html_text: str) -> dict:
    m = re.search(
        r'<script\s+id="match-report-data"\s+type="application/json">(.*?)</script>',
        html_text,
        re.DOTALL,
    )
    assert m is not None
    return json.loads(m.group(1).replace("<\\/", "</"))


def test_p5_1_model_manifest_sha256_and_report_embedding(tmp_path):
    det_file = tmp_path / "det.pt"
    det_bytes = b"fake-yolo-weights-v1" * 100
    det_file.write_bytes(det_bytes)
    expected_sha = hashlib.sha256(det_bytes).hexdigest()

    missing_pitch = tmp_path / "missing_pitch.pt"
    assert compute_file_sha256(str(det_file)) == expected_sha

    manifest = build_model_manifest(str(det_file), str(missing_pitch), extra={"tracker": "deepsort"})
    assert manifest["models"]["detector"]["exists"] is True
    assert manifest["models"]["detector"]["size_bytes"] == len(det_bytes)
    assert manifest["models"]["detector"]["sha256"] == expected_sha
    assert manifest["models"]["pitch_calibrator"]["exists"] is False
    assert manifest["models"]["pitch_calibrator"]["sha256"] is None

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    m_path = write_model_manifest(str(run_dir), str(det_file), str(missing_pitch))
    assert os.path.isfile(m_path)
    assert _is_allowed_artifact_name("model_manifest.json") is True

    MatchAnalyzer(None, fps=25.0).export_all(output_dir=str(run_dir), generate_heatmaps=False)
    out_html = build_match_report(str(run_dir))
    html = open(out_html, "r", encoding="utf-8").read()
    assert "http://" not in html.lower()
    assert "https://" not in html.lower()
    data = _extract_embedded_json(html)
    assert data["meta"]["models"]["detector"]["filename"] == "det.pt"
    assert data["meta"]["models"]["detector"]["sha256_short"] == expected_sha[:12]
    assert data["meta"]["models"]["pitch_calibrator"]["exists"] is False


def _make_dummy_video(path: str, fps: float = 25.0, n_frames: int = 125) -> None:
    import cv2
    import numpy as np

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (320, 240))
    assert writer.isOpened()
    for i in range(n_frames):
        frame = np.full((240, 320, 3), (30, 90, 30), dtype=np.uint8)
        cv2.putText(frame, f"F={i}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()


def test_p5_2_clip_extraction_playlist_cli_and_api_whitelist(tmp_path):
    import cv2
    from modules.report.clip_exporter import export_playlist_video, extract_event_clip
    from utils import export_clips

    vid = str(tmp_path / "match.mp4")
    _make_dummy_video(vid, fps=25.0, n_frames=125)  # 5.0 sn

    ev1 = {"event_type": "completed_pass", "from_team": "Team A", "start_time_sec": 1.0, "end_time_sec": 1.5, "distance": 14.2}
    ev2 = {"event_type": "turnover", "from_team": "Team B", "start_time_sec": 3.5, "end_time_sec": 4.0, "distance": 11.0}

    # Tek klip kesimi (0.5 sn once/sonra -> ~1.5 sn = ~38 kare)
    single_mp4 = str(tmp_path / "single.mp4")
    info = extract_event_clip(vid, ev1, single_mp4, pre_sec=0.5, post_sec=0.5, draw_banner=True)
    assert os.path.isfile(single_mp4)
    assert info["frames_written"] >= 30
    cap = cv2.VideoCapture(single_mp4)
    assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == info["frames_written"]
    cap.release()

    # Toplanti klibi (playlist birlestirme)
    pl_mp4 = str(tmp_path / "meeting.mp4")
    pl_info = export_playlist_video(vid, [ev1, ev2], pl_mp4, pre_sec=0.5, post_sec=0.5)
    assert os.path.isfile(pl_mp4)
    assert pl_info["clip_count"] == 2
    assert pl_info["total_frames"] >= 60

    # CLI: playlist JSON + split-dir
    pl_json = tmp_path / "meeting_playlist.json"
    pl_json.write_text(json.dumps({"events": [ev1, ev2]}), encoding="utf-8")
    cli_mp4 = str(tmp_path / "cli_out.mp4")
    split_dir = str(tmp_path / "split_clips")
    res = export_clips.main([
        "--video", vid,
        "--playlist", str(pl_json),
        "--pre-sec", "0.4",
        "--post-sec", "0.4",
        "--output", cli_mp4,
        "--split-dir", split_dir,
    ])
    assert os.path.isfile(cli_mp4)
    assert res["playlist"]["clip_count"] == 2
    assert len(res["split_clips"]) == 2

    # API clips/*.mp4 beyaz listesi ve guvenlik kontrolleri
    assert _is_allowed_artifact_name("clips/toplanti_01.mp4") is True
    assert _is_allowed_artifact_name("clips/../secret.mp4") is False
    assert _is_allowed_artifact_name("clips/evil.py") is False


def test_p5_3_report_contains_clip_player_playlist_and_print_pdf(tmp_path):
    run_dir = tmp_path / "p5_report"
    run_dir.mkdir()
    MatchAnalyzer(None, fps=25.0).export_all(output_dir=str(run_dir), generate_heatmaps=False)
    out_html = build_match_report(str(run_dir))
    html = open(out_html, "r", encoding="utf-8").read()

    assert "http://" not in html.lower()
    assert "https://" not in html.lower()
    assert len(html.encode("utf-8")) < 2 * 1024 * 1024
    for marker in (
        'id="video-file-input"',
        'id="clip-video"',
        'id="btn-print-pdf"',
        "@media print",
        'id="tab-clips"',
        'id="btn-download-playlist"',
    ):
        assert marker in html
