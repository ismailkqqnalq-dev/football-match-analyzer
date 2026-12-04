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
