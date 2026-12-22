"""Denetim artıkları: manifest saha modeli seçimi, PPDA çubuk yönü, tekrar oynat klip süresi."""

import os

from config import config
from modules.model_manifest import build_model_manifest, resolve_pitch_model_path

TEMPLATE = os.path.join(os.path.dirname(__file__), "..", "modules", "report", "template.html")


def _template_text():
    with open(TEMPLATE, encoding="utf-8") as fh:
        return fh.read()


def test_manifest_rfdetr_json_rfdetr_model_yolunu_hashler(tmp_path, monkeypatch):
    rf = tmp_path / "rfdetr.pth"
    rf.write_bytes(b"rfdetr-agirlik")
    monkeypatch.setattr(config, "RFDETR_PITCH_MODEL_PATH", str(rf))
    path = resolve_pitch_model_path("rfdetr_json")
    assert path == str(rf)
    m = build_model_manifest(detector_path=None, pitch_model_path=path)
    assert m["models"]["pitch_calibrator"]["filename"] == "rfdetr.pth"
    assert m["models"]["pitch_calibrator"]["exists"] is True


def test_manifest_rfdetr_yolu_bos_ise_config_yolo_modeline_dusmez(monkeypatch):
    monkeypatch.setattr(config, "RFDETR_PITCH_MODEL_PATH", "")
    assert resolve_pitch_model_path("rfdetr_json") is None


def test_manifest_yolo_pose_mevcut_davranisi_korur(monkeypatch):
    assert resolve_pitch_model_path("yolo_pose") == config.PITCH_KEYPOINT_MODEL_PATH


def test_manifest_kalibrasyon_kullanilmadiysa_hash_hesaplanmaz(tmp_path):
    pitch = tmp_path / "pitch.pt"
    pitch.write_bytes(b"x")
    m = build_model_manifest(
        detector_path=str(pitch), pitch_model_path=str(pitch), pitch_used=False
    )
    assert m["models"]["pitch_calibrator"] == {"used": False}


def test_template_ppda_cubugu_ters_orantili():
    t = _template_text()
    assert "lowerBetter: true" in t
    assert "m.lowerBetter && va > 0 && vb > 0" in t
    assert "düşük = yoğun pres" in t


def test_template_tekrar_oynat_klip_sonunu_korur():
    t = _template_text()
    assert "activeClipStop = activeClipEnd;" in t
    assert "activeClipEnd = activeClipStop;" in t
    assert "activeClipStart + 10.0" not in t
    assert "activeClipStop === null" in t
