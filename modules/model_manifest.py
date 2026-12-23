"""
model_manifest.py
-----------------
Her analiz koşusunda kullanılan model ağırlıklarının dosya adını, boyutunu ve
SHA-256 parmak izini `model_manifest.json` olarak kaydeder.

Böylece geçmiş bir koşunun hangi dedektör ve saha modeliyle üretildiği
kesin olarak izlenebilir; eski/farklı ağırlık karışıklığı önlenir.
"""

from datetime import datetime, timezone
import hashlib
import json
import os
from typing import Any, Dict, Optional

from config import config


def compute_file_sha256(file_path: str, chunk_size: int = 1024 * 1024) -> str:
    """Dosyanın SHA-256 özetini bellek dostu parçalı okuma ile hesaplar."""
    h = hashlib.sha256()
    with open(file_path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def inspect_model_file(model_path: Optional[str]) -> Dict[str, Any]:
    """Tek bir model ağırlık dosyasının boyut ve SHA-256 bilgisini döndürür."""
    if not model_path:
        return {"filename": None, "exists": False, "size_bytes": None, "sha256": None}
    norm_path = str(model_path)
    fname = os.path.basename(norm_path)
    if not os.path.isfile(norm_path):
        return {"filename": fname, "exists": False, "size_bytes": None, "sha256": None}
    size_bytes = int(os.path.getsize(norm_path))
    sha256_hex = compute_file_sha256(norm_path)
    return {
        "filename": fname,
        "exists": True,
        "size_bytes": size_bytes,
        "sha256": sha256_hex,
    }


def resolve_pitch_model_path(pitch_keypoint_source: str) -> Optional[str]:
    """Saha anahtar nokta kaynağına göre gerçekte kullanılan model yolunu döndürür."""
    if pitch_keypoint_source == "rfdetr_json":
        return getattr(config, "RFDETR_PITCH_MODEL_PATH", "") or None
    return getattr(config, "PITCH_KEYPOINT_MODEL_PATH", None)


def build_model_manifest(
    detector_path: Optional[str] = None,
    pitch_model_path: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
    pitch_used: bool = True,
) -> Dict[str, Any]:
    """Koşuda kullanılan dedektör ve saha kalibrasyon modellerinin manifest sözlüğünü üretir."""
    det_p = detector_path if detector_path is not None else getattr(config, "YOLO_MODEL_PATH", None)
    pitch_p = (
        pitch_model_path
        if pitch_model_path is not None
        else resolve_pitch_model_path((extra or {}).get("pitch_keypoint_source", "yolo_pose"))
    )
    manifest: Dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "models": {
            "detector": inspect_model_file(det_p),
            "pitch_calibrator": (
                inspect_model_file(pitch_p) if pitch_used else {"used": False}
            ),
        },
    }
    if extra:
        manifest["extra"] = dict(extra)
    return manifest


def write_model_manifest(
    export_dir: str,
    detector_path: Optional[str] = None,
    pitch_model_path: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
    pitch_used: bool = True,
) -> str:
    """`model_manifest.json` dosyasını dışa aktarma klasörüne yazar ve yolunu döndürür."""
    os.makedirs(export_dir, exist_ok=True)
    fname = getattr(config, "EXPORT_MODEL_MANIFEST_FILENAME", "model_manifest.json")
    out_path = os.path.join(export_dir, fname)
    manifest = build_model_manifest(
        detector_path=detector_path,
        pitch_model_path=pitch_model_path,
        extra=extra,
        pitch_used=pitch_used,
    )
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
    return out_path
