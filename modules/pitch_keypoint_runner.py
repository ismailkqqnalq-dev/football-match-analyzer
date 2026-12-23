"""
pitch_keypoint_runner.py
------------------------
`--pitch-keypoint-source rfdetr` seçilince RF-DETR (v7) saha noktalarını analizden önce
kendiliğinden üretir.

RF-DETR ana ortamda kurulu değildir; `utils/pitch_keypoints_rfdetr.py` kendi ortamının
Python'u ile alt süreç olarak çalıştırılır (`shell=False`). Üretim başarısızsa eski YOLO
saha modeline geçilir ama bu, hem başta hem sonda açıkça bildirilir.
"""

import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, Optional

from config import config
from modules.rfdetr_pitch_calibrator import load_rfdetr_keypoints_json
from modules.security import SecurityViolationError, resolve_safe_path

_EXTRACTOR = Path(__file__).resolve().parents[1] / "utils" / "pitch_keypoints_rfdetr.py"
OUTPUT_FILENAME = "pitch_keypoints_rfdetr.json"


class PitchKeypointError(RuntimeError):
    """RF-DETR saha noktaları üretilemedi."""


class PitchModelRun:
    """İstenen RF-DETR saha modelinin sonucu ve koşu sonu özeti."""

    def __init__(self, weights_path: Optional[str] = None, meta: Optional[Dict[str, Any]] = None, error: str = ""):
        self.weights_path = weights_path
        self.meta = meta or {}
        self.error = error

    def summary(self, stats: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
        stats = stats or {}
        calls, success = int(stats.get("model_calls", 0)), int(stats.get("model_success", 0))
        return {
            "requested": "rfdetr",
            "used": "yolo_pose" if self.error else "rfdetr",
            "fallback_reason": self.error or None,
            "model_sha256": self.meta.get("model_sha256"),
            "keypoint_frames": self.meta.get("detected_frames"),
            "sampled_frames": self.meta.get("sampled_frames"),
            "calibration_calls": calls,
            "calibration_success": success,
            "calibration_success_pct": round(100.0 * success / calls, 1) if calls else None,
        }

    def print_summary(self, stats: Optional[Dict[str, int]] = None) -> None:
        s = self.summary(stats)
        name = "ESKİ YOLO modeli" if self.error else "RF-DETR (v7)"
        rate = (
            f"%{s['calibration_success_pct']} ({s['calibration_success']}/{s['calibration_calls']})"
            if s["calibration_calls"]
            else "ölçülemedi (hiç kalibrasyon denemesi yok)"
        )
        print(f"[Saha Modeli] Kullanılan: {name} | kalibrasyon başarısı: {rate}")
        if self.error:
            print(f"[Saha Modeli] UYARI: RF-DETR istendi ama kullanılamadı: {self.error}")


def _resolve_runtime():
    """(python_exe, ağırlık) döndürür; biri yoksa `PitchKeypointError` verir."""
    python_exe = config.RFDETR_PYTHON_PATH
    if not os.path.isabs(python_exe) or not os.path.isfile(python_exe):
        raise PitchKeypointError(f"RF-DETR ortamının Python'u bulunamadı: {python_exe!r} (FOOTBALL_RFDETR_PYTHON)")
    try:
        weights = resolve_safe_path(
            config.RFDETR_PITCH_LOCAL_MODEL_PATH, config.MODELS_DIR, must_exist=True
        )
    except (SecurityViolationError, FileNotFoundError) as exc:
        raise PitchKeypointError(f"RF-DETR saha ağırlığı kullanılamıyor (models/ içinde olmalı): {exc}") from exc
    return python_exe, weights


def rfdetr_unavailable_reason() -> Optional[str]:
    """Web arayüzü için: RF-DETR kullanılamıyorsa dosya yolu içermeyen kısa neden, kullanılabiliyorsa None."""
    try:
        _resolve_runtime()
    except PitchKeypointError as exc:
        if "Python'u" in str(exc):
            return "İyi saha modelinin çalışma ortamı bu bilgisayarda kurulu değil."
        return (f"İyi saha modelinin ağırlığı yok: models/{os.path.basename(config.RFDETR_PITCH_LOCAL_MODEL_PATH)} "
                "dosyası gerekiyor.")
    return None


def generate_pitch_keypoints(video_path: str, export_dir: str, max_frames: Optional[int] = None) -> PitchModelRun:
    """Saha noktalarını alt süreçte üretip doğrular; her türlü başarısızlıkta `PitchKeypointError` verir."""
    python_exe, weights = _resolve_runtime()
    output = Path(export_dir).resolve() / OUTPUT_FILENAME
    output.unlink(missing_ok=True)  # önceki koşunun noktaları yanlışlıkla kullanılmasın
    cmd = [
        python_exe, str(_EXTRACTOR),
        "--input", os.path.abspath(video_path),
        "--output", str(output),
        "--weights", str(weights),
        "--step", str(config.PITCH_RFDETR_STEP),
    ]
    if max_frames:
        cmd += ["--max-frames", str(max_frames)]
    print("[Saha Modeli] RF-DETR (v7) saha noktaları üretiliyor; uzun videoda bu adım dakikalar sürebilir...", flush=True)
    try:
        res = subprocess.run(
            cmd, env={**os.environ, "PYTHONUTF8": "1"}, shell=False, check=False,
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
    except OSError as exc:
        raise PitchKeypointError(f"RF-DETR süreci başlatılamadı: {exc}") from exc
    if res.returncode != 0:
        lines = (res.stderr or res.stdout or "").strip().splitlines()
        raise PitchKeypointError(f"RF-DETR süreci çöktü (kod {res.returncode}): {lines[-1] if lines else 'çıktı yok'}")
    try:
        frames, _, meta = load_rfdetr_keypoints_json(output)
    except (OSError, ValueError, TypeError) as exc:
        raise PitchKeypointError(f"RF-DETR çıktısı okunamadı: {exc}") from exc
    if not frames:
        raise PitchKeypointError("RF-DETR hiçbir karede saha noktası üretmedi")
    print(f"[Saha Modeli] RF-DETR hazır: {meta.get('detected_frames')}/{meta.get('sampled_frames')} kare -> {output}")
    return PitchModelRun(weights_path=str(weights), meta=meta)


def prepare_pitch_keypoints(args: Any, export_dir: str) -> Optional[PitchModelRun]:
    """
    'rfdetr' kaynağı seçiliyse noktaları üretir ve `args`'ı buna göre `rfdetr_json` (başarı) veya
    `yolo_pose` (başarısızlık) kaynağına çevirir. Seçili değilse hiçbir şeye dokunmaz, None döndürür.
    """
    source = getattr(args, "pitch_keypoint_source", None)
    json_path = getattr(args, "pitch_keypoints_json", None)
    if source is None and not json_path:
        source = str(config.PITCH_KEYPOINT_SOURCE).strip().lower()
    if source != "rfdetr":
        return None
    if json_path:
        print(
            "[HATA] 'rfdetr' noktaları kendi üretir; hazır JSON için --pitch-keypoint-source rfdetr_json kullanın.",
            file=sys.stderr,
        )
        sys.exit(1)
    if (
        getattr(args, "no_auto_calibrate", False)
        or not config.AUTO_CALIBRATE_PITCH
        or getattr(config, "SOURCE_CALIBRATION_POINTS", None)
    ):
        args.pitch_keypoint_source = "yolo_pose"  # otomatik kalibrasyon yapılmayacak, saha modeli hiç çalışmaz
        print("[Saha Modeli] Otomatik kalibrasyon kapalı ya da elle verilmiş; RF-DETR çalıştırılmadı.")
        return None

    max_frames = getattr(args, "max_frames", None)
    if max_frames:
        max_frames *= max(1, int(getattr(args, "frame_step", 1)))
    try:
        run = generate_pitch_keypoints(args.input, export_dir, max_frames)
    except PitchKeypointError as exc:
        print(f"\n[UYARI] {exc}\n[UYARI] ESKİ YOLO saha modeline geçiliyor; saha ölçümleri güvenilmez olabilir.\n", flush=True)
        args.pitch_keypoint_source = "yolo_pose"
        return PitchModelRun(error=str(exc))
    args.pitch_keypoint_source = "rfdetr_json"
    args.pitch_keypoints_json = str(Path(export_dir).resolve() / OUTPUT_FILENAME)
    return run
