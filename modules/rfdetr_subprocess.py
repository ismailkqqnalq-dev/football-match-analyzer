"""
rfdetr_subprocess.py
--------------------
RF-DETR ana ortamda kurulu olmadığı için `utils/` altındaki RF-DETR betiklerini kendi ortamının
Python'u ile çalıştırır (`shell=False`). Saha noktası ve top adayı üreticilerinin ortak parçası.
"""

import os
from pathlib import Path
import subprocess
from typing import Optional, Sequence

import cv2

from config import config
from modules.security import SecurityViolationError, resolve_safe_path

_UTILS_DIR = Path(__file__).resolve().parents[1] / "utils"


class RfdetrRunError(RuntimeError):
    """RF-DETR alt süreci kullanılabilir bir çıktı üretemedi."""


def _timeout_sec(video_path: str, max_frames: Optional[int]) -> Optional[float]:
    """Video süresiyle orantılı zaman sınırı (sn); süre okunamıyorsa sınır yok."""
    cap = cv2.VideoCapture(video_path)
    fps, frames = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    if fps <= 0 or frames <= 0:
        return None
    if max_frames:
        frames = min(frames, max_frames)
    return config.RFDETR_TIMEOUT_BASE_SEC + config.RFDETR_TIMEOUT_VIDEO_FACTOR * frames / fps


def resolve_runtime(weights_path: str) -> tuple:
    """(python_exe, ağırlık) döndürür; biri yoksa `RfdetrRunError` verir."""
    python_exe = config.RFDETR_PYTHON_PATH
    if not os.path.isabs(python_exe) or not os.path.isfile(python_exe):
        raise RfdetrRunError(f"RF-DETR ortamının Python'u bulunamadı: {python_exe!r} (FOOTBALL_RFDETR_PYTHON)")
    try:
        weights = resolve_safe_path(weights_path, config.MODELS_DIR, must_exist=True)
    except (SecurityViolationError, FileNotFoundError) as exc:
        raise RfdetrRunError(f"RF-DETR ağırlığı kullanılamıyor (models/ içinde olmalı): {exc}") from exc
    return python_exe, weights


def run_rfdetr_script(
    script: str, video_path: str, output: Path, weights_path: str, step: int,
    max_frames: Optional[int] = None, extra_args: Sequence[str] = (),
) -> str:
    """`utils/<script>`'i çalıştırıp `output`'u yazdırır, kullanılan ağırlık yolunu döndürür."""
    python_exe, weights = resolve_runtime(weights_path)
    output.unlink(missing_ok=True)  # önceki koşunun çıktısı yanlışlıkla kullanılmasın
    cmd = [
        python_exe, str(_UTILS_DIR / script),
        "--input", os.path.abspath(video_path),
        "--output", str(output),
        "--weights", str(weights),
        "--step", str(step),
        *extra_args,
    ]
    if max_frames:
        cmd += ["--max-frames", str(max_frames)]
    timeout = _timeout_sec(os.path.abspath(video_path), max_frames)
    try:
        # stdout bağlanmaz: betiğin ilerleme satırları doğrudan ekrana düşer
        res = subprocess.run(
            cmd, env={**os.environ, "PYTHONUTF8": "1"}, shell=False, check=False, timeout=timeout,
            stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
        )
    except subprocess.TimeoutExpired as exc:
        raise RfdetrRunError(f"RF-DETR süreci {timeout / 60:.0f} dakikalık sınırı aştı, durduruldu") from exc
    except OSError as exc:
        raise RfdetrRunError(f"RF-DETR süreci başlatılamadı: {exc}") from exc
    if res.returncode != 0:
        lines = (res.stderr or "").strip().splitlines()
        raise RfdetrRunError(f"RF-DETR süreci çöktü (kod {res.returncode}): {lines[-1] if lines else 'çıktı yok'}")
    return str(weights)
