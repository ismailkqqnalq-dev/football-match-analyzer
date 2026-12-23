"""
ball_candidate_runner.py
------------------------
`config.BALL_PATH_RFDETR_ENABLED` açıkken RF-DETR (v4b) top adaylarını analizden önce ayrı ortamda
üretir. Başarısızlıkta yalnız YOLO adaylarıyla (eski top yolu) devam edilir ve bu özete yazılır.
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from config import config
from modules.ball_path import SUMMARY_FILENAME
from modules.rfdetr_subprocess import RfdetrRunError, run_rfdetr_script

OUTPUT_FILENAME = "ball_candidates_rfdetr.json"


class BallModelRun:
    """RF-DETR top modelinin sonucu: kare başına adaylar ya da başarısızlık nedeni."""

    def __init__(
        self, boxes: Optional[Dict[int, np.ndarray]] = None, weights_path: Optional[str] = None,
        meta: Optional[Dict[str, Any]] = None, error: str = "",
    ):
        self.boxes = boxes or {}  # işlenen kare no -> (n, 5) [x1, y1, x2, y2, ham güven]
        self.weights_path = weights_path
        self.meta = meta or {}
        self.error = error

    def write_summary(self, export_dir: str) -> None:
        """Hangi top modelinin kullanıldığını ball_path_summary.json'a ekler ve ekrana yazar."""
        path = os.path.join(export_dir, SUMMARY_FILENAME)
        summary: Dict[str, Any] = {}
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as fh:
                summary = json.load(fh)
        summary["ball_model"] = {
            "requested": "rfdetr",
            "used": "yolo" if self.error else "yolo+rfdetr",
            "fallback_reason": self.error or None,
            **{k: self.meta.get(k) for k in ("model_sha256", "sampled_frames", "detected_frames", "tiles_per_sample", "elapsed_sec")},
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)
        if self.error:
            print(f"[Top Modeli] UYARI: RF-DETR istendi ama kullanılamadı, ESKİ top yolu kullanıldı: {self.error}")
        else:
            print(
                f"[Top Modeli] Kullanılan: YOLO + RF-DETR (v4b) | aday bulunan kare: "
                f"{self.meta.get('detected_frames')}/{self.meta.get('sampled_frames')}"
            )


def _load_candidates(path: Path, frame_step: int) -> tuple:
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    if not isinstance(payload, dict) or not isinstance(payload.get("frames"), dict):
        raise ValueError("beklenen 'frames' alanı yok")
    boxes = {}
    for key, rows in payload.pop("frames").items():
        arr = np.asarray(rows, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 5 or not np.isfinite(arr).all():
            raise ValueError(f"{key}. karenin adayları bozuk")
        boxes[int(key) // frame_step] = arr
    return boxes, payload


def prepare_ball_candidates(args: Any, export_dir: str) -> Optional[BallModelRun]:
    """Ayar kapalıysa ya da top yolu çalışmayacaksa None; değilse adaylar veya hata nedeni."""
    ball_path_on = config.BALL_PATH_ENABLED if args.ball_path is None else args.ball_path
    if not (config.BALL_PATH_RFDETR_ENABLED and ball_path_on) or (args.no_csv and args.no_sql):
        return None
    frame_step = max(1, int(args.frame_step))
    output = Path(export_dir).resolve() / OUTPUT_FILENAME
    print("[Top Modeli] RF-DETR (v4b) top adayları üretiliyor; 90 dakikalık maçta yaklaşık 1,5 saat sürer...", flush=True)
    try:
        weights = run_rfdetr_script(
            "ball_candidates_rfdetr.py", args.input, output, config.RFDETR_BALL_MODEL_PATH,
            step=max(1, int(config.BALL_PATH_HI_STRIDE)) * frame_step,
            max_frames=args.max_frames * frame_step if args.max_frames else None,
            extra_args=("--conf", str(config.BALL_PATH_RFDETR_CONF)),
        )
        try:
            boxes, meta = _load_candidates(output, frame_step)
        except (OSError, ValueError, TypeError) as exc:
            raise RfdetrRunError(f"RF-DETR çıktısı okunamadı: {exc}") from exc
    except RfdetrRunError as exc:
        print(f"\n[UYARI] {exc}\n[UYARI] ESKİ top yoluna (yalnız YOLO adayları) geçiliyor.\n", flush=True)
        return BallModelRun(error=str(exc))
    print(f"[Top Modeli] RF-DETR hazır: {meta.get('sampled_frames')} kare, {meta.get('elapsed_sec')} sn -> {output}")
    return BallModelRun(boxes, weights, meta)
