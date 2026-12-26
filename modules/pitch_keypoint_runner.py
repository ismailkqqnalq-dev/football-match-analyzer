"""
pitch_keypoint_runner.py
------------------------
Saha kaynağı `rfdetr` ise (ya da `auto` iken model kuruluysa) RF-DETR saha noktalarını analizden önce
kendiliğinden üretir.

RF-DETR ana ortamda kurulu değildir; `utils/pitch_keypoints_rfdetr.py` kendi ortamının
Python'u ile alt süreç olarak çalıştırılır (`shell=False`). Üretim başarısızsa eski YOLO
saha modeline geçilir ama bu, hem başta hem sonda açıkça bildirilir.
"""

import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, Optional

from config import config
from modules.rfdetr_pitch_calibrator import load_rfdetr_keypoints_json
from modules.rfdetr_subprocess import RfdetrRunError, resolve_runtime, run_rfdetr_script

OUTPUT_FILENAME = "pitch_keypoints_rfdetr.json"
DENSE_FILENAME = "pitch_keypoints_rfdetr_dense.json"   # sabit kamera hesabının sık noktaları
LIVE_FILENAME = "pitch_keypoints_live.json"            # hazır sık JSON'dan canlı akışa verilen alt küme


class PitchModelRun:
    """İstenen RF-DETR saha modelinin sonucu ve koşu sonu özeti."""

    def __init__(self, weights_path: Optional[str] = None, meta: Optional[Dict[str, Any]] = None, error: str = ""):
        self.weights_path = weights_path
        self.meta = meta or {}
        self.error = error

    def summary(self, stats: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
        stats = stats or {}
        # Saha modeli her karede çalışmaz: nokta hiç aranmamış karedeki deneme başarısızlık sayılmaz.
        # Arandığı hâlde nokta bulunamayan kare paydada kalır.
        unsampled = int(stats.get("model_unsampled", 0))
        calls, success = int(stats.get("model_calls", 0)) - unsampled, int(stats.get("model_success", 0))
        return {
            "requested": "rfdetr",
            "used": "yolo_pose" if self.error else "rfdetr",
            "fallback_reason": self.error or None,
            "model_sha256": self.meta.get("model_sha256"),
            "keypoint_frames": self.meta.get("detected_frames"),
            "sampled_frames": self.meta.get("sampled_frames"),
            "calibration_calls": calls,
            "calibration_success": success,
            "calibration_unsampled": unsampled,
            "calibration_success_pct": round(100.0 * success / calls, 1) if calls else None,
        }

    def print_summary(self, stats: Optional[Dict[str, int]] = None) -> None:
        s = self.summary(stats)
        name = "ESKİ YOLO modeli" if self.error else f"RF-DETR ({Path(self.weights_path).stem})" if self.weights_path else "RF-DETR"
        rate = (
            f"%{s['calibration_success_pct']} ({s['calibration_success']}/{s['calibration_calls']})"
            if s["calibration_calls"]
            else "ölçülemedi (hiç kalibrasyon denemesi yok)"
        )
        if s["calibration_unsampled"]:
            rate += f"; saha noktası üretilmeyen {s['calibration_unsampled']} karedeki deneme sayılmadı"
        print(f"[Saha Modeli] Kullanılan: {name} | kalibrasyon başarısı: {rate}")
        if self.error:
            print(f"[Saha Modeli] UYARI: RF-DETR kullanılamadı: {self.error}")


def rfdetr_unavailable_reason() -> Optional[str]:
    """Web arayüzü için: RF-DETR kullanılamıyorsa dosya yolu içermeyen kısa neden, kullanılabiliyorsa None."""
    try:
        resolve_runtime(config.RFDETR_PITCH_LOCAL_MODEL_PATH)
    except RfdetrRunError as exc:
        if "Python'u" in str(exc):
            return "İyi saha modelinin çalışma ortamı bu bilgisayarda kurulu değil."
        return (f"İyi saha modelinin ağırlığı yok: models/{os.path.basename(config.RFDETR_PITCH_LOCAL_MODEL_PATH)} "
                "dosyası gerekiyor.")
    return None


def write_live_subset(dense_path, live_path) -> bool:
    """Sık nokta JSON'undan canlı kalibratörün bugün gördüğü alt kümeyi (`PITCH_RFDETR_STEP`) yazar.

    Dosya okunamıyorsa veya adımı sabit kamera hesabına yetmiyorsa hiçbir şey yazmaz, False döner.
    """
    from modules.ptz_pitch import keypoint_step

    try:
        with open(dense_path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        frames = payload["frames"] if isinstance(payload.get("frames"), dict) else payload
        meta = payload if frames is not payload else {}
        src_step = keypoint_step(meta, frames)
    except (OSError, ValueError, TypeError, AttributeError):
        return False
    if src_step <= 0 or config.PITCH_FIXED_CAMERA_STEP % src_step:
        return False
    step = config.PITCH_RFDETR_STEP
    live = {k: v for k, v in frames.items() if int(k) % step == 0}
    out = {**meta, "step": step, "detected_frames": len(live), "frames": live}
    if meta.get("sampled_frames"):
        out["sampled_frames"] = -(-int(meta["sampled_frames"]) * src_step // step)
    with open(live_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh)
    return True


def generate_pitch_keypoints(video_path: str, export_dir: str, max_frames: Optional[int] = None) -> PitchModelRun:
    """Saha noktalarını alt süreçte üretip doğrular; her türlü başarısızlıkta `RfdetrRunError` verir."""
    output = Path(export_dir).resolve() / OUTPUT_FILENAME
    print("[Saha Modeli] RF-DETR saha noktaları üretiliyor; uzun videoda bu adım dakikalar sürebilir...", flush=True)
    fixed = config.PITCH_FIXED_CAMERA_ENABLED
    raw_output = output.with_name(DENSE_FILENAME) if fixed else output
    if fixed:
        output.unlink(missing_ok=True)
    weights = run_rfdetr_script(
        "pitch_keypoints_rfdetr.py", video_path, raw_output, config.RFDETR_PITCH_LOCAL_MODEL_PATH,
        step=config.PITCH_FIXED_CAMERA_STEP if fixed else config.PITCH_RFDETR_STEP, max_frames=max_frames,
    )
    if fixed and not write_live_subset(raw_output, output):
        raise RfdetrRunError("RF-DETR çıktısı okunamadı")
    try:
        frames, _, meta = load_rfdetr_keypoints_json(output)
    except (OSError, ValueError, TypeError) as exc:
        raise RfdetrRunError(f"RF-DETR çıktısı okunamadı: {exc}") from exc
    if not frames:
        raise RfdetrRunError("RF-DETR hiçbir karede saha noktası üretmedi")
    print(f"[Saha Modeli] RF-DETR hazır: {meta.get('detected_frames')}/{meta.get('sampled_frames')} kare -> {output}")
    return PitchModelRun(weights_path=weights, meta=meta)


def _no_auto_calibration(args: Any) -> bool:
    return bool(
        getattr(args, "no_auto_calibrate", False)
        or not config.AUTO_CALIBRATE_PITCH
        or getattr(config, "SOURCE_CALIBRATION_POINTS", None)
    )


def prepare_pitch_keypoints(args: Any, export_dir: str) -> Optional[PitchModelRun]:
    """
    'rfdetr' kaynağı seçiliyse ('auto': ağırlık ve ortam varsa) noktaları üretir ve `args`'ı buna göre `rfdetr_json` (başarı) veya
    `yolo_pose` (başarısızlık) kaynağına çevirir. Seçili değilse hiçbir şeye dokunmaz, None döndürür.
    """
    source = getattr(args, "pitch_keypoint_source", None)
    json_path = getattr(args, "pitch_keypoints_json", None)
    if source is None and not json_path:
        source = str(config.PITCH_KEYPOINT_SOURCE).strip().lower()
    if source not in ("auto", "rfdetr"):
        if config.PITCH_FIXED_CAMERA_ENABLED and source in (None, "rfdetr_json") and not _no_auto_calibration(args):
            _split_ready_json(args, json_path or config.PITCH_KEYPOINT_JSON_PATH, export_dir)
        return None
    if json_path:
        print(
            "[HATA] 'rfdetr' noktaları kendi üretir; hazır JSON için --pitch-keypoint-source rfdetr_json kullanın.",
            file=sys.stderr,
        )
        sys.exit(1)
    if _no_auto_calibration(args):
        args.pitch_keypoint_source = "yolo_pose"  # otomatik kalibrasyon yapılmayacak, saha modeli hiç çalışmaz
        print("[Saha Modeli] Otomatik kalibrasyon kapalı ya da elle verilmiş; RF-DETR çalıştırılmadı.")
        return None

    if source == "auto" and (reason := rfdetr_unavailable_reason()):
        print(f"[UYARI] {reason} Eski YOLO saha modeli kullanılacak; saha ölçümleri güvenilmez olabilir.", flush=True)
        args.pitch_keypoint_source = "yolo_pose"
        return PitchModelRun(error=reason)

    max_frames = getattr(args, "max_frames", None)
    if max_frames:
        max_frames *= max(1, int(getattr(args, "frame_step", 1)))
    try:
        run = generate_pitch_keypoints(args.input, export_dir, max_frames)
    except RfdetrRunError as exc:
        print(f"\n[UYARI] {exc}\n[UYARI] ESKİ YOLO saha modeline geçiliyor; saha ölçümleri güvenilmez olabilir.\n", flush=True)
        args.pitch_keypoint_source = "yolo_pose"
        return PitchModelRun(error=str(exc))
    args.pitch_keypoint_source = "rfdetr_json"
    args.pitch_keypoints_json = str(Path(export_dir).resolve() / OUTPUT_FILENAME)
    if config.PITCH_FIXED_CAMERA_ENABLED:
        args.ptz_keypoints_json = str(Path(export_dir).resolve() / DENSE_FILENAME)
    return run


def _split_ready_json(args: Any, json_path: str, export_dir: str) -> None:
    """Hazır JSON + sabit kamera: tamamı sonradan hesaba, bugünkü adımlık alt kümesi canlı akışa."""
    live = Path(export_dir).resolve() / LIVE_FILENAME
    if json_path and write_live_subset(json_path, live):
        args.ptz_keypoints_json = json_path
        args.pitch_keypoints_json = str(live)
    else:
        args.ptz_keypoints_json = json_path or None   # seyrek/bozuksa sonradan adım uyarıyla atlanır
