"""
utils/pitch_keypoints_rfdetr.py
-------------------------------
RF-DETR Keypoint Preview (19 nokta, yarı saha şablonu) ile bir videodaki
her N karede bir (varsayılan: 5) saha anahtar noktalarını çıkarır ve
kare indeksi anahtarlı JSON dosyasına yazar.

Bu betik RF-DETR'in kurulu olduğu ayrı sanal ortamda (`venv-tv`) çalışır;
ana ortamın (`ultralytics`) bağımlılıklarına dokunmaz.

Örnek kullanım (Windows PowerShell):
    $env:PYTHONUTF8="1"
    $env:PYTHONIOENCODING="utf-8"
    $env:FOOTBALL_RFDETR_PITCH_MODEL_PATH="C:\\football_data\\rfdetr_runs\\pitch_kp_v7\\checkpoint_best_total.pth"
    C:\\football_data\\venvs\\rfdetr\\Scripts\\python.exe utils\\pitch_keypoints_rfdetr.py ^
        --input mac.mp4 --output pitch_kps.json --step 5 --device cuda
"""

import argparse
import hashlib
import hmac
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, Optional, Tuple, Union

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from config import config  # noqa: E402
from utils.rfdetr_video import SampledFrames  # noqa: E402

NUM_KEYPOINTS = 19
NUM_CLASSES = 1
ALLOWED_WEIGHT_EXTENSIONS = {".pth", ".pt"}


def compute_sha256(file_path: Union[str, os.PathLike]) -> str:
    """Dosyanın SHA-256 özetini bellek dostu 64 KiB bloklarla hesaplar."""
    h = hashlib.sha256()
    with open(file_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_rfdetr_weights(
    weights_path: Optional[Union[str, os.PathLike]],
    expected_sha256: Optional[str] = None,
) -> Tuple[Path, str]:
    """
    RF-DETR model ağırlık yolunu ve isteğe bağlı SHA-256 bütünlüğünü doğrular.

    Not: Ağırlık dosyası git reposuna kopyalanmaz; yol CLI argümanı veya
    `FOOTBALL_RFDETR_PITCH_MODEL_PATH` ortam değişkeni üzerinden verilir.
    `expected_sha256` (veya `FOOTBALL_RFDETR_PITCH_MODEL_SHA256`) tanımlıysa
    yükleme öncesinde sabit zamanlı (`hmac.compare_digest`) SHA-256 kontrolü yapılır.
    """
    raw = os.fspath(weights_path) if weights_path is not None else ""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(
            "RF-DETR ağırlık yolu belirtilmedi. `--weights` argümanını veya "
            "`FOOTBALL_RFDETR_PITCH_MODEL_PATH` ortam değişkenini tanımlayın."
        )
    if "\x00" in raw:
        raise ValueError("Model ağırlık yolunda yasaklanmış null karakter tespit edildi.")

    p = Path(raw)
    if ".." in p.parts:
        raise ValueError(f"Model ağırlık yolunda '..' kullanımına izin verilmiyor: {raw}")

    if p.suffix.lower() not in ALLOWED_WEIGHT_EXTENSIONS:
        raise ValueError(
            f"Desteklenmeyen model uzantısı: {p.suffix!r} "
            f"(izin verilenler: {', '.join(sorted(ALLOWED_WEIGHT_EXTENSIONS))})."
        )

    resolved = p.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"RF-DETR model ağırlık dosyası bulunamadı: {resolved}")

    actual_sha = compute_sha256(resolved)
    sha_target = (
        expected_sha256
        if expected_sha256 is not None
        else (
            os.environ.get("FOOTBALL_RFDETR_PITCH_MODEL_SHA256")
            or getattr(config, "SECURITY_RFDETR_PITCH_MODEL_SHA256", None)
        )
    )
    if sha_target is not None and str(sha_target).strip():
        expected_norm = str(sha_target).strip().lower()
        if not hmac.compare_digest(actual_sha.lower(), expected_norm):
            raise ValueError(
                f"RF-DETR model SHA-256 doğrulaması başarısız oldu: {resolved.name} "
                f"(beklenen={expected_norm[:12]}..., ölçülen={actual_sha[:12]}...)"
            )

    return resolved, actual_sha


def resolve_device(requested: Optional[str]) -> str:
    """İstenen cihazı ('auto', 'cuda', 'cuda:0', 'cpu') geçerli PyTorch cihazına çözer."""
    req = (requested or "auto").strip().lower()
    if req == "auto":
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"
    if req.startswith("cuda"):
        try:
            import torch

            if not torch.cuda.is_available():
                print("[pitch_keypoints_rfdetr] UYARI: CUDA kullanılamıyor, CPU'ya düşülüyor.", file=sys.stderr)
                return "cpu"
        except ImportError:
            return "cpu"
    return req


def checkpoint_resolution(weights_path: Union[str, os.PathLike]) -> Optional[int]:
    """Ağırlığın eğitildiği giriş boyutu (v7: 576, v9: 768); dosyada yazmıyorsa None."""
    import torch

    checkpoint = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    model_config = checkpoint.get("model_config") if isinstance(checkpoint, dict) else None
    resolution = model_config.get("resolution") if isinstance(model_config, dict) else None
    return int(resolution) if resolution else None


def load_rfdetr_keypoint_model(
    weights_path: Union[str, os.PathLike],
    device: str = "cpu",
    num_keypoints: int = NUM_KEYPOINTS,
    num_classes: int = NUM_CLASSES,
) -> Any:
    """RF-DETR Keypoint Preview modelini yükler (`venv-tv` / `rfdetr` ortamı)."""
    from rfdetr import RFDETRKeypointPreview

    # Boyut verilmezse kütüphane kendi varsayılanını kullanır; 768'lik ağırlık yanlış boyutta çalışırdı
    resolution = checkpoint_resolution(weights_path)
    size = {"resolution": resolution} if resolution else {}
    return RFDETRKeypointPreview(
        pretrain_weights=str(weights_path),
        num_keypoints_per_class=[int(num_keypoints)],
        num_classes=int(num_classes),
        device=device,
        **size,
    )


def predict_frame_keypoints(
    model: Any,
    bgr_frame: np.ndarray,
    det_threshold: float = 0.0,
) -> Optional[list]:
    """
    Tek bir BGR video karesinden en güvenilir saha tespitinin 19 noktasını
    `[[x, y, conf], ...]` biçiminde döndürür. Tespit yoksa `None`.
    """
    import cv2
    from PIL import Image

    rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    kp = model.predict(Image.fromarray(rgb), threshold=float(det_threshold))
    if kp is None or not hasattr(kp, "xy") or len(kp.xy) == 0:
        return None

    det_conf = np.asarray(kp.detection_confidence, dtype=np.float64)
    best_idx = int(np.argmax(det_conf))
    xy = np.asarray(kp.xy[best_idx], dtype=np.float64)
    kconf = np.asarray(kp.keypoint_confidence[best_idx], dtype=np.float64)
    return [
        [round(float(x), 2), round(float(y), 2), round(float(c), 4)]
        for (x, y), c in zip(xy, kconf)
    ]


def extract_video_keypoints(
    video_path: Union[str, os.PathLike],
    output_path: Union[str, os.PathLike],
    weights_path: Optional[Union[str, os.PathLike]] = None,
    expected_sha256: Optional[str] = None,
    step: int = 5,
    device: str = "auto",
    det_threshold: float = 0.0,
    max_frames: Optional[int] = None,
    model: Optional[Any] = None,
    predictor_fn: Optional[Callable[[Any, np.ndarray, float], Optional[list]]] = None,
) -> Dict[str, Any]:
    """
    Videoyu okur, her `step` karede bir RF-DETR 19-nokta çıkarımı yapar ve
    sonuçları `output_path` JSON dosyasına yazar.
    """
    step = max(1, int(step))
    video_str = os.fspath(video_path)
    if not video_str or not os.path.isfile(video_str):
        raise FileNotFoundError(f"Giriş video dosyası bulunamadı: {video_str}")

    model_sha256: Optional[str] = None
    model_filename: Optional[str] = None
    resolved_device = resolve_device(device)

    if model is None:
        resolved_weights, model_sha256 = validate_rfdetr_weights(
            weights_path, expected_sha256=expected_sha256
        )
        model_filename = resolved_weights.name
        model = load_rfdetr_keypoint_model(resolved_weights, device=resolved_device)
    elif weights_path:
        resolved_weights, model_sha256 = validate_rfdetr_weights(
            weights_path, expected_sha256=expected_sha256
        )
        model_filename = resolved_weights.name

    predict_fn = predictor_fn or predict_frame_keypoints

    reader = SampledFrames(video_str, step, max_frames, "Saha Modeli")
    frames_out: Dict[str, list] = {}
    t0 = time.time()
    width, height = reader.width, reader.height
    for frame_idx, frame in reader:
        if width <= 0 or height <= 0:
            height, width = int(frame.shape[0]), int(frame.shape[1])
        kps = predict_fn(model, frame, det_threshold)
        if kps is not None:
            frames_out[str(frame_idx)] = kps

    elapsed_sec = round(time.time() - t0, 2)
    payload: Dict[str, Any] = {
        "format": "rfdetr_pitch_keypoints_v1",
        "num_keypoints": NUM_KEYPOINTS,
        "video": os.path.basename(video_str),
        "frame_width": width,
        "frame_height": height,
        "fps": round(reader.fps, 3),
        "step": step,
        "total_frames": reader.total_frames,
        "sampled_frames": reader.sampled,
        "detected_frames": len(frames_out),
        "device": resolved_device,
        "model_filename": model_filename,
        "model_sha256": model_sha256,
        "elapsed_sec": elapsed_sec,
        "frames": frames_out,
    }

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)

    return payload


def _positive_int(value: str) -> int:
    try:
        ival = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Geçerli bir tam sayı bekleniyor: {value!r}") from exc
    if ival < 1:
        raise argparse.ArgumentTypeError(f"Değer en az 1 olmalıdır (verilen: {ival}).")
    return ival


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="RF-DETR (19 nokta) ile videodan saha anahtar noktaları JSON üretici"
    )
    parser.add_argument(
        "--input", required=True,
        help="Giriş video dosyası yolu (.mp4, .mkv vb.)",
    )
    parser.add_argument(
        "--output", required=True,
        help="Üretilecek kare indeksli anahtar nokta JSON dosya yolu",
    )
    parser.add_argument(
        "--weights",
        default=os.environ.get("FOOTBALL_RFDETR_PITCH_MODEL_PATH") or getattr(config, "RFDETR_PITCH_MODEL_PATH", ""),
        help="RF-DETR saha anahtar nokta ağırlık dosyası (.pth); boşsa FOOTBALL_RFDETR_PITCH_MODEL_PATH ortam değişkeni okunur",
    )
    parser.add_argument(
        "--sha256", default=None,
        help="İsteğe bağlı beklenen SHA-256 özeti (boşsa FOOTBALL_RFDETR_PITCH_MODEL_SHA256 kullanılır)",
    )
    parser.add_argument(
        "--step", type=_positive_int, default=5,
        help="Her N karede bir çıkarım yap (varsayılan: 5)",
    )
    parser.add_argument(
        "--device", type=str, default="auto",
        help="Çıkarım cihazı: 'auto' (varsayılan), 'cuda', 'cuda:0' veya 'cpu'",
    )
    parser.add_argument(
        "--det-threshold", type=float, default=0.0,
        help="RF-DETR tespit güven eşiği (varsayılan: 0.0; nokta eşiği kalibratörde uygulanır)",
    )
    parser.add_argument(
        "--max-frames", type=_positive_int, default=None,
        help="Yalnızca ilk N kareyi işle (hızlı test için)",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        payload = extract_video_keypoints(
            video_path=args.input,
            output_path=args.output,
            weights_path=args.weights,
            expected_sha256=args.sha256,
            step=args.step,
            device=args.device,
            det_threshold=args.det_threshold,
            max_frames=args.max_frames,
        )
    except (ValueError, FileNotFoundError, IOError) as exc:
        print(f"[HATA] {exc}", file=sys.stderr)
        return 1

    print(
        f"[pitch_keypoints_rfdetr] Tamamlandı: {args.output} | "
        f"kare: {payload['detected_frames']}/{payload['sampled_frames']} (adım={payload['step']}, "
        f"cihaz={payload['device']}, süre={payload['elapsed_sec']} sn)"
    )
    if payload.get("model_sha256"):
        print(f"[pitch_keypoints_rfdetr] Model SHA-256: {payload['model_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
