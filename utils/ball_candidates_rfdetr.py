"""
utils/ball_candidates_rfdetr.py
-------------------------------
Karolu RF-DETR Small top modeliyle (v4b) videonun her N. karesindeki top adaylarını JSON'a yazar.

RF-DETR'in kurulu olduğu ayrı ortamda çalışır; main.py, `BALL_PATH_RFDETR_ENABLED` açıkken kendisi
çağırır (modules/ball_candidate_runner.py). Kare küçültülmez: 640 px karolar 480 px kaydırılır.
"""

import argparse
import json
from pathlib import Path
import sys
import time

import cv2

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from config import config  # noqa: E402
from utils.pitch_keypoints_rfdetr import _positive_int, resolve_device, validate_rfdetr_weights  # noqa: E402

TILE, TILE_STRIDE = 640, 480


def tile_origins(height, width):
    """Karoların sol üst köşeleri; son karo kare kenarına yaslanır."""
    ys, xs = (
        sorted({*range(0, max(n - TILE, 0) + 1, TILE_STRIDE), max(n - TILE, 0)}) for n in (height, width)
    )
    return [(x, y) for y in ys for x in xs]


def load_ball_model(weights, device):
    from rfdetr import RFDETRSmall

    # Tam duyarlık (fp32): fp16 yaklaşık 2 kat hızlı ama adayların ~%3'ünü değiştiriyor
    return RFDETRSmall(
        pretrain_weights=str(weights), num_classes=1, resolution=TILE, device=device
    ).inference(compile=False)


def predict_frame(model, frame, conf_threshold):
    """Tek karenin tüm karolarından [x1, y1, x2, y2, ham güven] adayları (kare pikseli)."""
    origins = tile_origins(*frame.shape[:2])
    tiles = [cv2.cvtColor(frame[y:y + TILE, x:x + TILE], cv2.COLOR_BGR2RGB) for x, y in origins]
    results = model.predict(tiles, threshold=conf_threshold, include_source_image=False)
    return [
        [round(float(v), 4) for v in (box[0] + x, box[1] + y, box[2] + x, box[3] + y)] + [round(float(conf), 6)]
        for (x, y), res in zip(origins, results)
        for box, conf in zip(res.xyxy, res.confidence)
    ]


def extract(video, output, model, step, conf_threshold, max_frames=None, **meta):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(f"Video açılamadı: {video}")
    frames, idx, sampled, start = {}, 0, 0, time.time()
    while (max_frames is None or idx < max_frames) and cap.grab():
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            sampled += 1
            rows = predict_frame(model, frame, conf_threshold)
            if rows:
                frames[str(idx)] = rows
        idx += 1
    cap.release()
    if not sampled:
        raise OSError(f"Videodan hiç kare okunamadı: {video}")
    payload = {
        "step": step, "total_frames": idx, "sampled_frames": sampled, "detected_frames": len(frames),
        "elapsed_sec": round(time.time() - start, 2), **meta, "frames": frames,
    }
    with open(output, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description="RF-DETR ile videodan top adayı JSON üretici")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--weights", default=config.RFDETR_BALL_MODEL_PATH)
    parser.add_argument("--step", type=_positive_int, default=2, help="Her N karede bir çıkarım")
    parser.add_argument("--max-frames", type=_positive_int, default=None)
    parser.add_argument("--conf", type=float, default=config.BALL_PATH_RFDETR_CONF, help="Ham güven eşiği")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    try:
        # Boş metin: tanımsız özet, saha modelinin özet ayarına düşmesin
        weights, sha256 = validate_rfdetr_weights(args.weights, config.SECURITY_RFDETR_BALL_MODEL_SHA256 or "")
        device = resolve_device(args.device)
        payload = extract(
            args.input, args.output, load_ball_model(weights, device), args.step, args.conf, args.max_frames,
            device=device, model_sha256=sha256,
        )
    except (ValueError, OSError) as exc:
        print(f"[HATA] {exc}", file=sys.stderr)
        return 1
    print(f"[ball_candidates_rfdetr] {payload['sampled_frames']} kare, {payload['elapsed_sec']} sn")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
