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

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from config import config  # noqa: E402
from utils.pitch_keypoints_rfdetr import _positive_int, resolve_device, validate_rfdetr_weights  # noqa: E402
from utils.rfdetr_video import SampledFrames  # noqa: E402

TILE, TILE_STRIDE = 640, 480
TRACK_CANDS = 5  # ara örnekte, komşu tam örnek başına karosu yeniden taranan en güvenli aday sayısı


def tile_origins(height, width):
    """Karoların sol üst köşeleri; son karo kare kenarına yaslanır."""
    ys, xs = (
        sorted({*range(0, max(n - TILE, 0) + 1, TILE_STRIDE), max(n - TILE, 0)}) for n in (height, width)
    )
    return [(x, y) for y in ys for x in xs]


def load_ball_model(weights, device):
    import torch
    from rfdetr import RFDETRSmall

    # fp16: mac3'te seçilen top yolu ve etiket puanı fp32 ile aynı, süre ~2,3 kat kısa
    return RFDETRSmall(
        pretrain_weights=str(weights), num_classes=1, resolution=TILE, device=device
    ).inference(compile=False, dtype=torch.float16 if device.startswith("cuda") else torch.float32)


def predict_tiles(model, jobs, conf_threshold, device="cpu"):
    """jobs: [(kare, karolar)] -> iş başına [x1, y1, x2, y2, ham güven, karo] satırları (kare pikseli)."""
    import torch

    rows, crops, owners = [[] for _ in jobs], [], []
    for n, (frame, origins) in enumerate(jobs):
        image = torch.from_numpy(frame).to(device)
        crops += [image[y:y + TILE, x:x + TILE] for x, y in origins]
        owners += [(n, origin) for origin in origins]
    if not crops:
        return rows
    batch = torch.stack(crops).flip(-1).permute(0, 3, 1, 2).float().div(255)  # BGR -> RGB, 0-1
    results = model.predict(batch, threshold=conf_threshold, include_source_image=False)
    for (n, (x, y)), res in zip(owners, results):
        for box, conf in zip(res.xyxy, res.confidence):
            corners = (box[0] + x, box[1] + y, box[2] + x, box[3] + y)
            rows[n].append([*(round(float(v), 4) for v in corners), round(float(conf), 6), (x, y)])
    return rows


def tiles_to_rescan(*neighbours):
    """Komşu örneklerin en güvenli TRACK_CANDS farklı adayının bulunduğu karolar."""
    chosen = set()
    for rows in neighbours:
        kept = []
        for r in sorted(rows, key=lambda r: -r[4]):
            if len(kept) == TRACK_CANDS:
                break
            if all(abs(r[0] - k[0]) + abs(r[1] - k[1]) > 8 for k in kept):  # örtüşen karolarda aynı top
                kept.append(r)
                chosen.add(r[5])
    return sorted(chosen)


def extract(video, output, model, step, conf_threshold, max_frames=None, device="cpu", **meta):
    """Örneklerin biri tüm karolarda, sonraki yalnız iki yanındaki örneklerde aday bulunan karolarda taranır.

    Ara örnek, iki komşusu bilinince, bir sonraki tam örnekle aynı partide işlenir.
    """
    start = time.time()
    reader = SampledFrames(video, step, max_frames, "Top Modeli")
    origins = tile_origins(reader.height, reader.width)
    found, n_tiles = {}, 0
    ready, waiting, previous = None, None, []

    def run(jobs):
        nonlocal n_tiles
        jobs = [job for job in jobs if job]
        n_tiles += sum(len(tiles) for _, _, tiles in jobs)
        rows = predict_tiles(model, [(frame, tiles) for _, frame, tiles in jobs], conf_threshold, device)
        found.update(zip((idx for idx, _, _ in jobs), rows))

    for n, (idx, frame) in enumerate(reader):
        if n % 2:
            waiting = (idx, frame)
            continue
        run([(idx, frame, origins), ready])
        ready = None
        if waiting:
            ready = (*waiting, tiles_to_rescan(previous, found[idx]))
            waiting = None
        previous = found[idx]
    run([ready, (*waiting, origins) if waiting else None])  # son örneğin sağında komşu yoksa tam tara
    if not reader.sampled:
        raise OSError(f"Videodan hiç kare okunamadı: {video}")
    frames = {str(k): [r[:5] for r in found[k]] for k in sorted(found) if found[k]}
    payload = {
        "step": step, "total_frames": reader.total_frames, "sampled_frames": reader.sampled,
        "detected_frames": len(frames), "tiles_per_sample": round(n_tiles / reader.sampled, 2),
        "elapsed_sec": round(time.time() - start, 2), "device": device, **meta, "frames": frames,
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
