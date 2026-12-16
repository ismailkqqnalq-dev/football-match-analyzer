"""
tv_pass_analysis.py
-------------------
Tribün / TV açısı videosunda görüntü üzerinden top takibi + pas anları (kalibrasyonsuz).

RF-DETR (Apache-2.0) ayrı bir sanal ortamda çalışır; ana boru hattının bağımlılıklarına
(ultralytics) dokunulmaz. Kurulum: ``pip install -r requirements-tv.txt`` (ayrı venv).

Kullanım:
    python utils/tv_pass_analysis.py VIDEO --weights top_modeli.pth --out-dir CIKTI [--step N] [--tile] [--fp32]

Çıktılar (``--out-dir``):
    ball_track.csv     frame, x, y, kind (det/interp)
    pass_moments.csv   frame, time_sec, ball_x, ball_y
    summary.json       kapsama, pas anı sayısı, ayarlar; tüm sayılar "yaklaşık"
"""

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from modules import tv_ball_track as tv  # noqa: E402

DET_THRESHOLD = 0.02   # takip zayıf adayları da görsün diye düşük eşik
DET_TOPK = 10


def _detect(model, rgb, tile: bool):
    from PIL import Image

    im = Image.fromarray(rgb)
    W, H = im.size
    boxes = []
    for x0 in ((0, W - H) if tile and W > H else (0,)):
        sub = im.crop((x0, 0, x0 + H, H)) if tile and W > H else im
        d = model.predict(sub, threshold=DET_THRESHOLD)
        for i in range(len(d)):
            x1, y1, x2, y2 = d.xyxy[i]
            boxes.append(((x1 + x2) / 2 + x0, (y1 + y2) / 2, float(d.confidence[i])))
    boxes.sort(key=lambda b: -b[2])
    kept = []
    for b in boxes:  # karo örtüşmesindeki çift kutular
        if all(abs(b[0] - k[0]) > 8 or abs(b[1] - k[1]) > 8 for k in kept):
            kept.append(b)
    return np.array(kept[:DET_TOPK], dtype=float).reshape(-1, 3)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--weights", required=True, help="RF-DETR Small tek sınıf (ball) ağırlığı (.pth)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--step", type=int, default=None,
                    help="her N karede bir işle; verilmezse ~30 adım/sn olacak şekilde fps'ten seçilir "
                         "(takip ve pas eşikleri 30 adım/sn için ayarlandı)")
    ap.add_argument("--resolution", type=int, default=1120)
    ap.add_argument("--tile", action="store_true", help="kareyi iki kare karoya böl (küçük top için, 2x yavaş)")
    ap.add_argument("--fp32", action="store_true",
                    help="fp16 yerine fp32 çalış (fp16: RTX 4050'de 127 -> 44 ms/kare, Rochdale testinde doğruluk aynı)")
    args = ap.parse_args(argv)

    import cv2
    from rfdetr import RFDETRSmall

    os.makedirs(args.out_dir, exist_ok=True)
    model = RFDETRSmall(pretrain_weights=args.weights, resolution=args.resolution, num_classes=1)
    if not args.fp32:
        import torch

        model = model.inference(dtype=torch.float16)
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if args.step is None:
        args.step = max(1, round(fps / 30.0))
    cands, shifts, prev = [], [], None
    t0 = time.time()
    fi = 0
    while True:
        if not cap.grab():
            break
        if fi % args.step == 0:
            _, bgr = cap.retrieve()
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            shifts.append(tv.estimate_camera_shift(prev, gray) if prev is not None else (0.0, 0.0))
            prev = gray
            cands.append(_detect(model, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), args.tile))
        fi += 1
    T = len(cands)
    track = tv.track_ball(cands)
    P = tv.compensate(track, np.array(shifts), T)
    moments = tv.detect_pass_moments(P)

    with open(os.path.join(args.out_dir, "ball_track.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "x", "y", "kind"])
        for t in sorted(track):
            x, y, k = track[t]
            w.writerow([t * args.step, f"{x:.1f}", f"{y:.1f}", k])
    with open(os.path.join(args.out_dir, "pass_moments.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "time_sec", "ball_x", "ball_y"])
        for t in moments:
            x, y, _ = track[t]
            w.writerow([t * args.step, f"{t * args.step / fps:.2f}", f"{x:.1f}", f"{y:.1f}"])
    summary = {
        "video": os.path.basename(args.video),
        "fps": fps,
        "frames": fi,
        "step": args.step,
        "tile": args.tile,
        "fp16": not args.fp32,
        "ball_coverage": round(tv.coverage(track, T), 4) if T else None,
        "pass_moments": len(moments),
        "approximate": True,
        "method": "goruntu uzeri top takibi + kamera kaymasi duzeltmesi + yon kirilmasi (tv_ball_track)",
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
