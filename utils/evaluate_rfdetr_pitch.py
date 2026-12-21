"""
utils/evaluate_rfdetr_pitch.py
------------------------------
RF-DETR 19-nokta saha kalibrasyon modelinin gerçek insan etiketli COCO keypoint
veri setleri (`valid` ve `test`) üzerindeki homografi isabetini METRE ve PİKSEL
cinsinden ölçer.

Ölçüm akışı:
  1) Model tahmini (RF-DETR Keypoint Preview, veya önceden kaydedilmiş tahmin JSON'u)
  2) `RFDETRPitchCalibrator.estimate_homography_from_19_keypoints` ile homografi ve
     yarı saha (L/R) kestirimi
  3) İnsan etiketli noktaların (COCO `v > 0`) sahadaki gerçek konumu ile homografinin
     verdiği saha konumu arasındaki fark (metre: medyan ve %90'lık dilim) ve
     piksel cinsinden yeniden izdüşüm hatası (medyan ve %90'lık dilim).

Örnek kullanım (RF-DETR sanal ortamında):
    $env:PYTHONUTF8="1"
    $env:PYTHONIOENCODING="utf-8"
    C:\\football_data\\venvs\\rfdetr\\Scripts\\python.exe utils\\evaluate_rfdetr_pitch.py ^
        --dataset-dir C:\\football_data\\datasets\\pitch_eval_v2 ^
        --weights C:\\football_data\\rfdetr_runs\\pitch_kp_v7\\checkpoint_best_total.pth ^
        --device cuda --compare-line-refine
"""

import argparse
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from config import config  # noqa: E402
from modules.rfdetr_pitch_calibrator import (  # noqa: E402
    RFDETRPitchCalibrator,
    half_pitch_to_world,
)
from utils.pitch_keypoints_rfdetr import (  # noqa: E402
    load_rfdetr_keypoint_model,
    predict_frame_keypoints,
    resolve_device,
    validate_rfdetr_weights,
)


def _percentile(vals: Sequence[float], q: float) -> Optional[float]:
    if not vals:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    return round(float(np.percentile(arr, q)), 4)


def _infer_gt_side(
    gt_kps: np.ndarray,
    frame_shape: Tuple[int, ...],
    gt_calibrator: RFDETRPitchCalibrator,
) -> Optional[str]:
    """İnsan etiketli noktalardan (>=4 doğrudaş olmayan) saha yarısını ('L'|'R') bulur."""
    vis = gt_kps[:, 2] > 0
    if int(vis.sum()) < 4:
        return None
    synthetic = np.zeros_like(gt_kps, dtype=np.float64)
    synthetic[vis, :2] = gt_kps[vis, :2]
    synthetic[vis, 2] = 1.0
    res = gt_calibrator.estimate_homography_from_19_keypoints(synthetic, frame_shape, frame=None)
    return res.side if res.success else None


def predict_dataset_splits(
    dataset_dir: Path,
    splits: Sequence[str],
    weights_path: str,
    expected_sha256: Optional[str] = None,
    device: str = "auto",
    det_threshold: float = 0.0,
) -> Tuple[Dict[str, Dict[str, Optional[list]]], str]:
    """Belirtilen COCO bölmelerindeki tüm kareler için RF-DETR 19-nokta tahmini üretir."""
    resolved_weights, sha256 = validate_rfdetr_weights(weights_path, expected_sha256=expected_sha256)
    resolved_device = resolve_device(device)
    model = load_rfdetr_keypoint_model(resolved_weights, device=resolved_device)

    all_preds: Dict[str, Dict[str, Optional[list]]] = {}
    for split in splits:
        split_dir = dataset_dir / split
        ann_path = split_dir / "_annotations.coco.json"
        if not ann_path.is_file():
            raise FileNotFoundError(f"COCO etiket dosyası bulunamadı: {ann_path}")
        with open(ann_path, "r", encoding="utf-8") as fh:
            coco = json.load(fh)
        split_preds: Dict[str, Optional[list]] = {}
        for im in coco["images"]:
            img_path = split_dir / im["file_name"]
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                raise IOError(f"Görüntü okunamadı: {img_path}")
            split_preds[im["file_name"]] = predict_frame_keypoints(model, bgr, det_threshold)
        all_preds[split] = split_preds
    return all_preds, sha256


def evaluate_split(
    split_dir: Path,
    split_predictions: Dict[str, Optional[list]],
    line_refine: bool = True,
    keypoint_conf_threshold: Optional[float] = None,
    ransac_thresh_px: Optional[float] = None,
    max_reproj_err_px: Optional[float] = None,
    max_reproj_err_m: Optional[float] = None,
    side_ratio: Optional[float] = None,
    gt_sides_override: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Tek bir COCO bölmesi üzerinde metre ve piksel kalibrasyon hatalarını hesaplar."""
    ann_path = split_dir / "_annotations.coco.json"
    with open(ann_path, "r", encoding="utf-8") as fh:
        coco = json.load(fh)

    calibrator = RFDETRPitchCalibrator(
        predictions={},
        keypoint_conf_threshold=keypoint_conf_threshold,
        ransac_thresh_px=ransac_thresh_px,
        max_reproj_err_px=max_reproj_err_px,
        max_reproj_err_m=max_reproj_err_m,
        side_ratio=side_ratio,
        line_refine=line_refine,
    )
    # İnsan etiketlerinden bağımsız taraf doğrulaması için gevşek eşikli yardımcı
    gt_side_cal = RFDETRPitchCalibrator(
        predictions={},
        keypoint_conf_threshold=0.5,
        ransac_thresh_px=25.0,
        max_reproj_err_px=40.0,
        max_reproj_err_m=5.0,
        line_refine=False,
    )

    ann_by_img = {int(a["image_id"]): a for a in coco["annotations"]}
    meter_errors: List[float] = []
    pixel_errors: List[float] = []
    frames_detail: List[Dict[str, Any]] = []
    n_calibrated = 0
    n_refined = 0
    side_checked = 0
    side_correct = 0

    for im in coco["images"]:
        fname = im["file_name"]
        an = ann_by_img.get(int(im["id"]))
        if an is None:
            continue
        gt_kps = np.asarray(an["keypoints"], dtype=np.float64).reshape(-1, 3)
        vis_idx = np.where(gt_kps[:, 2] > 0)[0]

        img_path = split_dir / fname
        frame = cv2.imread(str(img_path)) if line_refine else None
        frame_shape = frame.shape if frame is not None else (int(im["height"]), int(im["width"]), 3)

        pred = split_predictions.get(fname)
        if pred is None:
            frames_detail.append({
                "file_name": fname,
                "status": "no_detection",
                "gt_keypoints": int(len(vis_idx)),
            })
            continue

        pred_arr = np.asarray(pred, dtype=np.float64)
        res = calibrator.estimate_homography_from_19_keypoints(pred_arr, frame_shape, frame=frame)
        if not res.success or res.homography_matrix is None or res.side is None:
            frames_detail.append({
                "file_name": fname,
                "status": res.reason or "failed",
                "gt_keypoints": int(len(vis_idx)),
                "pred_keypoints": res.num_keypoints,
            })
            continue

        n_calibrated += 1
        if res.reason == "ok_line_refined":
            n_refined += 1

        gt_side = (gt_sides_override or {}).get(fname) or _infer_gt_side(gt_kps, frame_shape, gt_side_cal)
        eval_side = gt_side or res.side
        if gt_side is not None:
            side_checked += 1
            if res.side == gt_side:
                side_correct += 1

        H_px_to_m = res.homography_matrix
        try:
            H_m_to_px = np.linalg.inv(H_px_to_m)
        except np.linalg.LinAlgError:
            frames_detail.append({
                "file_name": fname,
                "status": "singular_inverse",
                "gt_keypoints": int(len(vis_idx)),
            })
            continue

        if len(vis_idx) == 0:
            frames_detail.append({
                "file_name": fname,
                "status": res.reason,
                "side": res.side,
                "gt_side": gt_side,
                "gt_keypoints": 0,
            })
            continue

        gt_px = gt_kps[vis_idx, :2]
        gt_m = np.asarray([half_pitch_to_world(int(i), eval_side) for i in vis_idx], dtype=np.float64)

        w_m = H_px_to_m[2, 0] * gt_px[:, 0] + H_px_to_m[2, 1] * gt_px[:, 1] + H_px_to_m[2, 2]
        ok_m = np.isfinite(w_m) & (np.abs(w_m) > 1e-9)
        proj_m = cv2.perspectiveTransform(gt_px.reshape(1, -1, 2), H_px_to_m)[0]
        err_m = np.linalg.norm(proj_m[ok_m] - gt_m[ok_m], axis=1)

        w_px = H_m_to_px[2, 0] * gt_m[:, 0] + H_m_to_px[2, 1] * gt_m[:, 1] + H_m_to_px[2, 2]
        ok_px = np.isfinite(w_px) & (np.abs(w_px) > 1e-9)
        proj_px = cv2.perspectiveTransform(gt_m.reshape(1, -1, 2), H_m_to_px)[0]
        err_px = np.linalg.norm(proj_px[ok_px] - gt_px[ok_px], axis=1)

        err_m_valid = [float(x) for x in err_m if math.isfinite(float(x))]
        err_px_valid = [float(x) for x in err_px if math.isfinite(float(x))]
        meter_errors.extend(err_m_valid)
        pixel_errors.extend(err_px_valid)

        frames_detail.append({
            "file_name": fname,
            "status": res.reason,
            "side": res.side,
            "gt_side": gt_side,
            "pred_keypoints": res.num_keypoints,
            "num_inliers": res.num_inliers,
            "gt_keypoints": int(len(vis_idx)),
            "median_error_m": _percentile(err_m_valid, 50),
            "p90_error_m": _percentile(err_m_valid, 90),
            "median_reproj_px": _percentile(err_px_valid, 50),
            "p90_reproj_px": _percentile(err_px_valid, 90),
            "line_inlier_ratio": res.line_inlier_ratio,
        })

    n_total = len(coco["images"])
    return {
        "split": split_dir.name,
        "line_refine": line_refine,
        "total_frames": n_total,
        "calibrated_frames": n_calibrated,
        "refined_frames": n_refined,
        "valid_table_ratio": round(n_calibrated / n_total, 4) if n_total else None,
        "side_checked": side_checked,
        "side_correct": side_correct,
        "points_evaluated": len(meter_errors),
        "median_error_m": _percentile(meter_errors, 50),
        "p90_error_m": _percentile(meter_errors, 90),
        "median_reproj_px": _percentile(pixel_errors, 50),
        "p90_reproj_px": _percentile(pixel_errors, 90),
        "frames": frames_detail,
    }


def format_report_tr(results: List[Dict[str, Any]]) -> str:
    """Ölçüm sonuçlarını okunaklı Türkçe özet tablosu olarak biçimlendirir."""
    lines = [
        "RF-DETR SAHA KALİBRASYONU GERÇEK ÖLÇÜM ÖZETİ",
        "| Bölme | Çizgi İyileştirme | Kalibre Kare | Taraf Doğruluğu | Nokta | Medyan (m) | %90 (m) | Medyan (px) | %90 (px) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    def _f(v, digits=2):
        return "-" if v is None else f"{v:.{digits}f}"

    for r in results:
        refine_lbl = "Açık" if r["line_refine"] else "Kapalı"
        side_str = f"{r['side_correct']}/{r['side_checked']}" if r["side_checked"] else "-"
        lines.append(
            f"| {r['split']} | {refine_lbl} | {r['calibrated_frames']}/{r['total_frames']} | "
            f"{side_str} | {r['points_evaluated']} | {_f(r['median_error_m'], 2)} | "
            f"{_f(r['p90_error_m'], 2)} | {_f(r['median_reproj_px'], 1)} | {_f(r['p90_reproj_px'], 1)} |"
        )
    return "\n".join(lines)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="RF-DETR 19-nokta saha kalibrasyonu gerçek ölçümü (metre ve piksel)"
    )
    parser.add_argument(
        "--dataset-dir", required=True,
        help="COCO split klasörlerini (valid/, test/) içeren veri seti dizini",
    )
    parser.add_argument(
        "--splits", nargs="+", default=["valid", "test"],
        help="Ölçülecek COCO bölmeleri (varsayılan: valid test)",
    )
    parser.add_argument(
        "--weights",
        default=os.environ.get("FOOTBALL_RFDETR_PITCH_MODEL_PATH") or getattr(config, "RFDETR_PITCH_MODEL_PATH", ""),
        help="RF-DETR ağırlık dosyası (.pth); --preds-json verilmezse zorunludur",
    )
    parser.add_argument(
        "--sha256", default=None,
        help="İsteğe bağlı beklenen model SHA-256 özeti",
    )
    parser.add_argument(
        "--device", default="auto",
        help="Çıkarım cihazı: 'auto', 'cuda' veya 'cpu'",
    )
    parser.add_argument(
        "--preds-json", default=None,
        help="Önceden kaydedilmiş tahmin JSON dosyası (verilirse model yeniden çalıştırılmaz)",
    )
    parser.add_argument(
        "--save-preds", default=None,
        help="Model tahminlerini yeniden kullanmak üzere JSON dosyasına kaydet",
    )
    parser.add_argument(
        "--no-line-refine", action="store_true",
        help="Çizgi iyileştirmeyi kapatarak ölç",
    )
    parser.add_argument(
        "--compare-line-refine", action="store_true",
        help="Hem çizgi iyileştirme açık hem kapalı olarak yan yana ölç",
    )
    parser.add_argument(
        "--json-out", default=None,
        help="Ayrıntılı ölçüm sonuçlarını JSON dosyasına kaydet",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    dataset_dir = Path(args.dataset_dir)
    model_sha256: Optional[str] = None

    if args.preds_json:
        with open(args.preds_json, "r", encoding="utf-8") as fh:
            raw_preds = json.load(fh)
        all_preds: Dict[str, Dict[str, Optional[list]]] = {}
        for split in args.splits:
            split_obj = raw_preds.get(split, {})
            norm_split: Dict[str, Optional[list]] = {}
            for fname, entry in split_obj.items():
                if isinstance(entry, dict) and "keypoints" in entry:
                    norm_split[fname] = entry["keypoints"]
                else:
                    norm_split[fname] = entry
            all_preds[split] = norm_split
    else:
        all_preds, model_sha256 = predict_dataset_splits(
            dataset_dir=dataset_dir,
            splits=args.splits,
            weights_path=args.weights,
            expected_sha256=args.sha256,
            device=args.device,
        )
        if args.save_preds:
            out_p = Path(args.save_preds)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with open(out_p, "w", encoding="utf-8") as fh:
                json.dump(all_preds, fh, ensure_ascii=False)

    refine_modes = [True, False] if args.compare_line_refine else [not args.no_line_refine]
    summaries: List[Dict[str, Any]] = []
    for refine_flag in refine_modes:
        for split in args.splits:
            summaries.append(
                evaluate_split(
                    split_dir=dataset_dir / split,
                    split_predictions=all_preds.get(split, {}),
                    line_refine=refine_flag,
                )
            )

    print(format_report_tr(summaries))
    if model_sha256:
        print(f"Model SHA-256: {model_sha256}")

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(
                {"model_sha256": model_sha256, "results": summaries},
                fh,
                ensure_ascii=False,
                indent=2,
            )
        print(f"Ayrıntılı JSON: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
