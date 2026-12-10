"""
export_duel_candidates.py
-------------------------
Yerden ikili mücadele (ground duel) insan doğrulaması ve eşik kalibrasyonu aracı.

İki modda çalışır:
1) Aday dışa aktarma (varsayılan):
   Bir analiz klasöründeki (`--run-dir`) `tracking_data.csv` (ve varsa
   `match_analytics_summary.json`) dosyasını SALT OKUNUR biçimde okuyarak:
   - Sistemin "duel" saydığı tüm olayları,
   - Gevşetilmiş eşiklerle (varsayılan 2,5 m / 0,10 sn) yakalanıp resmi eşiklerin
     hemen altında kalan "sınırda" (not_duel) adayları
   zaman sırasıyla tek bir CSV dosyasına yazar.

   Aday sayısı `--max-candidates` (varsayılan 40) üstüne çıkarsa tüm `duel`
   kayıtları korunur; `not_duel` kayıtları arasından `borderline_score` (resmi
   eşiklere yakınlık puanı) en yüksek olanlar seçilir.

2) Etiket değerlendirme ve eşik önerisi (`--evaluate <labeled.csv>`):
   `human_label` sütunu doldurulmuş bir aday CSV'sini okuyarak mevcut sistemin
   precision / recall / F1 metriklerini, özellik dağılımlarını ve insan
   etiketlerine göre iyileştirilmiş config eşik önerilerini basar.

Kullanım örnekleri:
    python utils/export_duel_candidates.py --run-dir %TEMP%\\p4_base \\
        --out %TEMP%\\duel_v2\\duel_candidates.csv

    python utils/export_duel_candidates.py --evaluate %TEMP%\\duel_v2\\labeled.csv
"""

import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from config import config
from modules.duel_stats import collect_ground_duel_candidates
from modules.match_analytics import MatchAnalyzer

CSV_COLUMNS = [
    "candidate_id",
    "time_mmss",
    "start_sec",
    "end_sec",
    "carrier_team",
    "carrier_track_id",
    "challenger_team",
    "challenger_track_id",
    "min_dist_m",
    "duration_sec",
    "closing_speed_mps",
    "tangential_speed_mps",
    "carrier_speed_drop",
    "system_decision",
    "system_outcome",
    "human_label",
    "human_note",
]

_POSITIVE_LABELS = {
    "duel",
    "1",
    "1.0",
    "true",
    "yes",
    "y",
    "t",
    "evet",
    "mücadele",
    "mucadele",
}
_NEGATIVE_LABELS = {
    "not_duel",
    "not-duel",
    "not duel",
    "0",
    "0.0",
    "false",
    "no",
    "n",
    "f",
    "hayır",
    "hayir",
    "değil",
    "degil",
}


def format_time_mmss(sec: float) -> str:
    """Saniye değerini en yakın tam saniyeye yuvarlayıp MM:SS biçiminde döndürür."""
    total_sec = max(0, int(round(float(sec))))
    minutes, seconds = divmod(total_sec, 60)
    return f"{minutes:02d}:{seconds:02d}"


def parse_human_label(value: Any) -> Optional[bool]:
    """İnsan etiketini True (duel), False (not_duel) veya None (boş/belirsiz) olarak ayrıştırır."""
    if value is None:
        return None
    if isinstance(value, (float, np.floating)) and math.isnan(float(value)):
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    text = str(value).strip().lower()
    if not text or text in {"nan", "none", "null", "uncertain", "skip", "?"}:
        return None
    if text in _POSITIVE_LABELS:
        return True
    if text in _NEGATIVE_LABELS:
        return False
    return None


def _infer_fps(run_dir: str, df: pd.DataFrame, fps_override: Optional[float] = None) -> float:
    if fps_override is not None and fps_override > 0:
        return float(fps_override)

    summary_path = os.path.join(
        run_dir,
        getattr(config, "EXPORT_ANALYTICS_SUMMARY_FILENAME", "match_analytics_summary.json"),
    )
    if os.path.isfile(summary_path):
        try:
            with open(summary_path, "r", encoding="utf-8") as f:
                summary = json.load(f)
            fps_val = float(summary.get("fps") or 0.0)
            if fps_val > 0.0:
                return fps_val
        except (OSError, ValueError, TypeError):
            pass

    if "frame_idx" in df.columns and "timestamp_sec" in df.columns:
        sub = df[["frame_idx", "timestamp_sec"]].dropna().drop_duplicates(subset=["frame_idx"])
        sub = sub.sort_values("frame_idx")
        if len(sub) >= 2:
            df_step = np.diff(sub["frame_idx"].to_numpy(dtype=np.float64))
            dt_step = np.diff(sub["timestamp_sec"].to_numpy(dtype=np.float64))
            valid = (df_step > 0) & (dt_step > 0)
            if np.any(valid):
                est = float(np.median(df_step[valid] / dt_step[valid]))
                if 1.0 <= est <= 240.0:
                    return round(est, 2)

    return 25.0


def select_candidates_with_cap(
    candidates: List[Dict[str, Any]],
    max_candidates: int = 40,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Tüm 'duel' kayıtlarını korur; toplam sayı max_candidates'ı aşarsa 'not_duel'
    adayları arasından eşiklere en yakın (borderline_score en yüksek) olanları seçer.
    Sonuç kronolojik sıralıdır.
    """
    duels = [c for c in candidates if c.get("system_decision") == "duel"]
    not_duels = [c for c in candidates if c.get("system_decision") != "duel"]

    capped = False
    if max_candidates > 0 and (len(duels) + len(not_duels)) > max_candidates:
        capped = True
        remaining = max(0, max_candidates - len(duels))
        not_duels_sorted = sorted(
            not_duels,
            key=lambda c: (
                -float(c.get("borderline_score", 0.0)),
                float(c.get("min_distance_m", 99.0)),
                -float(c.get("duration_sec", 0.0)),
                float(c.get("start_time_sec", 0.0)),
            ),
        )
        kept_not_duels = not_duels_sorted[:remaining]
    else:
        kept_not_duels = list(not_duels)

    selected = duels + kept_not_duels
    selected.sort(
        key=lambda c: (
            float(c["start_time_sec"]),
            float(c["end_time_sec"]),
            str(c["carrier_track_id"]),
            str(c["challenger_track_id"]),
        )
    )

    meta = {
        "total_raw": len(candidates),
        "duels_kept": len(duels),
        "not_duels_raw": len(not_duels),
        "not_duels_kept": len(kept_not_duels),
        "capped": capped,
        "max_candidates": max_candidates,
    }
    return selected, meta


def candidates_to_dataframe(candidates: List[Dict[str, Any]]) -> pd.DataFrame:
    """Seçilen aday listesini etiketleme CSV şemasına dönüştürür."""
    rows: List[Dict[str, Any]] = []
    for idx, c in enumerate(candidates, start=1):
        start_sec = round(float(c["start_time_sec"]), 2)
        end_sec = round(float(c["end_time_sec"]), 2)
        rows.append({
            "candidate_id": idx,
            "time_mmss": format_time_mmss(start_sec),
            "start_sec": start_sec,
            "end_sec": end_sec,
            "carrier_team": c["carrier_team"],
            "carrier_track_id": c["carrier_track_id"],
            "challenger_team": c["challenger_team"],
            "challenger_track_id": c["challenger_track_id"],
            "min_dist_m": round(float(c["min_distance_m"]), 2),
            "duration_sec": round(float(c["duration_sec"]), 2),
            "closing_speed_mps": round(float(c["closing_speed_mps"]), 2),
            "tangential_speed_mps": round(float(c["tangential_speed_mps"]), 2),
            "carrier_speed_drop": round(float(c["carrier_speed_drop_mps"]), 2),
            "system_decision": c["system_decision"],
            "system_outcome": c["outcome"],
            "human_label": "",
            "human_note": "",
        })
    return pd.DataFrame(rows, columns=CSV_COLUMNS)


def export_candidates_from_run_dir(
    run_dir: str,
    out_csv: str,
    fps_override: Optional[float] = None,
    relaxed_radius_m: float = 2.5,
    relaxed_min_duration_sec: float = 0.10,
    max_candidates: int = 40,
    summary_json_out: Optional[str] = None,
) -> Dict[str, Any]:
    """Verilen run-dir'den mücadele adaylarını okuyup CSV'ye yazar (girdi salt okunur)."""
    tracking_csv = os.path.join(
        run_dir,
        getattr(config, "EXPORT_CSV_FILENAME", "tracking_data.csv"),
    )
    if not os.path.isfile(tracking_csv):
        raise FileNotFoundError(f"tracking_data.csv bulunamadı: {tracking_csv}")

    df = pd.read_csv(tracking_csv)
    fps = _infer_fps(run_dir, df, fps_override=fps_override)

    analyzer = MatchAnalyzer(df, fps=fps)
    timeline_df, _ = analyzer.compute_possession()
    pass_stats = analyzer.detect_passes(timeline_df)

    resolved_codes = None
    resolved_list = None
    spells = None
    if analyzer.is_calibrated and timeline_df is not None and not timeline_df.empty:
        resolved_codes, resolved_list, _ = analyzer._get_resolved_teams_and_halves(use_calibrated=True)
        spells = analyzer._extract_spells(timeline_df)

    collected = collect_ground_duel_candidates(
        df=df,
        timeline_df=timeline_df,
        fps=fps,
        is_calibrated=analyzer.is_calibrated,
        spells=spells,
        pass_stats=pass_stats,
        resolved_team_codes=resolved_codes,
        resolved_team_list=resolved_list,
        relaxed_radius_m=relaxed_radius_m,
        relaxed_min_duration_sec=relaxed_min_duration_sec,
    )

    selected, sel_meta = select_candidates_with_cap(
        collected.get("candidates") or [],
        max_candidates=max_candidates,
    )
    out_df = candidates_to_dataframe(selected)

    out_dir = os.path.dirname(os.path.abspath(out_csv))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    out_df.to_csv(out_csv, index=False, encoding="utf-8")

    result = {
        "run_dir": os.path.abspath(run_dir),
        "out_csv": os.path.abspath(out_csv),
        "fps": fps,
        "is_calibrated": analyzer.is_calibrated,
        "bbox_available": bool(collected.get("bbox_available", False)),
        "relaxed_radius_m": relaxed_radius_m,
        "relaxed_min_duration_sec": relaxed_min_duration_sec,
        "selection": sel_meta,
        "rows_written": len(out_df),
    }

    if summary_json_out:
        s_dir = os.path.dirname(os.path.abspath(summary_json_out))
        if s_dir:
            os.makedirs(s_dir, exist_ok=True)
        duels_res = analyzer.compute_ground_duels(timeline_df, pass_stats=pass_stats)
        payload = {
            "export_meta": result,
            "ground_duels": duels_res,
        }
        with open(summary_json_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    return result


def _classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    tp = int(np.sum(y_true & y_pred))
    fp = int(np.sum((~y_true) & y_pred))
    fn = int(np.sum(y_true & (~y_pred)))
    tn = int(np.sum((~y_true) & (~y_pred)))
    n = len(y_true)

    precision = (tp / (tp + fp)) if (tp + fp) > 0 else None
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else None
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1: Optional[float] = 2.0 * precision * recall / (precision + recall)
    elif precision is not None and recall is not None:
        f1 = 0.0
    else:
        f1 = None
    accuracy = (tp + tn) / n if n > 0 else None

    def _r(v: Optional[float]) -> Optional[float]:
        return round(v, 4) if v is not None else None

    return {
        "n_labeled": n,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": _r(precision),
        "recall": _r(recall),
        "f1": _r(f1),
        "accuracy": _r(accuracy),
    }


def _candidate_thresholds(
    values: np.ndarray,
    default_val: float,
    max_grid: int = 9,
    pos_values: Optional[np.ndarray] = None,
) -> List[float]:
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return [round(default_val, 3)]
    uniq = np.unique(np.round(finite, 3))
    cands = {round(float(default_val), 3)}
    if pos_values is not None:
        pf = pos_values[np.isfinite(pos_values)]
        if len(pf) > 0:
            cands.add(round(float(np.min(pf)), 3))
            cands.add(round(float(np.max(pf)), 3))
            cands.add(round(float(np.median(pf)), 3))
    if len(uniq) <= max_grid:
        for v in uniq:
            cands.add(round(float(v), 3))
        for i in range(len(uniq) - 1):
            cands.add(round(float((uniq[i] + uniq[i + 1]) * 0.5), 3))
    else:
        qs = np.linspace(0.1, 0.9, max_grid)
        for q in np.quantile(finite, qs):
            cands.add(round(float(q), 3))
    return sorted(cands)


def evaluate_labeled_candidates(df: pd.DataFrame) -> Dict[str, Any]:
    """
    human_label sütunu doldurulmuş aday tablosu üzerinde precision/recall/F1 ve
    config eşik önerilerini hesaplar.
    """
    if "human_label" not in df.columns or "system_decision" not in df.columns:
        raise ValueError("CSV içinde 'human_label' ve 'system_decision' sütunları zorunludur.")

    parsed = [parse_human_label(v) for v in df["human_label"].tolist()]
    valid_idx = [i for i, v in enumerate(parsed) if v is not None]
    unlabeled_count = len(df) - len(valid_idx)

    if not valid_idx:
        return {
            "status": "no_labels",
            "total_rows": len(df),
            "labeled_rows": 0,
            "unlabeled_rows": unlabeled_count,
            "current_metrics": _classification_metrics(
                np.empty(0, dtype=bool), np.empty(0, dtype=bool)
            ),
            "feature_summary": {},
            "threshold_suggestions": None,
        }

    sub = df.iloc[valid_idx].reset_index(drop=True)
    y_true = np.array([bool(parsed[i]) for i in valid_idx], dtype=bool)
    y_sys = np.array(
        [str(v).strip().lower() == "duel" for v in sub["system_decision"].tolist()],
        dtype=bool,
    )

    current_metrics = _classification_metrics(y_true, y_sys)

    feature_specs = [
        ("min_dist_m", "GROUND_DUEL_RADIUS_M", "<=", float(getattr(config, "GROUND_DUEL_RADIUS_M", 2.0))),
        ("duration_sec", "GROUND_DUEL_MIN_DURATION_SEC", ">=", float(getattr(config, "GROUND_DUEL_MIN_DURATION_SEC", 0.40))),
        ("closing_speed_mps", "GROUND_DUEL_MIN_CLOSING_SPEED_MPS", ">=", float(getattr(config, "GROUND_DUEL_MIN_CLOSING_SPEED_MPS", 0.80))),
        ("tangential_speed_mps", "GROUND_DUEL_MAX_TANGENTIAL_SPEED_MPS", "<=", float(getattr(config, "GROUND_DUEL_MAX_TANGENTIAL_SPEED_MPS", 2.50))),
        ("carrier_speed_drop", "GROUND_DUEL_MIN_CARRIER_SPEED_DROP_MPS", ">=", float(getattr(config, "GROUND_DUEL_MIN_CARRIER_SPEED_DROP_MPS", 0.80))),
    ]

    feature_summary: Dict[str, Any] = {}
    arrays: Dict[str, np.ndarray] = {}
    grids: Dict[str, List[float]] = {}

    for col, cfg_name, op, cur_val in feature_specs:
        if col not in sub.columns:
            continue
        arr = pd.to_numeric(sub[col], errors="coerce").to_numpy(dtype=np.float64)
        arrays[col] = arr
        pos_vals = arr[y_true & np.isfinite(arr)]
        neg_vals = arr[(~y_true) & np.isfinite(arr)]

        grid = _candidate_thresholds(arr, cur_val, max_grid=7, pos_values=pos_vals)
        grids[col] = grid

        best_1d_thr = cur_val
        best_1d_key = (-1.0, -1.0, -999.0)
        for thr in grid:
            pred = (arr <= thr) if op == "<=" else (arr >= thr)
            pred = pred & np.isfinite(arr)
            m = _classification_metrics(y_true, pred)
            f1_v = m["f1"] if m["f1"] is not None else -1.0
            p_v = m["precision"] if m["precision"] is not None else -1.0
            key = (f1_v, p_v, -abs(thr - cur_val))
            if key > best_1d_key:
                best_1d_key = key
                best_1d_thr = thr

        feature_summary[col] = {
            "config_name": cfg_name,
            "operator": op,
            "current_threshold": cur_val,
            "best_1d_threshold": round(best_1d_thr, 3),
            "best_1d_f1": round(best_1d_key[0], 4) if best_1d_key[0] >= 0 else None,
            "duel_median": round(float(np.median(pos_vals)), 3) if len(pos_vals) > 0 else None,
            "not_duel_median": round(float(np.median(neg_vals)), 3) if len(neg_vals) > 0 else None,
        }

    # Birleşik eşik önerisi (en temel 4 kapı üzerinde ızgara araması: mesafe, süre, kapanma, teğet)
    joint_cols = [
        ("min_dist_m", "GROUND_DUEL_RADIUS_M", "<=", float(getattr(config, "GROUND_DUEL_RADIUS_M", 2.0))),
        ("duration_sec", "GROUND_DUEL_MIN_DURATION_SEC", ">=", float(getattr(config, "GROUND_DUEL_MIN_DURATION_SEC", 0.40))),
        ("closing_speed_mps", "GROUND_DUEL_MIN_CLOSING_SPEED_MPS", ">=", float(getattr(config, "GROUND_DUEL_MIN_CLOSING_SPEED_MPS", 0.80))),
        ("tangential_speed_mps", "GROUND_DUEL_MAX_TANGENTIAL_SPEED_MPS", "<=", float(getattr(config, "GROUND_DUEL_MAX_TANGENTIAL_SPEED_MPS", 2.50))),
    ]
    available_joint = [spec for spec in joint_cols if spec[0] in arrays]

    threshold_suggestions: Optional[Dict[str, Any]] = None
    if available_joint and np.any(y_true) and np.any(~y_true):
        # Arama boyutunu küçük tutmak için her eksende kompakt aday listesi + pozitif sınırları kullan
        compact_grids = [
            _candidate_thresholds(
                arrays[col],
                cur_val,
                max_grid=5,
                pos_values=arrays[col][y_true & np.isfinite(arrays[col])],
            )
            for col, _, _, cur_val in available_joint
        ]
        # Mevcut config eşiklerinin kesinlikle dahil olmasını sağla
        for idx_g, (_, _, _, cur_val) in enumerate(available_joint):
            rv = round(cur_val, 3)
            if rv not in compact_grids[idx_g]:
                compact_grids[idx_g].append(rv)

        best_key = (-1.0, -1.0, -1.0, -999.0)
        best_combo: Optional[Tuple[float, ...]] = None
        best_metrics: Optional[Dict[str, Any]] = None

        # Kartezyen çarpım (en fazla 6^4 = 1296 kombinasyon -> birkaç ms)
        from itertools import product

        for combo in product(*compact_grids):
            pred = np.ones(len(sub), dtype=bool)
            dist_from_cur = 0.0
            for (col, _, op, cur_val), thr in zip(available_joint, combo):
                arr = arrays[col]
                if op == "<=":
                    pred &= np.isfinite(arr) & (arr <= thr)
                else:
                    pred &= np.isfinite(arr) & (arr >= thr)
                dist_from_cur += abs(thr - cur_val) / max(abs(cur_val), 0.1)

            m = _classification_metrics(y_true, pred)
            f1_v = m["f1"] if m["f1"] is not None else -1.0
            p_v = m["precision"] if m["precision"] is not None else -1.0
            r_v = m["recall"] if m["recall"] is not None else -1.0
            key = (f1_v, p_v, r_v, -dist_from_cur)
            if key > best_key:
                best_key = key
                best_combo = combo
                best_metrics = m

        if best_combo is not None and best_metrics is not None:
            suggested_cfg = {
                cfg_name: round(float(thr), 3)
                for (_, cfg_name, _, _), thr in zip(available_joint, best_combo)
            }
            if "carrier_speed_drop" in feature_summary:
                suggested_cfg["GROUND_DUEL_MIN_CARRIER_SPEED_DROP_MPS"] = feature_summary[
                    "carrier_speed_drop"
                ]["best_1d_threshold"]
            threshold_suggestions = {
                "suggested_config": suggested_cfg,
                "projected_metrics": best_metrics,
            }

    return {
        "status": "ok",
        "total_rows": len(df),
        "labeled_rows": len(valid_idx),
        "unlabeled_rows": unlabeled_count,
        "positive_labels": int(np.sum(y_true)),
        "negative_labels": int(np.sum(~y_true)),
        "current_metrics": current_metrics,
        "feature_summary": feature_summary,
        "threshold_suggestions": threshold_suggestions,
    }


def _print_evaluation_report(res: Dict[str, Any]) -> None:
    print("=== Yerden İkili Mücadele Kalibrasyon Değerlendirmesi ===")
    print(
        f"Toplam satır: {res['total_rows']} | Etiketli: {res['labeled_rows']} "
        f"| Boş/atlanan: {res['unlabeled_rows']}"
    )
    if res["status"] != "ok":
        print("Etiketli satır bulunamadı; 'human_label' sütununu 'duel' veya 'not_duel' ile doldurun.")
        return

    cm = res["current_metrics"]
    print(
        f"İnsan etiketi dağılımı -> duel: {res['positive_labels']}, not_duel: {res['negative_labels']}"
    )
    print(
        f"Mevcut sistem -> TP={cm['tp']} FP={cm['fp']} FN={cm['fn']} TN={cm['tn']} | "
        f"Precision={cm['precision']} Recall={cm['recall']} F1={cm['f1']} Acc={cm['accuracy']}"
    )

    if res["feature_summary"]:
        print("\nÖzellik özeti (medyan duel vs not_duel ve tekli eşik):")
        for col, info in res["feature_summary"].items():
            print(
                f"  - {col:22s}: duel_med={info['duel_median']} vs not_duel_med={info['not_duel_median']} "
                f"| mevcut={info['operator']}{info['current_threshold']} "
                f"| 1B öneri={info['operator']}{info['best_1d_threshold']} (F1={info['best_1d_f1']})"
            )

    sugg = res.get("threshold_suggestions")
    if sugg:
        pm = sugg["projected_metrics"]
        print("\nBirleşik eşik önerisi:")
        for k, v in sugg["suggested_config"].items():
            print(f"  {k} = {v}")
        print(
            f"Önerilen eşiklerle tahmini -> TP={pm['tp']} FP={pm['fp']} FN={pm['fn']} TN={pm['tn']} | "
            f"Precision={pm['precision']} Recall={pm['recall']} F1={pm['f1']}"
        )


def main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Yerden ikili mücadele aday listesi dışa aktarımı ve insan etiketi değerlendirmesi"
    )
    parser.add_argument(
        "--run-dir",
        help="tracking_data.csv (ve isteğe bağlı match_analytics_summary.json) içeren klasör",
    )
    parser.add_argument(
        "--out",
        help="Çıktı CSV dosya yolu (ör. duel_candidates.csv)",
    )
    parser.add_argument("--fps", type=float, default=None, help="FPS değeri (yoksa özetten okunur)")
    parser.add_argument(
        "--relaxed-radius",
        type=float,
        default=2.5,
        help="Sınırda aday taraması için gevşetilmiş yarıçap (m, varsayılan: 2.5)",
    )
    parser.add_argument(
        "--relaxed-min-duration",
        type=float,
        default=0.10,
        help="Sınırda aday taraması için gevşetilmiş en az süre (sn, varsayılan: 0.10)",
    )
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=40,
        help="CSV için en fazla aday satır sayısı (tüm duel satırları her zaman korunur; varsayılan: 40)",
    )
    parser.add_argument(
        "--summary-json-out",
        default=None,
        help="İsteğe bağlı: yeni ground_duels özetini JSON olarak kaydetme yolu",
    )
    parser.add_argument(
        "--evaluate",
        default=None,
        help="human_label doldurulmuş aday CSV'si üzerinde precision/recall ve eşik önerisi hesaplar",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Değerlendirme veya dışa aktarma sonucunu JSON olarak kaydetme yolu",
    )
    args = parser.parse_args(argv)

    if args.evaluate:
        labeled_df = pd.read_csv(args.evaluate)
        res = evaluate_labeled_candidates(labeled_df)
        _print_evaluation_report(res)
        if args.json_out:
            j_dir = os.path.dirname(os.path.abspath(args.json_out))
            if j_dir:
                os.makedirs(j_dir, exist_ok=True)
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2, ensure_ascii=False)
        return res

    if not args.run_dir or not args.out:
        parser.error("Dışa aktarma modu için --run-dir ve --out zorunludur (veya --evaluate kullanın).")

    res = export_candidates_from_run_dir(
        run_dir=args.run_dir,
        out_csv=args.out,
        fps_override=args.fps,
        relaxed_radius_m=args.relaxed_radius,
        relaxed_min_duration_sec=args.relaxed_min_duration,
        max_candidates=args.max_candidates,
        summary_json_out=args.summary_json_out,
    )
    sel = res["selection"]
    print(
        f"Aday listesi yazıldı: {res['out_csv']} "
        f"(toplam={res['rows_written']} | duel={sel['duels_kept']}, not_duel={sel['not_duels_kept']} "
        f"/ ham={sel['total_raw']}, kırpıldı={'evet' if sel['capped'] else 'hayır'}, "
        f"bbox={'var' if res['bbox_available'] else 'yok'})"
    )
    if args.json_out:
        j_dir = os.path.dirname(os.path.abspath(args.json_out))
        if j_dir:
            os.makedirs(j_dir, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
    return res


if __name__ == "__main__":
    main()
