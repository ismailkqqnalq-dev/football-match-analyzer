"""
export_pass_candidates.py
=========================
"Kaçmış olabilecek pas" adaylarını insan etiketlemesi için CSV'ye yazar ve etiketli
CSV'den kuralın isabetini ölçer. Pas ölçümümüz yapay zekâ etiketli olduğu için tek
dokunuş (yön kırılması) kuralı insan etiketiyle ölçülmeden açılmaz.

Aday türleri:
  direction_break  : yön kırılması kuralı AÇIKKEN bulunan dokunuşlu paslar (A->B, B->C)
  ball_missing     : top görünmezken (tahmin/eksik, tespit oranı < 0.5) aynı takımda el değiştirme
  filtered_short   : aynı takımda el değiştirme ama süre/mesafe/hız/süreksizlik filtresine takılıp elendi

Kullanım:
    python utils/export_pass_candidates.py --run-dir $env:TEMP\\p4_base --out $env:TEMP\\pass_v2\\pass_candidates.csv
    python utils/export_pass_candidates.py --evaluate etiketli.csv

Etiketleme: `human_label` sütununa videoya bakıp "evet" (gerçek pas) / "hayır" yaz.
Seçim yöntemi (satır sayısı --target-rows'u aşarsa): odak aralığı (varsayılan 375-380 sn =
06:15-06:20) içindeki TÜM adaylar alınır; kalan kontenjan aday türlerine eşit bölünür ve her
türden zaman sırasında eşit aralıklı örnekle seçilir (rastgelelik yok, tekrarlanabilir).
"""
import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import config  # noqa: E402
from modules.match_analytics import MatchAnalyzer  # noqa: E402

COLUMNS = [
    "candidate_id", "time_mmss", "start_sec", "end_sec", "candidate_type",
    "from_team", "from_track_id", "to_team", "to_track_id",
    "ball_detected_ratio", "angle_change_deg", "dist_to_player_m",
    "system_counted", "human_label", "human_note",
]
TYPE_DIRECTION = "direction_break"
TYPE_MISSING = "ball_missing"
TYPE_FILTERED = "filtered_short"
TYPES = (TYPE_DIRECTION, TYPE_MISSING, TYPE_FILTERED)
# Elenme nedenlerinden aday sayılanlar (max_gap uzun boşluk: pas adayı değil)
FILTER_REASONS = ("min_move", "min_duration", "max_speed", "ball_discontinuity")
MISSING_RATIO_MAX = 0.5   # bu orandan az gerçek top tespiti olan geçiş "top görünmüyordu" sayılır
MATCH_TOL_SEC = 1.0       # sistem pasıyla aday eşleştirme zaman toleransı
POSITIVE = {"evet", "e", "yes", "y", "1", "true", "pas"}
NEGATIVE = {"hayır", "hayir", "h", "no", "n", "0", "false"}


def _mmss(sec: float) -> str:
    sec = max(0.0, float(sec))
    return f"{int(sec // 60):02d}:{int(sec % 60):02d}"


def _real_ball_frames(df: pd.DataFrame) -> np.ndarray:
    """Gerçek (tahmin olmayan) top tespiti olan kare numaralarını sıralı döndürür."""
    ball = df[df["class_name"] == config.BALL_CLASS_NAME]
    if "is_predicted" in ball.columns:
        pred = ball["is_predicted"].astype(str).str.lower().isin(("true", "1"))
        ball = ball[~pred]
    return np.unique(ball["frame_idx"].to_numpy(dtype=np.int64))


def _ball_ratio(real_frames: np.ndarray, f0: int, f1: int, fps: float) -> float:
    """[f0, f1] karelerinin kaçında gerçek top tespiti var (en az 0,2 sn'lik pencere)."""
    min_w = max(2, int(round(0.2 * fps)))
    if f1 - f0 + 1 < min_w:
        pad = (min_w - (f1 - f0 + 1) + 1) // 2
        f0, f1 = f0 - pad, f1 + pad
    n_real = int(np.searchsorted(real_frames, f1, side="right") - np.searchsorted(real_frames, f0, side="left"))
    return round(n_real / float(f1 - f0 + 1), 3)


def _run(df: pd.DataFrame, fps: float, enabled: bool) -> Dict[str, Any]:
    """Kuralı verilen durumda çalıştırır; olay, elenen geçiş, spell ve dokunuş bilgisini döndürür."""
    old = getattr(config, "PASS_DIRECTION_BREAK_ENABLED", False)
    config.PASS_DIRECTION_BREAK_ENABLED = enabled
    try:
        an = MatchAnalyzer(df=df, fps=fps)
        timeline, _ = an.compute_possession()
        rejected: List[Dict[str, Any]] = []
        passes = an.detect_passes(timeline, rejected=rejected)
        spells = an._extract_spells(timeline)
        nearest = (
            dict(zip(timeline["frame_idx"].astype(int), timeline["nearest_dist"]))
            if not timeline.empty else {}
        )
        return {
            "events": passes["events"], "rejected": rejected, "spells": spells,
            "touches": an._last_direction_break_info or [], "nearest": nearest,
        }
    finally:
        config.PASS_DIRECTION_BREAK_ENABLED = old


def _is_counted(base_events: List[Dict[str, Any]], f_tid: str, t_tid: str, start_sec: float) -> bool:
    return any(
        e["event_type"] == "completed_pass"
        and e["from_track_id"] == f_tid and e["to_track_id"] == t_tid
        and abs(e["start_time_sec"] - start_sec) <= MATCH_TOL_SEC
        for e in base_events
    )


def build_candidates(df: pd.DataFrame, fps: float) -> pd.DataFrame:
    """Tüm aday havuzunu (zamana göre sıralı, candidate_id'siz) üretir."""
    base = _run(df, fps, enabled=False)
    opened = _run(df, fps, enabled=True)
    real = _real_ball_frames(df)
    rows: Dict[Tuple[str, str, int], Dict[str, Any]] = {}

    def add(ctype: str, f_tid, t_tid, f_team, t_team, f0: int, f1: int, counted: bool,
            angle: Optional[float] = None, dist: Optional[float] = None) -> None:
        key = (str(f_tid), str(t_tid), int(f0))
        if key in rows:
            return
        rows[key] = {
            "start_sec": round(f0 / fps, 3), "end_sec": round(f1 / fps, 3),
            "candidate_type": ctype,
            "from_team": f_team, "from_track_id": f_tid, "to_team": t_team, "to_track_id": t_tid,
            "ball_detected_ratio": _ball_ratio(real, f0, f1, fps),
            "angle_change_deg": None if angle is None else round(angle, 1),
            "dist_to_player_m": None if dist is None else round(dist, 2),
            "system_counted": "evet" if counted else "hayır",
        }

    # (a) yön kırılması dokunuşlu paslar (kural açık çalıştırmadan)
    for e in opened["events"]:
        if e["event_type"] != "completed_pass" or e.get("detection") != "direction_break":
            continue
        tch = None
        for t in opened["touches"]:
            if not t.get("applied"):
                continue
            near_start = t["track_id"] == e["from_track_id"] and abs(t["frame_idx"] - e["start_frame"]) <= 2
            near_end = t["track_id"] == e["to_track_id"] and abs(t["frame_idx"] - e["end_frame"]) <= 2
            if near_start or near_end:
                tch = t
                break
        add(TYPE_DIRECTION, e["from_track_id"], e["to_track_id"], e["from_team"], e["to_team"],
            int(e["start_frame"]), int(e["end_frame"]),
            _is_counted(base["events"], e["from_track_id"], e["to_track_id"], e["start_time_sec"]),
            None if tch is None else tch["angle_deg"], None if tch is None else tch["dist"])

    def release_dist(f_end: int) -> Optional[float]:
        v = base["nearest"].get(int(f_end))
        return None if v is None or not np.isfinite(v) else float(v)

    # (c) top görünmezken aynı takımda el değiştirme (sayılmış da olabilir)
    spells = base["spells"]
    for s1, s2 in zip(spells[:-1], spells[1:]):
        if s1["track_id"] == s2["track_id"] or s1["team"] != s2["team"] or s1["team"] not in ("Team A", "Team B"):
            continue
        f0, f1 = int(s1["end_frame"]), int(s2["start_frame"])
        if (f1 - f0) / fps > config.PASS_MAX_GAP_SEC or _ball_ratio(real, f0, f1, fps) >= MISSING_RATIO_MAX:
            continue
        add(TYPE_MISSING, s1["track_id"], s2["track_id"], s1["team"], s2["team"], f0, f1,
            _is_counted(base["events"], s1["track_id"], s2["track_id"], f0 / fps),
            None, release_dist(f0))

    # (b) filtreye takılıp elenen aynı takım el değiştirmeleri
    for r in base["rejected"]:
        if r["reason"] not in FILTER_REASONS or r["from_team"] != r["to_team"] or r["from_team"] not in ("Team A", "Team B"):
            continue
        add(TYPE_FILTERED, r["from_track_id"], r["to_track_id"], r["from_team"], r["to_team"],
            int(r["start_frame"]), int(r["end_frame"]), False, None, release_dist(r["start_frame"]))

    pool = pd.DataFrame(list(rows.values())).sort_values(["start_sec", "end_sec"]).reset_index(drop=True)
    pool["time_mmss"] = pool["start_sec"].map(_mmss)
    return pool


def select_candidates(
    pool: pd.DataFrame, target_rows: int, focus: Tuple[float, float]
) -> pd.DataFrame:
    """Odak aralığındaki tüm adaylar + kalan kontenjan türler arası eşit, zamanda eşit aralıklı örnek."""
    if len(pool) <= target_rows:
        return pool.copy()
    in_focus = (pool["start_sec"] >= focus[0]) & (pool["start_sec"] <= focus[1])
    chosen = set(pool.index[in_focus])
    quota = max(0, target_rows - len(chosen))
    rest = pool[~in_focus]
    by_type = {t: rest[rest["candidate_type"] == t].index.to_list() for t in TYPES}
    by_type = {t: v for t, v in by_type.items() if v}
    # Küçük havuzdan başlayarak eşit pay; artan kontenjan büyük havuzlara kaydırılır
    remaining_types = sorted(by_type, key=lambda t: len(by_type[t]))
    for i, t in enumerate(remaining_types):
        share = quota // (len(remaining_types) - i)
        idx = by_type[t]
        take = min(share, len(idx))
        if take > 0:
            pos = np.linspace(0, len(idx) - 1, take).round().astype(int)
            chosen.update(idx[p] for p in np.unique(pos))
        quota -= take
    return pool.loc[sorted(chosen)].copy()


def write_csv(sel: pd.DataFrame, path: str) -> None:
    out = sel.sort_values(["start_sec", "end_sec"]).reset_index(drop=True)
    out["candidate_id"] = [f"c{i + 1:03d}" for i in range(len(out))]
    out["human_label"] = ""
    out["human_note"] = ""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    out[COLUMNS].to_csv(path, index=False, encoding="utf-8-sig")


# ----------------------------------------------------------------------
# DEĞERLENDİRME
# ----------------------------------------------------------------------
def _norm_label(v: Any) -> Optional[bool]:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    s = str(v).strip().lower()
    if s in POSITIVE:
        return True
    if s in NEGATIVE:
        return False
    return None


def _prf(tp: int, fp: int, fn: int) -> Dict[str, Optional[float]]:
    p = tp / (tp + fp) if (tp + fp) else None
    r = tp / (tp + fn) if (tp + fn) else None
    f1 = 2 * p * r / (p + r) if p and r else (0.0 if (p is not None and r is not None) else None)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f1}


def evaluate_labels(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Etiketli adaylardan mevcut sistem ve kural açık durumu için kesinlik/duyarlılık ve
    eşik önerisi çıkarır. UYARI: duyarlılık yalnızca ADAY HAVUZU içindedir (havuz dışında
    kaçan paslar bilinmez); kesinlik ise etiketlenen sistem pasları üzerindendir.
    """
    d = df.copy()
    d["label"] = d["human_label"].map(_norm_label)
    d = d[d["label"].notna()].copy()
    d["label"] = d["label"].astype(bool)
    d["counted"] = d["system_counted"].astype(str).str.strip().str.lower().isin(("evet", "yes", "true", "1"))
    d["is_direction"] = d["candidate_type"] == TYPE_DIRECTION
    res: Dict[str, Any] = {"labeled_rows": int(len(d))}
    if d.empty:
        return res
    res["by_type"] = {
        t: {"labeled": int((d.candidate_type == t).sum()), "yes": int(((d.candidate_type == t) & d.label).sum())}
        for t in TYPES
    }
    for name, pred in (("current_system", d["counted"]), ("rule_on", d["counted"] | d["is_direction"])):
        tp = int((pred & d.label).sum())
        fp = int((pred & ~d.label).sum())
        fn = int((~pred & d.label).sum())
        res[name] = _prf(tp, fp, fn)

    dr = d[d.is_direction & d["angle_change_deg"].notna() & d["dist_to_player_m"].notna()]
    res["direction_rows_with_values"] = int(len(dr))
    sweep: List[Dict[str, Any]] = []
    if len(dr) >= 1:
        total_yes = int(dr.label.sum())
        for ang in range(int(config.PASS_DIRECTION_BREAK_MIN_ANGLE_DEG), 181, 5):
            for dist in (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0):
                keep = (dr.angle_change_deg >= ang) & (dr.dist_to_player_m <= dist)
                tp = int((keep & dr.label).sum())
                fp = int((keep & ~dr.label).sum())
                m = _prf(tp, fp, total_yes - tp)
                m.update({"min_angle_deg": ang, "max_dist_m": dist})
                sweep.append(m)
        sweep = [m for m in sweep if m["tp"] > 0]
        sweep.sort(key=lambda m: (m["f1"] or 0.0, m["precision"] or 0.0), reverse=True)
    res["threshold_sweep_top"] = sweep[:3]
    suggestion = None
    if sweep and len(dr) >= 5:
        # En iyi F1'i veren eşleşmelerin ortasındaki eşik önerilir (sınıra yapışık eşik yerine)
        best = [m for m in sweep if m["f1"] == sweep[0]["f1"] and m["precision"] == sweep[0]["precision"]]
        best.sort(key=lambda m: (m["min_angle_deg"], m["max_dist_m"]))
        mid = best[len(best) // 2]
        suggestion = {"PASS_DIRECTION_BREAK_MIN_ANGLE_DEG": mid["min_angle_deg"],
                      "PASS_DIRECTION_BREAK_MAX_DIST_M": mid["max_dist_m"]}
    res["threshold_suggestion"] = suggestion
    return res


def print_evaluation(res: Dict[str, Any]) -> None:
    f = lambda v: "-" if v is None else f"{v:.2f}"
    print(f"Etiketli satır: {res['labeled_rows']}")
    if res["labeled_rows"] == 0:
        print("human_label sütunu boş; önce videoya bakıp evet/hayır doldurun.")
        return
    print("Tür bazında (etiketli / evet): " + ", ".join(
        f"{t}={v['labeled']}/{v['yes']}" for t, v in res["by_type"].items()))
    print("| Durum | TP | FP | FN | Kesinlik | Duyarlılık | F1 |")
    print("|---|---|---|---|---|---|---|")
    for key, name in (("current_system", "Mevcut sistem (kural kapalı)"), ("rule_on", "Kural açık")):
        m = res[key]
        print(f"| {name} | {m['tp']} | {m['fp']} | {m['fn']} | {f(m['precision'])} | {f(m['recall'])} | {f(m['f1'])} |")
    print("(Duyarlılık yalnızca aday havuzu içindedir; havuz dışı kaçan paslar ölçülemez.)")
    if res.get("threshold_sweep_top"):
        print("En iyi eşikler (yalnız direction_break satırları):")
        for m in res["threshold_sweep_top"]:
            print(f"  açı>={m['min_angle_deg']}, mesafe<={m['max_dist_m']} m -> "
                  f"kesinlik {f(m['precision'])}, duyarlılık {f(m['recall'])}, F1 {f(m['f1'])}")
    if res.get("threshold_suggestion"):
        print("Eşik önerisi: " + json.dumps(res["threshold_suggestion"]))
    else:
        print(f"Eşik önerisi için en az 5 etiketli direction_break satırı (açı+mesafe değerli) gerekir "
              f"(şu an {res.get('direction_rows_with_values', 0)}).")


def main(argv: Optional[List[str]] = None) -> Optional[pd.DataFrame]:
    ap = argparse.ArgumentParser(description="Kaçmış pas adayı CSV'si üretir / etiketleri değerlendirir")
    ap.add_argument("--run-dir", help="tracking_data.csv içeren çalıştırma klasörü (salt okunur)")
    ap.add_argument("--out", help="Çıktı CSV (varsayılan: <TEMP>/pass_v2/pass_candidates.csv)")
    ap.add_argument("--fps", type=float, help="Varsayılan: match_analytics_summary.json ya da veriden çıkarım")
    ap.add_argument("--target-rows", type=int, default=32)
    ap.add_argument("--focus-start", type=float, default=375.0, help="Tüm adayları alınacak aralık başı (sn)")
    ap.add_argument("--focus-end", type=float, default=380.0)
    ap.add_argument("--evaluate", help="Etiketli CSV: precision/recall ve eşik önerisi bas")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if args.evaluate:
        res = evaluate_labels(pd.read_csv(args.evaluate, encoding="utf-8-sig"))
        print_evaluation(res)
        return None
    if not args.run_dir:
        ap.error("--run-dir ya da --evaluate gerekli")

    fps = args.fps
    summary_path = os.path.join(args.run_dir, "match_analytics_summary.json")
    if not fps and os.path.exists(summary_path):
        with open(summary_path, encoding="utf-8") as fh:
            fps = float(json.load(fh).get("fps") or 0) or None
    an = MatchAnalyzer.from_csv(os.path.join(args.run_dir, "tracking_data.csv"), fps=fps)
    pool = build_candidates(an.df, an.fps)
    sel = select_candidates(pool, args.target_rows, (args.focus_start, args.focus_end))
    out = args.out or os.path.join(os.environ.get("TEMP", "."), "pass_v2", "pass_candidates.csv")
    write_csv(sel, out)
    pool_path = os.path.splitext(out)[0] + "_pool.csv"
    pool.assign(candidate_id=[f"p{i + 1:03d}" for i in range(len(pool))], human_label="", human_note="")[
        COLUMNS].to_csv(pool_path, index=False, encoding="utf-8-sig")
    print(f"Havuz: {len(pool)} aday; seçilen: {len(sel)} -> {out}")
    print("Tür dağılımı (seçilen): " + ", ".join(f"{t}={int((sel.candidate_type == t).sum())}" for t in TYPES))
    return sel


if __name__ == "__main__":
    main()
