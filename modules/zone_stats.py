"""
zone_stats.py
-------------
Bölge (5 koridor x 3 bölüm = 15 hücre) istatistikleri -> `zone_summary.json`.
Sözleşme: C:/football_data/sozlesme/taktik_json.md

Koordinat yönü: Her takım kendi hücumu +x olacak şekilde çevrilir
(x' = 105 - x, y' = 68 - y; yani nokta simetrisi, iki eksen birlikte).
y' artışı hücum yönüne bakınca SAĞ kanattır. Bu, ham koordinatlarda
(+x görüntüde sağa, +y görüntüde aşağıya bakar; det > 0) doğrulandı.
Devre değişimi `match_analytics_summary.json -> team_shape.by_half` ile işlenir.

Girdi (run_dir): match_analytics_summary.json, possession_timeline.csv, tracking_data.csv
"""

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

TEAMS = ("Team A", "Team B")
PITCH_L = 105.0
PITCH_W = 68.0
MARGIN_M = 3.0          # saha dışına bu kadar taşan noktalar atılır, içeridekiler kenara kırpılır
MIN_EVIDENCE = 5        # bulgu için asgari olay sayısı
MAX_INSIGHTS = 4
MAX_TIMES = 8

LANES = [
    ("left_wing", "Sol kanat"),
    ("left_half", "Sol yarım alan"),
    ("center", "Merkez"),
    ("right_half", "Sağ yarım alan"),
    ("right_wing", "Sağ kanat"),
]
THIRDS = [("def", "Savunma"), ("mid", "Orta"), ("att", "Hücum")]
_LANE_W = PITCH_W / len(LANES)
_THIRD_W = PITCH_L / len(THIRDS)


# ----------------------------------------------------------------- yardımcılar
def _lanes_json() -> List[Dict[str, Any]]:
    return [
        {"id": lid, "label": lab, "y0": round(i * _LANE_W, 2), "y1": round((i + 1) * _LANE_W, 2)}
        for i, (lid, lab) in enumerate(LANES)
    ]


def _thirds_json() -> List[Dict[str, Any]]:
    return [
        {"id": tid, "label": lab, "x0": round(i * _THIRD_W, 2), "x1": round((i + 1) * _THIRD_W, 2)}
        for i, (tid, lab) in enumerate(THIRDS)
    ]


def _parse_dir(val: Any) -> int:
    """'+x'/'-x'/'+1'/'-1' -> 1 / -1; anlaşılmazsa 0 (bilinmiyor)."""
    s = str(val).strip().lower() if val is not None else ""
    if s in ("+x", "1", "+1"):
        return 1
    if s in ("-x", "-1"):
        return -1
    return 0


def _half_table(summary: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Devre başlangıç kareleri ve her takımın devre başına hücum yönü (+1/-1/0)."""
    halves = (summary.get("team_shape") or {}).get("by_half") or []
    halves = sorted((h for h in halves if "start_frame" in h), key=lambda h: int(h["start_frame"]))
    starts = np.array([int(h["start_frame"]) for h in halves], dtype=np.int64)
    dirs: Dict[str, np.ndarray] = {}
    for t in TEAMS:
        arr = []
        for h in halves:
            if len(halves) == 1 and h.get("detection_reason") == "default":
                arr.append(0)  # yön tahmini varsayılan: güvenilmez
            else:
                arr.append(_parse_dir((h.get("attack_directions") or {}).get(t)))
        dirs[t] = np.array(arr, dtype=np.int8)
    return starts, dirs


def _orient(team: str, frames: np.ndarray, x: np.ndarray, y: np.ndarray,
            starts: np.ndarray, dirs: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Noktaları takımın hücum yönü +x olacak şekilde çevirir; yön bilinmiyorsa NaN."""
    idx = np.clip(np.searchsorted(starts, frames, side="right") - 1, 0, len(starts) - 1)
    d = dirs[team][idx]
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    ox = np.where(d == 1, x, np.where(d == -1, PITCH_L - x, np.nan))
    oy = np.where(d == 1, y, np.where(d == -1, PITCH_W - y, np.nan))
    return ox, oy


def _cell(ox: np.ndarray, oy: np.ndarray) -> np.ndarray:
    """Hücre indeksi (lane*3 + third); geçersiz/saha dışı nokta -> -1."""
    ok = (
        np.isfinite(ox) & np.isfinite(oy)
        & (ox >= -MARGIN_M) & (ox <= PITCH_L + MARGIN_M)
        & (oy >= -MARGIN_M) & (oy <= PITCH_W + MARGIN_M)
    )
    lane = np.clip(np.floor(np.where(ok, oy, 0.0) / _LANE_W), 0, len(LANES) - 1).astype(np.int64)
    third = np.clip(np.floor(np.where(ok, ox, 0.0) / _THIRD_W), 0, len(THIRDS) - 1).astype(np.int64)
    return np.where(ok, lane * len(THIRDS) + third, -1)


def _counts(cells: np.ndarray) -> np.ndarray:
    c = cells[cells >= 0]
    return np.bincount(c, minlength=15).astype(np.float64)


def _pct(vec: np.ndarray) -> List[float]:
    s = float(vec.sum())
    if s <= 0:
        return [0.0] * len(vec)
    return [round(float(v) / s * 100.0, 2) for v in vec]


def _name(cell: int) -> str:
    lane, third = divmod(cell, len(THIRDS))
    return f"{LANES[lane][1]} / {THIRDS[third][1]} bölümü"


def _best_group(cells: np.ndarray, kinds: Tuple[str, ...] = ("cell", "lane", "third")):
    """Olayları önce en ince düzeyde (hücre), yetmezse koridor/bölüm düzeyinde
    en yoğun grupta ara; >= MIN_EVIDENCE olay veren ilk düzeyi döndürür."""
    cells = cells[cells >= 0]
    if len(cells) < MIN_EVIDENCE:
        return None
    for kind in kinds:
        if kind == "cell":
            keys = cells
        elif kind == "lane":
            keys = cells // len(THIRDS)
        else:
            keys = cells % len(THIRDS)
        cnt = np.bincount(keys)
        k = int(cnt.argmax())
        if cnt[k] >= MIN_EVIDENCE:
            return kind, k, int(cnt[k]), keys == k
    return None


def _where_text(kind: str, k: int) -> str:
    if kind == "cell":
        return _name(k)
    if kind == "lane":
        return LANES[k][1]
    return f"{THIRDS[k][1]} bölümü"


def _times(t: np.ndarray, mask: np.ndarray) -> List[float]:
    sel = np.sort(t[mask])[:MAX_TIMES]
    return [round(float(v), 1) for v in sel]


# ----------------------------------------------------------------- bulgular
def _insights(ev: Dict[str, np.ndarray]) -> List[Dict[str, Any]]:
    """Kural tabanlı en çok 4 bulgu; yalnızca sayının söylediği, < 5 olayda iddia yok."""
    out: List[Dict[str, Any]] = []

    g = _best_group(ev["loss_cell"])
    if g:
        kind, k, n, m = g
        total = int((ev["loss_cell"] >= 0).sum())
        out.append({"text": f"En çok top kaybı: {_where_text(kind, k)} ({total} kaybın {n} tanesi).",
                    "evidence_count": n, "times_sec": _times(ev["loss_t"][ev["loss_cell"] >= 0], m)})

    g = _best_group(ev["regain_cell"])
    if g:
        kind, k, n, m = g
        total = int((ev["regain_cell"] >= 0).sum())
        out.append({"text": f"En çok top kazanma: {_where_text(kind, k)} ({total} kazanmanın {n} tanesi).",
                    "evidence_count": n, "times_sec": _times(ev["regain_t"][ev["regain_cell"] >= 0], m)})

    g = _best_group(ev["pass_cell"])
    if g:
        kind, k, n, m = g
        total = int((ev["pass_cell"] >= 0).sum())
        out.append({"text": f"Pasların en çok başladığı yer: {_where_text(kind, k)} ({total} pasın {n} tanesi).",
                    "evidence_count": n, "times_sec": _times(ev["pass_t"][ev["pass_cell"] >= 0], m)})

    # bölüm bazında en düşük pas isabeti (en az MIN_EVIDENCE deneme)
    ok = ev["pass_cell"] >= 0
    third = ev["pass_cell"][ok] % len(THIRDS)
    done = ev["pass_done"][ok]
    t_ok = ev["pass_t"][ok]
    best = None
    for k in range(len(THIRDS)):
        m = third == k
        n = int(m.sum())
        if n >= MIN_EVIDENCE:
            c = int(done[m].sum())
            acc = c / n
            if best is None or acc < best[0]:
                best = (acc, k, n, c, m)
    if best:
        acc, k, n, c, m = best
        out.append({"text": f"Pas isabetinin en düşük olduğu yer: {THIRDS[k][1]} bölümü, %{acc * 100:.0f} ({n} pasın {c} tanesi isabetli).",
                    "evidence_count": n, "times_sec": _times(t_ok, m & ~done)})  # klipler: isabetsiz paslar
    return out[:MAX_INSIGHTS]


# ----------------------------------------------------------------- ana işlev
def _insufficient(reason: str) -> Dict[str, Any]:
    return {"version": 1, "status": "insufficient", "reason": reason,
            "lanes": _lanes_json(), "thirds": _thirds_json(), "teams": {}, "notes": []}


def compute_zone_summary(run_dir: str) -> Dict[str, Any]:
    """Bölge özetini sözlük olarak üretir (yazmaz)."""
    sp = os.path.join(run_dir, "match_analytics_summary.json")
    pp = os.path.join(run_dir, "possession_timeline.csv")
    tp = os.path.join(run_dir, "tracking_data.csv")
    if not all(os.path.isfile(p) for p in (sp, pp, tp)):
        return _insufficient("Gerekli analiz dosyaları (özet, topa sahiplik, takip) eksik.")
    try:
        with open(sp, "r", encoding="utf-8") as f:
            summary = json.load(f)
        poss = pd.read_csv(pp, usecols=["frame_idx", "timestamp_sec", "ball_x", "ball_y", "smoothed_team"])
        trk = pd.read_csv(
            tp,
            usecols=["frame_idx", "class_name", "team", "pitch_x", "pitch_y", "on_pitch"],
            dtype={"class_name": "category", "team": "category"},
        )
    except Exception:  # bozuk/okunamayan dosya
        return _insufficient("Analiz dosyaları okunamadı.")

    if not summary.get("is_calibrated"):
        return _insufficient("Saha kalibrasyonu yok; metre cinsinden bölge hesaplanamaz.")
    starts, dirs = _half_table(summary)
    if len(starts) == 0 or not any((dirs[t] != 0).any() for t in TEAMS):
        return _insufficient("Takımların hücum yönü belirlenemedi.")

    fps = float(summary.get("fps") or 0)
    if fps <= 0 and len(poss) > 1:
        dts = np.diff(poss["timestamp_sec"].to_numpy(dtype=np.float64))
        dts = dts[dts > 0]
        fps = 1.0 / float(np.median(dts)) if len(dts) else 0.0
    if fps <= 0:
        return _insufficient("Kare hızı (fps) belirlenemedi.")

    # frame_step: ardışık kare farkının ortancası; her satır step/fps saniyeyi temsil eder
    pf = poss["frame_idx"].to_numpy(dtype=np.int64)
    df_ = np.diff(pf)
    df_ = df_[df_ > 0]
    step = int(np.median(df_)) if len(df_) else 1
    row_sec = step / fps

    events = (summary.get("passes") or {}).get("events") or []
    have_events = bool(events)

    teams_out: Dict[str, Any] = {}
    skipped_dir = 0
    for team in TEAMS:
        # --- topla oynama süresi (topun bölgesi, takım topa sahipken)
        m = (poss["smoothed_team"] == team).to_numpy() & poss["ball_x"].notna().to_numpy() & poss["ball_y"].notna().to_numpy()
        ox, oy = _orient(team, pf[m], poss["ball_x"].to_numpy()[m], poss["ball_y"].to_numpy()[m], starts, dirs)
        poss_cnt = _counts(_cell(ox, oy))

        # --- oyuncu varlığı
        tm = (
            (trk["team"] == team).to_numpy()
            & trk["class_name"].isin(["player", "goalkeeper"]).to_numpy()
            & (trk["on_pitch"].astype(str).str.lower() == "true").to_numpy()
            & trk["pitch_x"].notna().to_numpy() & trk["pitch_y"].notna().to_numpy()
        )
        px, py = _orient(team, trk["frame_idx"].to_numpy(dtype=np.int64)[tm],
                         trk["pitch_x"].to_numpy()[tm], trk["pitch_y"].to_numpy()[tm], starts, dirs)
        pres_cnt = _counts(_cell(px, py))

        # --- olaylar
        pas_n = np.zeros(15)
        pas_ok = np.zeros(15)
        loss_n = np.zeros(15)
        reg_n = np.zeros(15)
        ev = {k: [] for k in ("pass_cell", "pass_t", "pass_done", "loss_cell", "loss_t", "regain_cell", "regain_t")}

        def _pt(e: Dict[str, Any], team_name: str, fkey: str, xk: str, yk: str):
            nonlocal skipped_dir
            if e.get(xk) is None or e.get(yk) is None or e.get(fkey) is None:
                skipped_dir += 1
                return None
            fr = np.array([int(e[fkey])], dtype=np.int64)
            ox_, oy_ = _orient(team_name, fr, np.array([float(e[xk])]), np.array([float(e[yk])]), starts, dirs)
            c = int(_cell(ox_, oy_)[0])
            if c < 0:
                skipped_dir += 1
                return None
            return c

        for e in events:
            et = e.get("event_type")
            if et not in ("completed_pass", "turnover"):
                continue
            if e.get("from_team") == team:
                c = _pt(e, team, "start_frame", "start_x", "start_y")
                if c is not None:
                    pas_n[c] += 1
                    done = et == "completed_pass"
                    pas_ok[c] += 1 if done else 0
                    ev["pass_cell"].append(c)
                    ev["pass_t"].append(float(e["start_time_sec"]))
                    ev["pass_done"].append(done)
                    if et == "turnover":
                        loss_n[c] += 1
                        ev["loss_cell"].append(c)
                        ev["loss_t"].append(float(e["start_time_sec"]))
            if et == "turnover" and e.get("to_team") == team:
                c = _pt(e, team, "end_frame", "end_x", "end_y")
                if c is not None:
                    reg_n[c] += 1
                    ev["regain_cell"].append(c)
                    ev["regain_t"].append(float(e["end_time_sec"]))

        pcts = _pct(poss_cnt)
        prs = _pct(pres_cnt)
        zones = []
        for i in range(15):
            lane, third = divmod(i, len(THIRDS))
            zones.append({
                "lane": LANES[lane][0], "third": THIRDS[third][0],
                "possession_sec": round(float(poss_cnt[i]) * row_sec, 2),
                "possession_pct": pcts[i], "presence_pct": prs[i],
                "passes": int(pas_n[i]), "passes_completed": int(pas_ok[i]),
                "turnovers": int(loss_n[i]), "regains": int(reg_n[i]),
            })

        if poss_cnt.sum() == 0 and pres_cnt.sum() == 0:
            teams_out[team] = {"status": "insufficient", "reason": "Bu takım için bölge verisi yok.",
                               "zones": [], "insights": []}
            continue
        arr = {k: np.array(v, dtype=np.int64 if k.endswith("cell") else (bool if k == "pass_done" else np.float64))
               for k, v in ev.items()}
        teams_out[team] = {"status": "ok", "reason": None, "zones": zones, "insights": _insights(arr)}

    ok_any = any(t["status"] == "ok" for t in teams_out.values())
    notes = [
        "Top ve pas tespiti yaklaşıktır; sayılar kesin olay kaydı değil, kameradan kestirilmiş değerlerdir.",
        "Pas ve top kaybı bölgesi topun son temas noktasına, top kazanma bölgesi topun alındığı noktaya göredir.",
        "Her takım kendi hücum yönü +x olacak şekilde çevrilmiştir; sol/sağ hücum yönüne bakılarak okunur.",
    ]
    if not have_events:
        notes.append("Pas olayı bulunamadı; pas, kayıp ve kazanma sayıları sıfırdır.")
    if skipped_dir:
        notes.append(f"{skipped_dir} olay konumu/yönü geçersiz olduğu için bölge sayımına alınmadı.")
    return {
        "version": 1,
        "status": "ok" if ok_any else "insufficient",
        "reason": None if ok_any else "Bölge hesabı için yeterli veri yok.",
        "lanes": _lanes_json(), "thirds": _thirds_json(),
        "teams": teams_out, "notes": notes,
    }


def write_zone_summary(run_dir: str) -> Optional[str]:
    """`zone_summary.json` dosyasını run_dir içine yazar; yazılamazsa None."""
    try:
        if not run_dir or not os.path.isdir(run_dir):
            return None
        data = compute_zone_summary(run_dir)
        out = os.path.join(run_dir, "zone_summary.json")
        tmp = out + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        os.replace(tmp, out)
        return out
    except Exception:
        return None
