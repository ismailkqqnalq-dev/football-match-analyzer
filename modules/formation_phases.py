"""Kimlikten bağımsız, kare bazlı diziliş (formation) tahmini.

Neden yeni modül? ``modules/formation.py`` iz (track_id) başına maç ortalaması alıyor; izler koptuğu için
aynı oyuncu farklı dakikalardan iki kez seçilip "2-8 vs 4-6" gibi saçma sonuçlar çıkıyor. Burada kimlik
hiç kullanılmaz:

1. Kareler ~5 Hz'e seyreltilir; her karede takımın görünen saha oyuncuları (kaleci, hakem, top hariç) alınır.
2. Konumlar takımın kendi hücumu +x olacak şekilde çevrilir (devre arası yön değişimi dahil).
3. Her karede oyuncular, ağırlık merkezine göre konumlarıyla 10 "rol yuvasına" Macar algoritmasıyla
   eşlenir; yuva şablonu kareler boyunca yinelemeli güncellenir (kayıp oyuncu yuvası boş kalır).
4. Yuvaların x'e göre sıralı dilimlenmesi hazır diziliş kalıplarıyla karşılaştırılır; olasılık paylaşımı
   güveni ve ``alternatives`` listesini verir.
5. Faz (topla/topsuz) ``possession_timeline.csv`` içindeki ``smoothed_team`` ile belirlenir; kısa el
   değiştirmeler ve geçiş anları dışlanır.

Çıktı biçimi: ``C:\\football_data\\sozlesme\\taktik_json.md`` (formation_phases.json).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
OUTPUT_NAME = "formation_phases.json"
TEAMS = ("Team A", "Team B")

SAMPLE_HZ = 5.0            # kare seyreltme
GK_MAX_X = 16.0            # kaleci sınıfı yoksa en gerideki oyuncu bu x'in gerisindeyse kaleci sayılır
DUP_DIST_M = 1.5           # aynı oyuncunun çift izi
FIELD_COUNTS = (9, 10)     # kullanılabilir kare: görünen saha oyuncusu sayısı
MIN_SECONDS = 40.0         # bu süreden az geçerli veriyle diziliş verilmez
MIN_WINDOW_SECONDS = 30.0  # zaman çizelgesi penceresi için alt sınır
WINDOW_SEC = 180
MIN_RUN_SEC = 3.0          # bundan kısa topa sahip olma serisi = geçiş
VOTE_SEC = 2.0             # topa sahip olma oylama yarı genişliği
TRIM_SEC = 1.0             # serinin başından/sonundan dışlanan süre
LINE_SIGMA_M = 4.0         # hat kalınlığı (m): x dağılımı için
LINE_PENALTY = 3.0         # her ek hat için ceza (aşırı bölmeyi önler)
MAX_FIT_FRAMES = 1500

# Kalıplar: savunma -> hücum hat büyüklükleri (toplam 10 saha oyuncusu)
FORMATIONS: Dict[str, Tuple[int, ...]] = {
    "4-4-2": (4, 4, 2), "4-3-3": (4, 3, 3), "4-2-3-1": (4, 2, 3, 1), "3-5-2": (3, 5, 2),
    "3-4-3": (3, 4, 3), "5-3-2": (5, 3, 2), "5-4-1": (5, 4, 1), "4-5-1": (4, 5, 1),
    "4-1-4-1": (4, 1, 4, 1), "3-4-2-1": (3, 4, 2, 1), "4-3-2-1": (4, 3, 2, 1),
    "3-2-5": (3, 2, 5), "2-3-5": (2, 3, 5), "3-2-4-1": (3, 2, 4, 1), "4-2-4": (4, 2, 4),
}


# --------------------------------------------------------------------------- yükleme

def _load_tracking(path: Path, hz: float) -> pd.DataFrame:
    """78 MB'lık CSV'yi parça parça okur; yalnız gereken sütunlar ve ~hz Hz kare kalır."""
    cols = ["frame_idx", "timestamp_sec", "track_id", "class_name", "team", "pitch_x", "pitch_y", "on_pitch"]
    parts: List[pd.DataFrame] = []
    last_bucket = -1
    for chunk in pd.read_csv(path, usecols=cols, chunksize=150_000):
        chunk = chunk[chunk["class_name"].isin(["player", "goalkeeper"]) & chunk["team"].isin(TEAMS)]
        if chunk.empty:
            continue
        chunk = chunk[chunk["on_pitch"].astype(str).str.lower().isin(["true", "1"])]
        chunk = chunk.dropna(subset=["pitch_x", "pitch_y", "timestamp_sec"])
        if chunk.empty:
            continue
        frames = chunk.drop_duplicates("frame_idx")[["frame_idx", "timestamp_sec"]].sort_values("frame_idx")
        bucket = np.floor(frames["timestamp_sec"].to_numpy() * hz).astype(np.int64)
        keep = np.ones(len(bucket), dtype=bool)
        keep[1:] = bucket[1:] != bucket[:-1]
        keep[0] = bucket[0] != last_bucket
        last_bucket = int(bucket[-1])
        chunk = chunk[chunk["frame_idx"].isin(set(frames["frame_idx"].to_numpy()[keep]))]
        parts.append(chunk[["frame_idx", "timestamp_sec", "class_name", "team", "pitch_x", "pitch_y"]])
    if not parts:
        return pd.DataFrame(columns=["frame_idx", "timestamp_sec", "class_name", "team", "pitch_x", "pitch_y"])
    return pd.concat(parts, ignore_index=True)


def _attack_segments(summary: Dict[str, Any], max_frame: int) -> List[Tuple[int, int, Dict[str, int]]]:
    """(başlangıç_kare, bitiş_kare, {takım: +1/-1}) listesi; ``team_shape.by_half`` kaynaklı."""
    shape = (summary or {}).get("team_shape") or {}

    def _signs(dirs: Any) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for team, val in (dirs or {}).items():
            if val in ("+x", "-x"):
                out[team] = 1 if val == "+x" else -1
        return out

    segs: List[Tuple[int, int, Dict[str, int]]] = []
    for half in shape.get("by_half") or []:
        signs = _signs(half.get("attack_directions"))
        if signs and half.get("start_frame") is not None:
            end = half.get("end_frame")
            segs.append((int(half["start_frame"]), int(end) if end is not None else max_frame, signs))
    if not segs:
        signs = _signs(shape.get("attack_directions"))
        if signs:
            segs.append((0, max_frame, signs))
    return segs


# --------------------------------------------------------------------------- kare hazırlama

def _team_frames(df: pd.DataFrame, team: str, segments: Sequence[Tuple[int, int, Dict[str, int]]]) -> Dict[str, Any]:
    """Takımın kare kare saha oyuncuları (hücum +x) ve kaleci örnekleri."""
    sub = df[df["team"] == team]
    frames: List[Dict[str, Any]] = []
    gk_pts: List[Tuple[float, float]] = []
    gk_raw_x: List[Tuple[float, int]] = []  # yön çapraz kontrolü için (ham x, işaret)
    for fidx, g in sub.groupby("frame_idx", sort=True):
        sign = 0
        for start, end, signs in segments:
            if start <= fidx <= end and team in signs:
                sign = signs[team]
                break
        if sign == 0:
            continue
        xy = g[["pitch_x", "pitch_y"]].to_numpy(dtype=float)
        if sign < 0:
            xy = np.column_stack([PITCH_LENGTH - xy[:, 0], PITCH_WIDTH - xy[:, 1]])
        ok = (xy[:, 0] > -4) & (xy[:, 0] < PITCH_LENGTH + 4) & (xy[:, 1] > -4) & (xy[:, 1] < PITCH_WIDTH + 4)
        is_gk = (g["class_name"].to_numpy() == "goalkeeper")
        xy, is_gk = xy[ok], is_gk[ok]
        for x_raw in g.loc[g["class_name"] == "goalkeeper", "pitch_x"].to_numpy(dtype=float):
            gk_raw_x.append((float(x_raw), sign))
        field = xy[~is_gk]
        gk = xy[is_gk][0] if is_gk.any() else None
        # çift izleri ele
        kept: List[np.ndarray] = []
        for p in field:
            if all(np.hypot(*(p - q)) > DUP_DIST_M for q in kept):
                kept.append(p)
        field = np.array(kept) if kept else np.zeros((0, 2))
        if gk is not None and len(field):
            field = field[np.hypot(field[:, 0] - gk[0], field[:, 1] - gk[1]) > 2.5]
        elif gk is None and len(field) and field[:, 0].min() < GK_MAX_X:
            i = int(np.argmin(field[:, 0]))
            gk = field[i]
            field = np.delete(field, i, axis=0)
        if gk is not None:
            gk_pts.append((float(gk[0]), float(gk[1])))
        frames.append({"frame": int(fidx), "t": float(g["timestamp_sec"].iloc[0]),
                       "pts": field, "gk": None if gk is None else (float(gk[0]), float(gk[1]))})
    return {"frames": frames, "gk_pts": gk_pts, "gk_raw_x": gk_raw_x}


def _gk_direction_conflict(gk_raw_x: Sequence[Tuple[float, int]]) -> bool:
    """Kaleci sınıfı örnekleri yön bilgisiyle ters mi (>=80% ters ve >=50 örnek)?"""
    if len(gk_raw_x) < 50:
        return False
    wrong = sum(1 for x, s in gk_raw_x if (x > PITCH_LENGTH / 2) == (s > 0))
    return wrong / len(gk_raw_x) >= 0.8


# --------------------------------------------------------------------------- rol yuvası eşleme

def _frame_centroid(pts: np.ndarray, template: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """(merkez, göreli konumlar, yuva eşleme) — eksik oyuncu için şablon yuvası dolgu sayılır."""
    c = pts.mean(axis=0)
    assign = None
    for _ in range(3):
        rel = pts - c
        cost = np.hypot(rel[:, None, 0] - template[None, :, 0], rel[:, None, 1] - template[None, :, 1])
        rows, cols = linear_sum_assignment(cost)
        assign = np.full(len(pts), -1, dtype=int)
        assign[rows] = cols
        if len(pts) == len(template):
            c = pts.mean(axis=0)
            break
        missing = [j for j in range(len(template)) if j not in set(cols)]
        c = (pts.sum(axis=0) + template[missing].sum(axis=0)) / len(pts)  # 9c = sum + t_missing
    return c, pts - c, assign


def _fit_slots(point_sets: List[np.ndarray], seed: int = 7) -> Optional[Dict[str, Any]]:
    """10 rol yuvası şablonu: ortalama konum, yayılım, ortalama merkez."""
    full = [p for p in point_sets if len(p) == 10]
    if len(full) < 8:
        return None
    rng = np.random.default_rng(seed)
    if len(point_sets) > MAX_FIT_FRAMES:
        idx = np.sort(rng.choice(len(point_sets), MAX_FIT_FRAMES, replace=False))
        point_sets = [point_sets[i] for i in idx]
    best: Optional[Dict[str, Any]] = None
    inits = rng.choice(len(full), size=min(6, len(full)), replace=False)
    for k in inits:
        template = full[k] - full[k].mean(axis=0)
        for _ in range(12):
            acc = np.zeros((10, 2))
            cnt = np.zeros(10)
            cents = []
            total = 0.0
            assigns = []
            for pts in point_sets:
                c, rel, assign = _frame_centroid(pts, template)
                cents.append(c)
                assigns.append((rel, assign))
                for i, j in enumerate(assign):
                    if j >= 0:
                        acc[j] += rel[i]
                        cnt[j] += 1
                        total += float(np.hypot(*(rel[i] - template[j])))
            new = acc / np.maximum(cnt, 1)[:, None]
            new -= new.mean(axis=0)
            moved = float(np.abs(new - template).max())
            template = new
            if moved < 0.05:
                break
        n_assigned = int(cnt.sum())
        score = total / max(n_assigned, 1)
        if best is None or score < best["score"]:
            res = np.zeros(10)
            for rel, assign in assigns:
                for i, j in enumerate(assign):
                    if j >= 0:
                        res[j] += float(np.sum((rel[i] - template[j]) ** 2))
            best = {"score": score, "template": template.copy(), "centroid": np.median(np.array(cents), axis=0),
                    "spread": np.sqrt(res / np.maximum(cnt, 1)), "assigns": assigns}
    return best


# --------------------------------------------------------------------------- diziliş eşleştirme

def _classify(slots: np.ndarray) -> Tuple[List[Tuple[str, float, float]], np.ndarray]:
    """Her kalıp için (ad, maliyet, pay) — pay: olasılık paylaşımı. Ayrıca yuva -> hat (1..) vektörü."""
    order = np.argsort(slots[:, 0])
    xs = slots[order, 0]
    scored: List[Tuple[str, float, Tuple[int, ...]]] = []
    for name, sizes in FORMATIONS.items():
        sse, i = 0.0, 0
        for s in sizes:
            seg = xs[i:i + s]
            sse += float(np.sum((seg - seg.mean()) ** 2))
            i += s
        cost = sse / LINE_SIGMA_M ** 2 + LINE_PENALTY * (len(sizes) - 1)
        scored.append((name, cost, sizes))
    costs = np.array([c for _, c, _ in scored])
    w = np.exp(-(costs - costs.min()) / 2.0)
    shares = w / w.sum()
    ranked = sorted(zip([n for n, _, _ in scored], costs, shares), key=lambda r: r[1])
    best_sizes = dict((n, s) for n, _, s in scored)[ranked[0][0]]
    lines = np.zeros(10, dtype=int)
    i = 0
    for li, s in enumerate(best_sizes, start=1):
        lines[order[i:i + s]] = li
        i += s
    return [(n, float(c), float(sh)) for n, c, sh in ranked], lines


def _num(v: Any, nd: int = 2) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return round(f, nd) if math.isfinite(f) else None


def _insufficient(reason: str, seconds: float = 0.0) -> Dict[str, Any]:
    return {"status": "insufficient", "reason": reason, "formation": None, "confidence": None,
            "seconds": _num(seconds, 1), "alternatives": [], "slots": [], "goalkeeper": None}


def _estimate(frames: List[Dict[str, Any]], dt: float, min_seconds: float = MIN_SECONDS) -> Dict[str, Any]:
    """Bir kare kümesinden F nesnesi üretir (sözleşmedeki F)."""
    usable = [f for f in frames if len(f["pts"]) in FIELD_COUNTS]
    seconds = len(usable) * dt
    if seconds < min_seconds:
        return _insufficient(f"Yeterli kare yok: {seconds:.0f} sn kullanılabilir (en az {min_seconds:.0f} sn gerekir).", seconds)
    fit = _fit_slots([f["pts"] for f in usable])
    if fit is None:
        return _insufficient("10 oyuncunun birlikte görüldüğü yeterli kare yok.", seconds)
    slots = fit["template"] + fit["centroid"]
    ranked, lines = _classify(slots)
    top_share = ranked[0][2]
    mean_spread = float(np.mean(fit["spread"]))
    q_time = min(1.0, seconds / 90.0)
    q_spread = float(np.clip(1.2 - mean_spread / 15.0, 0.4, 1.0))
    gks = np.array([f["gk"] for f in usable if f["gk"] is not None])
    gk = None
    if len(gks) >= 5:
        gk = {"x": _num(np.median(gks[:, 0]), 1), "y": _num(np.median(gks[:, 1]), 1)}
    alts = [{"formation": n, "share": _num(sh, 2)} for n, _, sh in ranked[1:4] if sh >= 0.08]
    order = np.lexsort((slots[:, 1], lines))
    return {
        "status": "ok", "reason": None, "formation": ranked[0][0],
        "confidence": _num(top_share * q_time * q_spread, 2), "seconds": _num(seconds, 1),
        "alternatives": alts,
        "slots": [{"line": int(lines[i]), "x": _num(slots[i, 0], 1), "y": _num(slots[i, 1], 1),
                   "spread_m": _num(fit["spread"][i], 1)} for i in order],
        "goalkeeper": gk,
    }


# --------------------------------------------------------------------------- faz

def _stable_possession(timeline: pd.DataFrame) -> pd.DataFrame:
    """Kare -> topa sahip takım. ``smoothed_team`` hâlâ titrek/boşluklu olduğundan ±VOTE_SEC içindeki
    oylamayla (>=%75 tek takım) yumuşatılır; kısa seriler ve seri kenarları (geçiş) dışlanır."""
    tl = timeline.sort_values("timestamp_sec")
    t = tl["timestamp_sec"].to_numpy(dtype=float)
    lab = tl["smoothed_team"].to_numpy(dtype=object)
    cum = {tm: np.concatenate([[0], np.cumsum(lab == tm)]) for tm in TEAMS}
    lo = np.searchsorted(t, t - VOTE_SEC, side="left")
    hi = np.searchsorted(t, t + VOTE_SEC, side="right")
    a = cum[TEAMS[0]][hi] - cum[TEAMS[0]][lo]
    b = cum[TEAMS[1]][hi] - cum[TEAMS[1]][lo]
    tot = a + b
    enough = tot >= 0.2 * (hi - lo)
    owner = np.full(len(t), None, dtype=object)
    with np.errstate(divide="ignore", invalid="ignore"):
        share_a = np.where(tot > 0, a / np.maximum(tot, 1), 0.5)
    owner[enough & (share_a >= 0.75)] = TEAMS[0]
    owner[enough & (share_a <= 0.25)] = TEAMS[1]
    stable = np.full(len(t), None, dtype=object)
    start, n = 0, len(t)
    for i in range(1, n + 1):
        if i == n or owner[i] != owner[start]:
            if owner[start] in TEAMS and t[i - 1] - t[start] >= MIN_RUN_SEC:
                idx = np.where((t >= t[start] + TRIM_SEC) & (t <= t[i - 1] - TRIM_SEC))[0]
                stable[idx] = owner[start]
            start = i
    return pd.DataFrame({"frame_idx": tl["frame_idx"].to_numpy(), "owner": stable})


def _windows(duration: float) -> List[Tuple[int, int]]:
    if duration <= 0:
        return []
    n = max(1, int(duration // WINDOW_SEC))
    edges = [i * WINDOW_SEC for i in range(n)] + [int(math.ceil(duration))]
    wins = [(edges[i], edges[i + 1]) for i in range(n)]
    # son parça 90 sn'den kısaysa öncekine kat
    if len(wins) > 1 and wins[-1][1] - wins[-1][0] < 90:
        wins[-2] = (wins[-2][0], wins[-1][1])
        wins.pop()
    return wins


# --------------------------------------------------------------------------- ana giriş

def _clean(obj: Any) -> Any:
    """NaN/inf -> None (sözleşme: NaN yazılmaz)."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(float(obj)) else None
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def _empty_teams(reason: str) -> Dict[str, Any]:
    return {t: {k: _insufficient(reason) for k in ("overall", "in_possession", "out_of_possession")} for t in TEAMS}


def write_formation_phases(run_dir: Any, hz: float = SAMPLE_HZ) -> Optional[str]:
    """``run_dir`` içinden okur, ``formation_phases.json`` yazar; yol döner (tracking yoksa ``None``)."""
    run = Path(run_dir)
    trk = run / "tracking_data.csv"
    if not trk.is_file():
        return None
    out_path = run / OUTPUT_NAME
    notes: List[str] = []
    result: Dict[str, Any] = {"version": 1, "status": "insufficient", "reason": None,
                              "teams": _empty_teams("Veri yok."), "timeline": [], "notes": notes}

    def _save(reason: Optional[str] = None) -> str:
        if reason:
            result["reason"] = reason
            result["teams"] = _empty_teams(reason)
        out_path.write_text(json.dumps(_clean(result), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        return str(out_path)

    try:
        df = _load_tracking(trk, hz)
    except (ValueError, pd.errors.EmptyDataError, KeyError):
        return None
    if df.empty:
        return _save("Takip verisinde saha içi oyuncu bulunamadı.")

    summary: Dict[str, Any] = {}
    sp = run / "match_analytics_summary.json"
    if sp.is_file():
        try:
            summary = json.loads(sp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            summary = {}
    segments = _attack_segments(summary, int(df["frame_idx"].max()))
    if not segments:
        return _save("Hücum yönü bilgisi (team_shape.by_half) yok; diziliş yönsüz tahmin edilmedi.")

    dt = 1.0 / hz
    owner_by_frame: Optional[pd.Series] = None
    tp = run / "possession_timeline.csv"
    if tp.is_file():
        try:
            tl = pd.read_csv(tp, usecols=["frame_idx", "timestamp_sec", "smoothed_team"])
            st = _stable_possession(tl)
            owner_by_frame = pd.Series(st["owner"].to_numpy(), index=st["frame_idx"].to_numpy())
        except (ValueError, KeyError):
            owner_by_frame = None
    if owner_by_frame is None:
        notes.append("possession_timeline.csv yok/okunamadı: topla/topsuz fazlar verilmedi.")

    duration = float(df["timestamp_sec"].max())
    statuses = []
    for team in TEAMS:
        data = _team_frames(df, team, segments)
        frames = data["frames"]
        if _gk_direction_conflict(data["gk_raw_x"]):
            notes.append(f"{team}: kaleci konumu hücum yönüyle çelişiyor; yön bilgisi güvenilmez olabilir.")
        if owner_by_frame is not None:
            own = owner_by_frame.reindex([f["frame"] for f in frames]).to_numpy(dtype=object)
        else:
            own = np.full(len(frames), None, dtype=object)
        for f, o in zip(frames, own):
            f["owner"] = o if o in TEAMS else None
        result["teams"][team] = {
            "overall": _estimate(frames, dt),
            "in_possession": _estimate([f for f in frames if f["owner"] == team], dt) if owner_by_frame is not None
            else _insufficient("Topa sahip olma çizelgesi yok."),
            "out_of_possession": _estimate([f for f in frames if f["owner"] not in (None, team)], dt)
            if owner_by_frame is not None else _insufficient("Topa sahip olma çizelgesi yok."),
        }
        statuses.append(result["teams"][team]["overall"]["status"])
        if owner_by_frame is not None:
            for w0, w1 in _windows(duration):
                for phase in ("in_possession", "out_of_possession"):
                    sel = [f for f in frames if w0 <= f["t"] < w1 and
                           (f["owner"] == team if phase == "in_possession" else f["owner"] not in (None, team))]
                    est = _estimate(sel, dt, MIN_WINDOW_SECONDS)
                    if est["status"] == "ok":
                        result["timeline"].append({"start_sec": w0, "end_sec": w1, "team": team, "phase": phase,
                                                   "formation": est["formation"], "confidence": est["confidence"]})
    result["timeline"].sort(key=lambda e: (e["start_sec"], e["team"], e["phase"]))
    result["status"] = "ok" if "ok" in statuses else "insufficient"
    if result["status"] == "insufficient":
        result["reason"] = "İki takım için de yeterli diziliş verisi yok."
    notes.append("Kimlikten bağımsız kare bazlı yöntem: ~5 Hz örneklenen karelerde görünen 9-10 saha oyuncusu "
                 "10 rol yuvasına eşlendi; kaleci, hakem ve top hariç.")
    notes.append("Güven düşükse diziliş kesin sayılmamalı; 'alternatives' listesi yakın kalıpları gösterir.")
    notes.append("Topla/topsuz fazlarda kısa el değiştirmeler (<%.0f sn) ve geçiş anları dışlandı." % MIN_RUN_SEC)
    return _save()
