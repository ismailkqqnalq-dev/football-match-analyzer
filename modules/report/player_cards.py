"""
player_cards.py
---------------
Rapor için iki şey üretir (takip verisi tek geçişte, parça parça okunur):

* `trust`: saha oturması, takım ayrımı ve top görünürlüğü ne kadar güvenilir?
* `player_cards`: yeterince uzun izlenen, takımı değişmeyen izlerin kartları
  (ısı haritası, görüldüğü süre, mesafe/hız, bulunan paslar).

Kart bir "iz"dir, futbolcu değildir: takip koparsa aynı futbolcu birden çok izde görünür.
Mesafe/hız `player_distance_summary.csv`'den, paslar `match_analytics_summary.json`'dan
gelir; burada yeniden hesaplanmaz.
"""

import os
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config import config
from modules.analytics_common import _bool_mask, _get_human_class_names
from modules.zone_stats import MARGIN_M, PITCH_L, PITCH_W, TEAMS, _cell, _half_table, _name

MIN_CARD_SEC = 20.0           # sahada en az bu kadar görülen iz kart alır
MAX_CARDS_PER_TEAM = 14
MIN_TEAM_SHARE = 0.90         # altında iz büyük olasılıkla iki kişiyi birleştiriyor
PITCH_BAD, PITCH_WARN = 0.50, 0.85      # sahaya yerleşen oyuncu görüntüsü payı
BALL_BAD, BALL_WARN = 0.20, 0.50        # topun kimde olduğu bilinen kare payı
TEAM_WARN = 0.20              # takımı değişen izlerin oyuncu görüntüsü içindeki payı
MAX_PLAUSIBLE_KMH = 36.0
GRID_X, GRID_Y = 21, 14       # yaklaşık 5 x 5 m
_CHUNK = 500_000
_COLS = {"frame_idx", "timestamp_sec", "track_id", "class_name", "team", "is_predicted", "pitch_x", "pitch_y"}


def _scan(csv_path: str, starts: np.ndarray, fps: float) -> Dict[str, Any]:
    """Gerçekten tespit edilen (tahmin olmayan) insan satırlarını iz başına toplar."""
    humans = _get_human_class_names()
    teams: Dict[str, Counter] = defaultdict(Counter)
    grids: Dict[str, np.ndarray] = {}
    span: Dict[str, List[float]] = {}
    frames: set = set()
    n_half = max(1, len(starts))
    reader = pd.read_csv(csv_path, usecols=lambda c: c in _COLS, chunksize=_CHUNK,
                         dtype={"track_id": str, "class_name": str, "team": str})
    for df in reader:
        frames.update(df["frame_idx"].unique().tolist())
        keep = df["class_name"].isin(humans) & df["track_id"].notna()
        if "is_predicted" in df.columns:
            keep &= ~_bool_mask(df["is_predicted"], na_value=False)
        df = df[keep]
        if df.empty:
            continue
        team = df["team"].where(df["class_name"] != "referee", "Referee").fillna("?")
        for (tid, tm), n in df.groupby(["track_id", team]).size().items():
            teams[tid][tm] += int(n)
        sec = df["timestamp_sec"] if "timestamp_sec" in df.columns else df["frame_idx"] / fps
        for tid, lo, hi in sec.groupby(df["track_id"]).agg(["min", "max"]).itertuples():
            old = span.get(tid, [lo, hi])
            span[tid] = [min(old[0], lo), max(old[1], hi)]
        if "pitch_x" not in df.columns or "pitch_y" not in df.columns:
            continue
        x = pd.to_numeric(df["pitch_x"], errors="coerce").to_numpy(dtype=np.float64)
        y = pd.to_numeric(df["pitch_y"], errors="coerce").to_numpy(dtype=np.float64)
        ok = (x >= -MARGIN_M) & (x <= PITCH_L + MARGIN_M) & (y >= -MARGIN_M) & (y <= PITCH_W + MARGIN_M)
        if not ok.any():
            continue
        gx = np.clip(x[ok] / PITCH_L * GRID_X, 0, GRID_X - 1).astype(np.int64)
        gy = np.clip(y[ok] / PITCH_W * GRID_Y, 0, GRID_Y - 1).astype(np.int64)
        half = np.clip(np.searchsorted(starts, df["frame_idx"].to_numpy()[ok], side="right") - 1, 0, n_half - 1)
        codes, ids = pd.factorize(df["track_id"].to_numpy()[ok])
        size = n_half * GRID_Y * GRID_X
        flat = np.bincount(codes * size + (half * GRID_Y + gy) * GRID_X + gx, minlength=len(ids) * size)
        for tid, grid in zip(ids, flat.reshape(len(ids), n_half, GRID_Y, GRID_X)):
            grids[tid] = grids[tid] + grid if tid in grids else grid
    # --frame-step ile atlanan kareler: iki kayıt arası gerçek süre
    ordered = np.sort(np.fromiter(frames, dtype=np.int64, count=len(frames)))
    step = float(np.median(np.diff(ordered))) if len(ordered) > 1 else 1.0
    return {"teams": teams, "grids": grids, "span": span, "sec_per_row": step / fps}


def _pct(share: float) -> str:
    return "%" + str(int(round(share * 100)))


def _trust(scan: Dict[str, Any], analytics: Dict[str, Any]) -> Dict[str, Any]:
    players = {t: c for t, c in scan["teams"].items() if c.most_common(1)[0][0] in TEAMS}
    total = sum(sum(c.values()) for c in players.values())
    placed = sum(int(scan["grids"][t].sum()) for t in players if t in scan["grids"])
    unstable = sum(sum(c.values()) for c in players.values()
                   if c.most_common(1)[0][1] / sum(c.values()) < MIN_TEAM_SHARE)
    poss = analytics.get("possession") or {}
    n_frames = int(poss.get("total_frames") or 0)

    pitch = placed / total if total else 0.0
    team = unstable / total if total else 0.0
    ball = int(poss.get("controlled_frames") or 0) / n_frames if n_frames else 1.0  # bilinmiyorsa uyarma
    out = {
        "pitch": {"status": "bad" if pitch < PITCH_BAD else "warn" if pitch < PITCH_WARN else "ok",
                  "share": round(pitch, 3)},
        "team": {"status": "warn" if team > TEAM_WARN else "ok", "unstable_share": round(team, 3)},
        "ball": {"status": "bad" if ball < BALL_BAD else "warn" if ball < BALL_WARN else "ok",
                 "share": round(ball, 3)},
    }
    warnings = []
    if out["pitch"]["status"] == "bad":
        warnings.append({"kind": "pitch", "text": (
            f"Saha çizgileri bu görüntüye oturtulamadı: oyuncu konumlarının yalnız {_pct(pitch)} kadarı sahaya "
            "yerleşti. Bu yüzden maç sayıları, haritalar, diziliş ve oyuncu kartları gösterilmiyor.")})
    elif out["pitch"]["status"] == "warn":
        warnings.append({"kind": "pitch", "text": (
            f"Oyuncu konumlarının {_pct(pitch)} kadarı sahaya yerleşti. Isı haritaları ve mesafeler eksik kalır.")})
    if out["ball"]["status"] == "bad":
        warnings.append({"kind": "ball", "text": (
            f"Topun kimde olduğu görüntünün yalnız {_pct(ball)} kadarında anlaşıldı. "
            "Topa sahip olma, pas, pres, bölgeler ve maç planı bu yüzden gösterilmiyor.")})
    elif out["ball"]["status"] == "warn":
        warnings.append({"kind": "ball", "text": (
            f"Topun kimde olduğu görüntünün {_pct(ball)} kadarında anlaşıldı. "
            "Topa sahip olma ve pas sayılarını kaba gösterge sayın.")})
    if out["team"]["status"] == "warn":
        warnings.append({"kind": "team", "text": (
            f"Oyuncu görüntülerinin {_pct(team)} kadarı, takımı görüntü içinde değişen izlerden geliyor. "
            "Takım karşılaştırmaları yanıltıcı olabilir.")})
    out["warnings"] = warnings
    return out


def _load_physical(run_dir: str) -> Dict[str, Dict[str, Any]]:
    path = os.path.join(run_dir, config.EXPORT_DISTANCE_SUMMARY_FILENAME)
    try:
        df = pd.read_csv(path, dtype={"track_id": str})
    except (OSError, ValueError):
        return {}
    if "track_id" not in df.columns:
        return {}
    return {r["track_id"]: r for r in df.astype(object).where(df.notna(), None).to_dict("records")}


def _physical(row: Optional[Dict[str, Any]], seen_sec: float) -> Optional[Dict[str, Any]]:
    """Ölçüm süresi görülen sürenin yarısından azsa mesafe/hız verilmez."""
    active = float((row or {}).get("active_time_sec") or 0.0)
    if active <= 0 or active < 0.5 * seen_sec:
        return None
    top = row.get("max_speed_kmh")
    return {
        "distance_m": row.get("total_distance_m"),
        "measured_sec": round(active, 1),
        "avg_speed_kmh": row.get("avg_speed_kmh"),
        "max_speed_kmh": top if top is not None and top <= MAX_PLAUSIBLE_KMH else None,
    }


def _heat(grid: np.ndarray, dirs: np.ndarray) -> Dict[str, Any]:
    """Devreleri hücum yönü sağa olacak şekilde birleştirir (ters yön = 180 derece dönüş)."""
    used = [h for h in range(len(grid)) if grid[h].any()]
    oriented = len(dirs) == len(grid) and all(dirs[h] != 0 for h in used)
    total = sum(grid[h][::-1, ::-1] if oriented and dirs[h] < 0 else grid[h] for h in used)
    main_area = None
    if oriented:
        gy, gx = np.mgrid[0:GRID_Y, 0:GRID_X]
        cells = _cell((gx.ravel() + 0.5) * PITCH_L / GRID_X, (gy.ravel() + 0.5) * PITCH_W / GRID_Y)
        main_area = _name(int(np.bincount(cells, weights=total.ravel(), minlength=15).argmax()))
    return {"oriented": oriented, "main_area": main_area,
            "heat": np.rint(total / total.max() * 100).astype(int).ravel().tolist()}


def build_player_cards(run_dir: str, analytics: Dict[str, Any]) -> Dict[str, Any]:
    """`{"trust": ..., "player_cards": ...}` döndürür; takip verisi okunamazsa trust None olur."""
    fps = float(analytics.get("fps") or 25.0)
    starts, dirs = _half_table(analytics)
    try:
        scan = _scan(os.path.join(run_dir, config.EXPORT_CSV_FILENAME), starts, fps)
    except (OSError, ValueError, KeyError):
        return {"trust": None, "player_cards": {
            "status": "not_available", "reason": "Bu koşuda oyuncu takip verisi bulunamadı."}}
    if not any(c.most_common(1)[0][0] in TEAMS for c in scan["teams"].values()):
        return {"trust": None, "player_cards": {
            "status": "insufficient", "reason": "Görüntüde takımı belli bir oyuncu yok."}}

    trust = _trust(scan, analytics)
    if trust["pitch"]["status"] == "bad":
        return {"trust": trust, "player_cards": {
            "status": "insufficient",
            "reason": "Saha çizgileri görüntüye oturmadığı için oyuncuların yeri bilinmiyor."}}

    passes: Dict[str, Counter] = defaultdict(Counter)
    for ev in (analytics.get("passes") or {}).get("events") or []:
        done = ev.get("event_type") == "completed_pass"
        passes[str(ev.get("from_track_id"))]["given" if done else "lost"] += 1
        if done:
            passes[str(ev.get("to_track_id"))]["received"] += 1

    physical = _load_physical(run_dir)
    cards: Dict[str, List[Dict[str, Any]]] = {t: [] for t in TEAMS}
    hidden = {"short": 0, "mixed_team": 0, "over_limit": 0}
    for tid, counts in scan["teams"].items():
        team, n_top = counts.most_common(1)[0]
        if team not in TEAMS:
            continue
        grid = scan["grids"].get(tid)
        n_rows = sum(counts.values())
        if grid is None or grid.sum() * scan["sec_per_row"] < MIN_CARD_SEC:
            hidden["short"] += 1
            continue
        if n_top / n_rows < MIN_TEAM_SHARE:
            hidden["mixed_team"] += 1
            continue
        seen = n_rows * scan["sec_per_row"]
        cards[team].append({
            "track_id": tid,
            "seen_sec": round(seen, 1),
            "first_sec": round(float(scan["span"][tid][0]), 1),
            "last_sec": round(float(scan["span"][tid][1]), 1),
            "team_share": round(n_top / n_rows, 3),
            "physical": _physical(physical.get(tid), seen),
            "passes": None if trust["ball"]["status"] == "bad" else
                      {k: passes[tid][k] for k in ("given", "received", "lost")},
            **_heat(grid, dirs[team]),
        })
    for team in TEAMS:
        cards[team].sort(key=lambda c: -c["seen_sec"])
        hidden["over_limit"] += max(0, len(cards[team]) - MAX_CARDS_PER_TEAM)
        cards[team] = cards[team][:MAX_CARDS_PER_TEAM]
    out: Dict[str, Any] = {"status": "ok", "min_seconds": MIN_CARD_SEC, "hidden": hidden,
                           "grid": [GRID_X, GRID_Y], "teams": cards}
    if not any(cards.values()):
        out.update(status="insufficient", reason=(
            f"En az {MIN_CARD_SEC:.0f} saniye izlenen ve takımı net olan oyuncu yok."))
    return {"trust": trust, "player_cards": out}
