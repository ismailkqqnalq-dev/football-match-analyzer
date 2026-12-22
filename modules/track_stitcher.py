"""
track_stitcher.py
=================
Tracker'ın (ByteTrack vb.) koparttığı oyuncu iz parçalarını SONRADAN (offline) birleştirir.

Futbol benzetmesi: oyuncu bir an başka oyuncunun arkasında kalınca tracker ona yeni forma
numarası (track_id) verir. Burada "A izi şurada bitti, 1 sn sonra B izi hemen yanında başladı,
aynı takım" bilgisinden bunların aynı oyuncu olduğuna karar verip B'ye A'nın kimliğini veririz.

Kurallar (hepsi sağlanmalı): aynı takım, aynı sınıf grubu (oyuncu/kaleci), zaman çakışması yok,
boşluk <= max_gap_sec, iki uç arası saha mesafesi <= max_speed_mps*boşluk + margin_m, arada
kalibrasyon sıfırlaması (sahne kesmesi) yok. Saha koordinatı olmayan iz aday olmaz (piksel
yedeği yok -- bilinçli sadelik). Atama birebirdir (Macar algoritması), zincirleme serbesttir.

Sadece pandas/numpy/scipy; GPU gerekmez. Tracker'a ve görünüm/Re-ID'ye dokunmaz.
"""

import json
import os
import sqlite3
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from config import config

SUMMARY_FILENAME = "track_stitch_summary.json"
_BIG_COST = 1e9


def _human_mask(df: pd.DataFrame) -> pd.Series:
    """Birleştirmeye girebilecek satırlar: oyuncu ve kaleci (top ve hakem dışarıda)."""
    return df["class_name"].isin(["player", "goalkeeper"])


def _track_table(df: pd.DataFrame) -> pd.DataFrame:
    """İz başına: kare/zaman aralığı, takım, ilk ve son GEÇERLİ saha konumu."""
    h = df.loc[_human_mask(df)].sort_values(["track_id", "frame_idx"], kind="stable")
    g = h.groupby("track_id", sort=False)
    t = pd.DataFrame({
        "start_frame": g["frame_idx"].min(),
        "end_frame": g["frame_idx"].max(),
        "start_t": g["timestamp_sec"].min(),
        "end_t": g["timestamp_sec"].max(),
    })
    # Takım: izin en sık görülen takım değeri (boşlar sayılmaz)
    team = (
        h.dropna(subset=["team"]).groupby("track_id")["team"]
        .agg(lambda s: s.value_counts().index[0])
    )
    t["team"] = team.reindex(t.index)

    valid = h[h["pitch_x"].notna() & h["pitch_y"].notna() & h["on_pitch"].astype(bool)]
    gv = valid.groupby("track_id", sort=False)
    first = gv.first()[["frame_idx", "timestamp_sec", "pitch_x", "pitch_y"]]
    last = gv.last()[["frame_idx", "timestamp_sec", "pitch_x", "pitch_y"]]
    t = t.join(first.add_prefix("first_"), how="left").join(last.add_prefix("last_"), how="left")
    return t.sort_values(["start_frame"], kind="stable")


def _candidate_links(
    t: pd.DataFrame,
    reset_frames: np.ndarray,
    max_gap_sec: float,
    max_speed_mps: float,
    margin_m: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Geçerli (A -> B) çiftlerini ve maliyetlerini döndürür (t'deki satır indeksleriyle)."""
    ok = t["first_pitch_x"].notna().to_numpy() & t["team"].notna().to_numpy()
    team = t["team"].to_numpy()
    s_frame = t["start_frame"].to_numpy()
    e_frame = t["end_frame"].to_numpy()
    fv_t = t["first_timestamp_sec"].to_numpy(dtype=float)
    fv_f = t["first_frame_idx"].to_numpy(dtype=float)
    fx = t["first_pitch_x"].to_numpy(dtype=float)
    fy = t["first_pitch_y"].to_numpy(dtype=float)
    lv_t = t["last_timestamp_sec"].to_numpy(dtype=float)
    lv_f = t["last_frame_idx"].to_numpy(dtype=float)
    lx = t["last_pitch_x"].to_numpy(dtype=float)
    ly = t["last_pitch_y"].to_numpy(dtype=float)

    # B adayları: ilk geçerli zamana göre sıralı (aralık araması için)
    b_idx_all = np.flatnonzero(ok)
    b_order = b_idx_all[np.argsort(fv_t[b_idx_all], kind="stable")]
    b_times = fv_t[b_order]

    ii, jj, cc = [], [], []
    for i in np.flatnonzero(ok):
        lo = np.searchsorted(b_times, lv_t[i], side="right")
        hi = np.searchsorted(b_times, lv_t[i] + max_gap_sec, side="right")
        if hi <= lo:
            continue
        j = b_order[lo:hi]
        j = j[(j != i) & (team[j] == team[i]) & (s_frame[j] > e_frame[i])]
        if j.size == 0:
            continue
        gap = fv_t[j] - lv_t[i]
        dist = np.hypot(fx[j] - lx[i], fy[j] - ly[i])
        expected = max_speed_mps * gap + margin_m
        keep = (gap > 0) & (dist <= expected)
        if reset_frames.size:
            # A'nın son geçerli karesi ile B'nin ilk geçerli karesi arasında sıfırlama var mı?
            n_reset = (np.searchsorted(reset_frames, fv_f[j], side="right")
                       - np.searchsorted(reset_frames, lv_f[i], side="right"))
            keep &= n_reset == 0
        j, gap, dist, expected = j[keep], gap[keep], dist[keep], expected[keep]
        if j.size == 0:
            continue
        ii.append(np.full(j.size, i))
        jj.append(j)
        cc.append(dist / expected + gap / max_gap_sec)
    if not ii:
        e = np.array([], dtype=int)
        return e, e, np.array([], dtype=float)
    return np.concatenate(ii), np.concatenate(jj), np.concatenate(cc)


def _life_stats(df: pd.DataFrame) -> Dict[str, Any]:
    h = df.loc[_human_mask(df)]
    life = h.groupby("track_id")["timestamp_sec"].agg(lambda s: s.max() - s.min())
    if life.empty:
        return {"tracks": 0, "median_life_sec": 0.0, "mean_life_sec": 0.0, "share_ge_10s": 0.0}
    return {
        "tracks": int(len(life)),
        "median_life_sec": round(float(life.median()), 2),
        "mean_life_sec": round(float(life.mean()), 2),
        "share_ge_10s": round(float((life >= 10).mean()), 4),
    }


def stitch_tracks(
    df: pd.DataFrame,
    max_gap_sec: Optional[float] = None,
    max_speed_mps: Optional[float] = None,
    margin_m: Optional[float] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Takip DataFrame'indeki kopuk oyuncu izlerini birleştirir.

    Dönüş: (track_id'si yeniden eşlenmiş yeni DataFrame, özet sözlüğü).
    Özetteki "links" listesi her bağı verir: {from, to, gap_sec, dist_m}.
    Girdi DataFrame'i değiştirilmez.
    """
    max_gap_sec = float(config.TRACK_STITCH_MAX_GAP_SEC if max_gap_sec is None else max_gap_sec)
    max_speed_mps = float(config.TRACK_STITCH_MAX_SPEED_MPS if max_speed_mps is None else max_speed_mps)
    margin_m = float(config.TRACK_STITCH_MARGIN_M if margin_m is None else margin_m)

    before = _life_stats(df)
    params = {"max_gap_sec": max_gap_sec, "max_speed_mps": max_speed_mps, "margin_m": margin_m}
    if df.empty or before["tracks"] == 0:
        return df.copy(), {"params": params, "links": [], "n_links": 0, "before": before,
                           "after": before, "mapping": {}}

    t = _track_table(df)
    reset_frames = np.array([], dtype=float)
    if "calib_reset" in df.columns:
        reset_frames = np.sort(df.loc[df["calib_reset"].astype(bool), "frame_idx"].unique()).astype(float)

    ii, jj, cc = _candidate_links(t, reset_frames, max_gap_sec, max_speed_mps, margin_m)

    links = []
    parent = {tid: tid for tid in t.index}  # birleşme grubu başkanı (kökler yol sıkıştırmalı)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    if ii.size:
        # Yalnız adayı olan satır/sütunlarla yoğun maliyet matrisi (birebir atama)
        rows, r_inv = np.unique(ii, return_inverse=True)
        cols, c_inv = np.unique(jj, return_inverse=True)
        cost = np.full((rows.size, cols.size), _BIG_COST)
        cost[r_inv, c_inv] = cc
        ri, ci = linear_sum_assignment(cost)
        tids = t.index.to_numpy()
        for r, c in zip(ri, ci):
            if cost[r, c] >= _BIG_COST:
                continue
            a, b = rows[r], cols[c]
            gap = float(t["first_timestamp_sec"].iat[b] - t["last_timestamp_sec"].iat[a])
            dist = float(np.hypot(t["first_pitch_x"].iat[b] - t["last_pitch_x"].iat[a],
                                  t["first_pitch_y"].iat[b] - t["last_pitch_y"].iat[a]))
            links.append({"from": tids[a].item() if hasattr(tids[a], "item") else tids[a],
                          "to": tids[b].item() if hasattr(tids[b], "item") else tids[b],
                          "gap_sec": round(gap, 2), "dist_m": round(dist, 2)})
            parent[find(tids[b])] = find(tids[a])

    # Grup kimliği: grubun EN ESKİ (ilk kareli) izinin id'si
    start = t["start_frame"]
    groups: Dict[Any, Any] = {}
    for tid in t.index:
        root = find(tid)
        best = groups.get(root)
        if best is None or start[tid] < start[best]:
            groups[root] = tid
    mapping = {tid: groups[find(tid)] for tid in t.index if groups[find(tid)] != tid}

    out = df.copy()
    if mapping:
        h = _human_mask(out)
        out.loc[h, "track_id"] = out.loc[h, "track_id"].map(lambda v: mapping.get(v, v))
    after = _life_stats(out)
    summary = {
        "params": params,
        "n_links": len(links),
        "before": before,
        "after": after,
        "links": links,
        "mapping": {str(k): str(v) for k, v in mapping.items()},
    }
    return out, summary


def stitch_export_dir(export_dir: str, **kwargs) -> Optional[Dict[str, Any]]:
    """
    Dışa aktarma klasöründeki tracking_data.csv (ve .db) dosyalarını yerinde günceller ve
    `track_stitch_summary.json` yazar. Veri yoksa None döner.
    Doğrulama çalıştırmalarında önce klasörü kopyalayın; bu fonksiyon dosyaların üzerine yazar.
    """
    csv_path = os.path.join(export_dir, config.EXPORT_CSV_FILENAME)
    sql_path = os.path.join(export_dir, config.EXPORT_SQL_FILENAME)
    table = config.EXPORT_SQL_TABLE_NAME

    if os.path.isfile(csv_path):
        df = pd.read_csv(csv_path)
    elif os.path.isfile(sql_path):
        with sqlite3.connect(sql_path) as conn:
            df = pd.read_sql_query(f'SELECT * FROM "{table}"', conn)
    else:
        return None

    new_df, summary = stitch_tracks(df, **kwargs)

    if os.path.isfile(csv_path):
        new_df.to_csv(csv_path, index=False)
    if os.path.isfile(sql_path) and summary["mapping"]:
        conn = sqlite3.connect(sql_path)
        try:
            with conn:
                # Sınıf koşulu: top/hakem id'leri etkilenmesin diye yalnız oyuncu/kaleci satırları
                conn.executemany(
                    f'UPDATE "{table}" SET track_id = ? WHERE track_id = ? '
                    "AND class_name IN ('player','goalkeeper')",
                    [(str(v), str(k)) for k, v in summary["mapping"].items()],
                )
        finally:
            conn.close()

    with open(os.path.join(export_dir, SUMMARY_FILENAME), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    return summary
