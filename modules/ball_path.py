"""
ball_path.py
============
Topun yolunu KÜRESEL olarak seçer (çok adaylı dinamik programlama) ve takip dosyasındaki top
satırlarını sonradan bununla değiştirir.

Futbol benzetmesi: eski yöntem her karede "en parlak beyaz şey top" der; beyaz kramponu top
sanınca top ışınlanır. Burada her karede birkaç aday tutulur, tüm maç bittikten sonra "hangi
aday dizisi bir topun gerçekten gidebileceği tek yolu oluşturuyor?" sorusu çözülür: kopuk
sıçrayan aday dizisi elenir, tutarlı giden dizi seçilir.

Akış:
1. Ana döngü (`BallCandidateCollector`): kare başına adayları (düşük güven eşiği, en çok ~8) saha
   metresiyle birlikte biriktirir; sonda `ball_candidates.csv` + `ball_candidates_meta.json` yazar.
2. Maç bitince (`apply_ball_path_export_dir`): CSV/DB'deki oyuncu kutularıyla krampon/saha dışı
   kanıtları hesaplanır, `select_ball_path` yolu seçer, top satırları yeniden yazılır
   (`track_stitcher.py` ile aynı "sonradan düzeltme" deseni).

Kanıtlar (hepsi puan; yasak yok): güven, ulaşılabilir süreklilik (saha metresinde, fps'ye göre),
saha dışı (gevşek pay, sürekliliği olan aday elenmez, cezalanır), krampon (oyuncu kutusunun ayak
bölgesi, uzun süre birlikte hareket edince daha çok) ve boşta duran aday bonusu. Sahne kesmesi ve
`calib_reset` yolu böler. Emin olunmayan aralık boş bırakılır; yalnız kısa boşluklar doldurulur.

Sadece numpy/pandas; GPU gerekmez.
"""

import json
import os
import sqlite3
from dataclasses import dataclass, field, fields
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from config import config

CANDIDATES_FILENAME = "ball_candidates.csv"
META_FILENAME = "ball_candidates_meta.json"
SUMMARY_FILENAME = "ball_path_summary.json"
CAND_COLUMNS = ["frame_idx", "x1", "y1", "x2", "y2", "conf", "pitch_x", "pitch_y"]
_PERSON_CLASSES = ("player", "goalkeeper", "referee")
_NEG = -1e18


@dataclass
class BallPathParams:
    """Yol seçimi ağırlıkları. Süre/puan terimleri 25 fps'ye göre verilir, kare başına fps'ye ölçeklenir."""

    tau: float = 0.3              # bu güvenin üstündeki aday puan kazandırır: ln(conf/tau)
    cont_bonus: float = 1.0       # önceki seçime ulaşılabilir aday için süreklilik puanı (25 fps'de adım başına)
    start_penalty: float = 1.0    # her yeni yol parçası için ceza
    excess_cost: float = 0.5      # ulaşılabilir mesafeyi aşan her metre için ceza
    gap_cost: float = 0.1         # atlanan her adım için ceza (25 fps'de)
    max_gap_sec: float = 0.3      # en uzun köprülenen (ve doldurulan) boşluk
    r0_m: float = 1.5             # sabit konum gürültüsü payı (m)
    vmax_mps: float = 45.0        # topun (yere izdüşümüyle) ulaşabileceği en büyük hız (m/sn)
    px_per_m: float = 15.0        # kalibrasyonsuz karelerde piksel -> metre yaklaşığı
    off_margin_m: float = 3.0     # saha çizgisinin bu kadar ötesine kadar ceza yok
    off_pen_per_m: float = 0.15   # payı aşan her metre için ceza
    off_pen_cap: float = 3.0      # saha dışı cezasının tavanı (sürekliliği olan aday yine seçilebilir)
    foot_pen: float = 0.6         # oyuncu ayak bölgesindeki aday cezası
    foot_long_pen: float = 0.8    # ek: aynı oyuncuyla uzun süre birlikte hareket ediyorsa
    foot_run0_sec: float = 1.5    # bu süreden sonra "uzun birlikte hareket" cezası artmaya başlar
    foot_run_span_sec: float = 3.0  # ek cezanın tavana ulaştığı süre
    body_pen: float = 0.8         # oyuncu gövdesinin içindeki aday cezası (forma/şort)
    free_bonus: float = 0.3       # hiçbir oyuncu kutusuna girmeyen (boşta/uçan) aday bonusu
    static_pen: float = 1.5       # saha üzerinde uzun süre aynı yerde duran aday cezası (penaltı noktası, yedek top, ağdaki kutu)
    static_run0_sec: float = 1.0  # bu süreden sonra "duran nesne" cezası artmaya başlar
    static_span_sec: float = 3.0  # ceza tavanına ulaşma süresi
    static_cell_m: float = 1.0    # "aynı yer" hücre boyutu (m)
    foot_zone_frac: float = 0.25  # kutunun alt bu oranı ayak bölgesi
    foot_zone_pad: float = 0.3    # ayak bölgesinin yanlara/aşağı taşma payı (kutu genişliği oranı)
    min_keep_conf: float = 0.0    # bunun altındaki seçilmiş adaylar yazılmaz
    air_ball: bool = False        # havadaki top: yere izdüşümü anlamsız olan adayda süreklilik pikselden, saha dışı cezası yok
    no_pitch_guard: bool = False  # saha metresi olmayan aday da denetlensin: ufuk üstü düşük güvenli ışık saha dışı, duran yedek top (pikselde) duran nesne sayılır

    @classmethod
    def from_config(cls) -> "BallPathParams":
        kw = {}
        for f in fields(cls):
            key = "BALL_PATH_" + f.name.upper()
            if hasattr(config, key):
                kw[f.name] = getattr(config, key)
        return cls(**kw)


# ----------------------------------------------------------------------
# Ana döngüde aday toplama
# ----------------------------------------------------------------------
class BallCandidateCollector:
    """Kare başına top adaylarını (piksel kutusu + saha metresi) biriktirir ve diske yazar."""

    def __init__(self, fps: float):
        self.fps = float(fps)
        self._rows: List[Tuple] = []
        self.break_frames: List[int] = []
        self.n_frames = 0

    def add_frame(self, frame_idx: int, candidates: Sequence[Dict], is_break: bool = False) -> None:
        """`candidates`: {"bbox", "confidence", "pitch_x", "pitch_y"} sözlükleri (saha alanları boş olabilir)."""
        self.n_frames += 1
        if is_break:
            self.break_frames.append(int(frame_idx))
        for c in candidates:
            x1, y1, x2, y2 = (float(v) for v in c["bbox"])
            self._rows.append((
                int(frame_idx), x1, y1, x2, y2, float(c["confidence"]),
                np.nan if c.get("pitch_x") is None else float(c["pitch_x"]),
                np.nan if c.get("pitch_y") is None else float(c["pitch_y"]),
            ))

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self._rows, columns=CAND_COLUMNS)

    def save(self, export_dir: str) -> str:
        path = os.path.join(export_dir, CANDIDATES_FILENAME)
        self.to_frame().round(3).to_csv(path, index=False)
        with open(os.path.join(export_dir, META_FILENAME), "w", encoding="utf-8") as fh:
            json.dump({"fps": self.fps, "n_frames": self.n_frames,
                       "break_frames": sorted(set(self.break_frames))}, fh)
        return path


# ----------------------------------------------------------------------
# Kanıtlar: oyuncu kutularına göre krampon / gövde / boşta
# ----------------------------------------------------------------------
def person_evidence(cands: pd.DataFrame, persons: pd.DataFrame, fps: float,
                    p: BallPathParams) -> pd.DataFrame:
    """Her adaya `zone` (0 boşta, 1 ayak, 2 gövde), `foot_track` ve `foot_run_sec` sütunları ekler.

    persons: frame_idx, track_id, bbox_x1..bbox_y2 sütunlu oyuncu/kaleci/hakem satırları.
    Ayak bölgesi: kutunun alt `foot_zone_frac` oranı (yanlara/aşağı `foot_zone_pad` payla).
    `foot_run_sec`: aynı oyuncunun ayak bölgesinde (kesintisiz, <=0,2 sn boşluklu) aday görülen süre.
    """
    out = cands.copy()
    n = len(out)
    zone = np.zeros(n, dtype=np.int8)
    ftrack = np.full(n, -1, dtype=np.int64)
    if n and len(persons):
        tid_codes, tid_index = pd.factorize(persons["track_id"].astype(str))
        pf = persons["frame_idx"].to_numpy()
        order = np.argsort(pf, kind="stable")
        pf_sorted = pf[order]
        box = persons[["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]].to_numpy(dtype=float)[order]
        codes = tid_codes[order]
        cf = out["frame_idx"].to_numpy()
        cx = ((out["x1"] + out["x2"]) / 2).to_numpy()
        cy = ((out["y1"] + out["y2"]) / 2).to_numpy()
        lo = np.searchsorted(pf_sorted, cf, side="left")
        hi = np.searchsorted(pf_sorted, cf, side="right")
        for i in range(n):
            if hi[i] == lo[i]:
                continue
            b = box[lo[i]:hi[i]]
            w = b[:, 2] - b[:, 0]
            h = b[:, 3] - b[:, 1]
            fy0 = b[:, 3] - p.foot_zone_frac * h
            in_foot = ((cx[i] >= b[:, 0] - p.foot_zone_pad * w) & (cx[i] <= b[:, 2] + p.foot_zone_pad * w)
                       & (cy[i] >= fy0) & (cy[i] <= b[:, 3] + p.foot_zone_pad * w))
            in_body = ((cx[i] >= b[:, 0]) & (cx[i] <= b[:, 2]) & (cy[i] >= b[:, 1]) & (cy[i] < fy0))
            if in_foot.any():
                zone[i] = 1
                k = np.flatnonzero(in_foot)
                near = k[np.argmin(np.hypot(cx[i] - (b[k, 0] + b[k, 2]) / 2, cy[i] - b[k, 3]))]
                ftrack[i] = codes[lo[i] + near]
            elif in_body.any():
                zone[i] = 2
    out["zone"] = zone
    out["foot_track"] = ftrack
    out["foot_run_sec"] = _foot_runs(out, fps)
    return out


def _foot_runs(c: pd.DataFrame, fps: float, gap_sec: float = 0.2) -> np.ndarray:
    """Her ayak bölgesi adayı için, aynı oyuncuyla birlikte süren kesintisiz serinin uzunluğu (sn)."""
    run = np.zeros(len(c))
    m = (c["foot_track"] >= 0).to_numpy()
    if not m.any() or fps <= 0:
        return run
    sub = c.loc[m, ["frame_idx", "foot_track"]].copy()
    sub["pos"] = np.flatnonzero(m)
    sub = sub.sort_values(["foot_track", "frame_idx"], kind="stable")
    f = sub["frame_idx"].to_numpy()
    t = sub["foot_track"].to_numpy()
    new = np.r_[True, (t[1:] != t[:-1]) | ((f[1:] - f[:-1]) > gap_sec * fps)]
    rid = np.cumsum(new) - 1
    first = np.minimum.reduceat(f, np.flatnonzero(new))
    last = np.maximum.reduceat(f, np.flatnonzero(new))
    run[sub["pos"].to_numpy()] = ((last - first) / fps)[rid]
    return run


def static_runs(c: pd.DataFrame, fps: float, cell_m: float, gap_sec: float = 1.0) -> np.ndarray:
    """Her aday için, saha üzerinde aynı hücrede kesintisiz (<=gap_sec boşluklu) aday görülen süre (sn; duran nesne seyrek tespit edilse de sayılsın diye boşluk payı 1 sn).

    Hareketli top bir hücrede kısa kalır; penaltı noktası, yedek top, ağdaki kutu gibi duran nesneler uzun.
    İki kaydırmalı ızgaranın büyüğü alınır (hücre sınırı titreşimi için). Saha konumu yoksa 0.
    """
    run = np.zeros(len(c))
    ok = ~np.isnan(c["pitch_x"].to_numpy(dtype=float)) & ~np.isnan(c["pitch_y"].to_numpy(dtype=float))
    if not ok.any() or fps <= 0:
        return run
    f_all = c["frame_idx"].to_numpy()
    px = c["pitch_x"].to_numpy(dtype=float)
    py = c["pitch_y"].to_numpy(dtype=float)
    for off in (0.0, 0.5):
        gx = np.floor(np.where(ok, px, 0) / cell_m + off).astype(np.int64)
        gy = np.floor(np.where(ok, py, 0) / cell_m + off).astype(np.int64)
        key = gx * 100003 + gy
        pos = np.flatnonzero(ok)
        order = pos[np.lexsort((f_all[pos], key[pos]))]
        k, f = key[order], f_all[order]
        new = np.r_[True, (k[1:] != k[:-1]) | ((f[1:] - f[:-1]) > gap_sec * fps)]
        starts = np.flatnonzero(new)
        rid = np.cumsum(new) - 1
        dur = (np.maximum.reduceat(f, starts) - np.minimum.reduceat(f, starts)) / fps
        run[order] = np.maximum(run[order], dur[rid])
    return run


def static_factor(c: pd.DataFrame, fps: float, p: BallPathParams) -> np.ndarray:
    """0..1: adayın "duran nesne" olma derecesi (süre `static_run0_sec`'ten sonra artar)."""
    sr = static_runs(c, fps, p.static_cell_m)
    if p.no_pitch_guard:
        nan = c["pitch_x"].isna().to_numpy()
        d = c[nan]
        d = d.assign(pitch_x=(d["x1"] + d["x2"]) / 2 / p.px_per_m, pitch_y=(d["y1"] + d["y2"]) / 2 / p.px_per_m)
        sr[nan] = static_runs(d, fps, p.static_cell_m)
    return np.clip((sr - p.static_run0_sec) / max(p.static_span_sec, 1e-6), 0.0, 1.0)


def _reach_m(gap_sec, p: BallPathParams):
    """Topun `gap_sec` saniyede gidebileceği en uzun mesafe (m)."""
    return p.r0_m + p.vmax_mps * gap_sec


def airborne_mask(c: pd.DataFrame, fps: float, p: BallPathParams, break_frames: Iterable[int] = ()) -> np.ndarray:
    """True: aday görüntüde yakın bir komşuyla sürüyor ama yere izdüşümü topun hızını aşıyor; yani yerde olamaz.

    Yerdeki yedek top, bayrak, yan sahadaki top yere izdüşümde yavaş kalır ve işaretlenmez. Komşu, `max_gap_sec`
    içinde, aynı kırılma aralığında ve güveni `tau` üstünde olmalıdır (gürültü adayları kanıt sayılmaz).
    """
    out = np.zeros(len(c), dtype=bool)
    xy = c[["pitch_x", "pitch_y"]].to_numpy(dtype=float)
    idx = np.flatnonzero((c["conf"].to_numpy(dtype=float) >= p.tau) & ~np.isnan(xy).any(axis=1))
    idx = idx[np.argsort(c["frame_idx"].to_numpy()[idx], kind="stable")]
    f = c["frame_idx"].to_numpy()[idx]
    seg = np.searchsorted(np.array(sorted(set(break_frames)), dtype=np.int64), f, side="right")
    xy = xy[idx]
    q = ((c[["x1", "y1"]].to_numpy(dtype=float) + c[["x2", "y2"]].to_numpy(dtype=float)) / 2)[idx]
    max_gap = max(1, int(round(p.max_gap_sec * fps)))
    for i in range(len(idx)):
        j = np.arange(np.searchsorted(f, f[i], side="right"), np.searchsorted(f, f[i] + max_gap, side="right"))
        j = j[seg[j] == seg[i]]
        reach = _reach_m((f[j] - f[i]) / fps, p)
        hit = j[(np.hypot(*(q[j] - q[i]).T) / p.px_per_m <= reach) & (np.hypot(*(xy[j] - xy[i]).T) > reach)]
        if len(hit):
            out[idx[i]] = True
            out[idx[hit]] = True
    return out


def emission_scores(c: pd.DataFrame, fps: float, p: BallPathParams) -> np.ndarray:
    """Adayın kendi başına puanı (süreklilikten bağımsız)."""
    s = 25.0 / fps
    e = np.log(np.maximum(c["conf"].to_numpy(dtype=float), 1e-6) / p.tau) * s
    px = c["pitch_x"].to_numpy(dtype=float)
    py = c["pitch_y"].to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        ex = np.maximum(0.0, np.maximum(-px, px - config.PITCH_LENGTH_M) - p.off_margin_m)
        ey = np.maximum(0.0, np.maximum(-py, py - config.PITCH_WIDTH_M) - p.off_margin_m)
    excess = np.nan_to_num(np.hypot(ex, ey))
    if "airborne" in c.columns:
        excess = np.where(c["airborne"].to_numpy(dtype=bool), 0.0, excess)
    e = e - np.minimum(p.off_pen_per_m * excess, p.off_pen_cap) * s
    if p.no_pitch_guard:  # kare kalibre (başka adayın metresi var) ama bu adayın yok: ufuk çizgisinin üstünde
        calibrated = c.groupby("frame_idx")["pitch_x"].transform("count").to_numpy() > 0
        e = e - np.where(np.isnan(px) & calibrated & (c["conf"].to_numpy(dtype=float) < p.tau), p.off_pen_cap, 0.0) * s
    if p.static_pen > 0:
        e = e - p.static_pen * static_factor(c, fps, p) * s
    if "zone" in c.columns:
        zone = c["zone"].to_numpy()
        run = c["foot_run_sec"].to_numpy(dtype=float)
        long_f = np.clip((run - p.foot_run0_sec) / max(p.foot_run_span_sec, 1e-6), 0.0, 1.0)
        e = e - np.where(zone == 1, p.foot_pen + p.foot_long_pen * long_f, 0.0) * s
        e = e - np.where(zone == 2, p.body_pen, 0.0) * s
        e = e + np.where(zone == 0, p.free_bonus, 0.0) * s
    return e


# ----------------------------------------------------------------------
# Küresel yol seçimi
# ----------------------------------------------------------------------
def select_ball_path(
    cands: pd.DataFrame,
    fps: float,
    break_frames: Iterable[int] = (),
    persons: Optional[pd.DataFrame] = None,
    params: Optional[BallPathParams] = None,
) -> pd.DataFrame:
    """Aday tablosundan (CAND_COLUMNS) tek bir top yolu seçer; seçilen adayların satırlarını döndürür.

    break_frames: o karede yol bölünür (sahne kesmesi, calib_reset); (önceki seçim, bu kare] aralığına
    düşen kırılma bağı keser.
    """
    p = params or BallPathParams.from_config()
    if cands.empty:
        return cands.iloc[0:0].copy()
    c = cands.sort_values(["frame_idx"], kind="stable").reset_index(drop=True)
    if persons is not None and len(persons):
        c = person_evidence(c, persons, fps, p)
    if p.air_ball:
        c["airborne"] = airborne_mask(c, fps, p, break_frames)
    e_all = emission_scores(c, fps, p)
    # Duran nesne zinciri süreklilik bonusu da kazanmasın (aksi halde sabit nesne her karede "tutarlı" sayılır)
    cont_w = 1.0 - (static_factor(c, fps, p) if p.static_pen > 0 else 0.0)
    s = 25.0 / fps
    max_gap = max(1, int(round(p.max_gap_sec * fps)))
    brk = np.array(sorted(set(int(b) for b in break_frames)), dtype=np.int64)

    fr = c["frame_idx"].to_numpy(dtype=np.int64)
    ufr, start = np.unique(fr, return_index=True)
    ends = np.r_[start[1:], len(c)]
    T = len(ufr)
    P = c[["pitch_x", "pitch_y"]].to_numpy(dtype=float)
    Q = ((c[["x1", "y1"]].to_numpy(dtype=float) + c[["x2", "y2"]].to_numpy(dtype=float)) / 2)
    V = ~np.isnan(P).any(axis=1)
    air = c["airborne"].to_numpy(dtype=bool) if p.air_ball else np.zeros(len(c), dtype=bool)

    f_val: List[np.ndarray] = [None] * T
    back: List[np.ndarray] = [None] * T   # (n, 2): önceki grup, önceki aday (-1 = yol başlangıcı, -2 = bu yoldan önce)
    best_val, best_ptr = 0.0, (-1, -1)
    pref_val = np.zeros(T)                 # grup t'ye kadar (dahil) en iyi yol değeri
    pref_ptr: List[Tuple[int, int]] = [(-1, -1)] * T
    lo_ptr = 0
    for t in range(T):
        a, b = start[t], ends[t]
        n = b - a
        e = e_all[a:b]
        # kırılma sonrası önceki gruplara bağlanılamaz
        last_brk = brk[np.searchsorted(brk, ufr[t], side="right") - 1] if len(brk) and brk[0] <= ufr[t] else None
        # Yeni yol parçası, önceki parçadan en az max_gap kare (ya da bir kırılma) sonra başlayabilir:
        # daha yakın "atlama" ulaşılabilirlik denetiminden kaçar (ışınlanma), bunun yerine boşluk bırakılır.
        i0 = int(np.searchsorted(ufr, ufr[t] - max_gap - 1, side="right")) - 1
        if last_brk is not None:
            i0 = max(i0, int(np.searchsorted(ufr, last_brk, side="left")) - 1)
        s_val, s_ptr = (pref_val[i0], pref_ptr[i0]) if i0 >= 0 else (0.0, (-1, -1))
        val = e - p.start_penalty + s_val
        bk = np.tile(np.array(s_ptr, dtype=np.int64), (n, 1))
        while lo_ptr < t and ufr[t] - ufr[lo_ptr] > max_gap:
            lo_ptr += 1
        for tp in range(t - 1, lo_ptr - 1, -1):
            if last_brk is not None and ufr[tp] < last_brk:
                break
            dt = int(ufr[t] - ufr[tp])
            g = dt / fps
            pa, pb = start[tp], ends[tp]
            both = V[pa:pb, None] & V[a:b][None, :]
            dm = np.hypot(P[a:b, 0][None, :] - P[pa:pb, 0][:, None], P[a:b, 1][None, :] - P[pa:pb, 1][:, None])
            dpx = np.hypot(Q[a:b, 0][None, :] - Q[pa:pb, 0][:, None], Q[a:b, 1][None, :] - Q[pa:pb, 1][:, None]) / p.px_per_m
            both &= ~(air[pa:pb, None] & air[a:b][None, :])  # ikisi de havadaysa metre anlamsız: piksele bak
            d = np.where(both, dm, dpx)
            reach = _reach_m(g, p)
            excess = np.maximum(0.0, d - reach)
            sc = (f_val[tp][:, None] + np.where(excess == 0, p.cont_bonus * s * cont_w[a:b][None, :], 0.0)
                  - p.excess_cost * excess - p.gap_cost * s * (dt - 1))
            ib = sc.argmax(axis=0)
            v = sc[ib, np.arange(n)] + e
            better = v > val
            if better.any():
                val = np.where(better, v, val)
                for j in np.flatnonzero(better):
                    bk[j] = (tp, int(ib[j]))
        f_val[t] = val
        back[t] = bk
        if val.max() > best_val:
            best_val, best_ptr = float(val.max()), (t, int(val.argmax()))
        pref_val[t], pref_ptr[t] = best_val, best_ptr
    chosen: List[int] = []
    t, j = best_ptr
    while t >= 0:
        chosen.append(int(start[t] + j))
        t, j = back[t][j]
    chosen.reverse()
    out = c.iloc[chosen].copy()
    if p.min_keep_conf > 0:
        out = out[out["conf"] >= p.min_keep_conf]
    return out.reset_index(drop=True)


def path_to_rows(chosen: pd.DataFrame, fps: float, break_frames: Iterable[int] = (),
                 reset_frames: Iterable[int] = (), max_gap_sec: Optional[float] = None) -> pd.DataFrame:
    """Seçilen adaylardan DataExporter.COLUMNS biçiminde top satırları üretir.

    Aradaki <= `max_gap_sec` boşluklar doğrusal doldurulur (is_predicted=True, güven boş);
    daha uzun boşluklar ve kırılma noktaları boş kalır (top uydurulmaz).
    """
    gap_frames = max(1, int(round((BallPathParams().max_gap_sec if max_gap_sec is None else max_gap_sec) * fps)))
    brk = np.array(sorted(set(int(b) for b in break_frames)), dtype=np.int64)
    reset = set(int(r) for r in reset_frames)
    L, W = float(config.PITCH_LENGTH_M), float(config.PITCH_WIDTH_M)
    margin = float(getattr(config, "PITCH_ON_PITCH_MARGIN_M", 1.0))
    recs: List[Dict[str, Any]] = []

    def _rec(f, bb, conf, pred, px, py):
        fx, fy = (bb[0] + bb[2]) / 2.0, bb[3]
        has = px is not None and not (isinstance(px, float) and np.isnan(px))
        return {
            "frame_idx": int(f), "timestamp_sec": round(f / fps, 3) if fps else None,
            "track_id": "ball", "class_name": config.BALL_CLASS_NAME, "team": None,
            "confidence": conf, "is_predicted": pred,
            "bbox_x1": round(bb[0], 1), "bbox_y1": round(bb[1], 1),
            "bbox_x2": round(bb[2], 1), "bbox_y2": round(bb[3], 1),
            "pixel_x": round(fx, 1), "pixel_y": round(fy, 1),
            "pitch_x": round(px, 2) if has else None, "pitch_y": round(py, 2) if has else None,
            "on_pitch": bool(-margin <= px <= L + margin and -margin <= py <= W + margin) if has else None,
            "calib_reset": int(f) in reset,
        }

    rows = list(chosen[["frame_idx", "x1", "y1", "x2", "y2", "conf", "pitch_x", "pitch_y"]].itertuples(index=False))
    prev = None
    for r in rows:
        f = int(r.frame_idx)
        if prev is not None:
            f0 = int(prev.frame_idx)
            dt = f - f0
            cut = len(brk) and (np.searchsorted(brk, f, side="right") - np.searchsorted(brk, f0, side="right")) > 0
            if 1 < dt <= gap_frames and not cut:
                has = not (np.isnan(prev.pitch_x) or np.isnan(r.pitch_x))
                for k in range(f0 + 1, f):
                    w = (k - f0) / dt
                    bb = [prev[i] + w * (r[i] - prev[i]) for i in (1, 2, 3, 4)]
                    px = prev.pitch_x + w * (r.pitch_x - prev.pitch_x) if has else None
                    py = prev.pitch_y + w * (r.pitch_y - prev.pitch_y) if has else None
                    recs.append(_rec(k, bb, None, True, px, py))
        recs.append(_rec(f, [r.x1, r.y1, r.x2, r.y2], float(r.conf), False,
                         None if np.isnan(r.pitch_x) else float(r.pitch_x),
                         None if np.isnan(r.pitch_y) else float(r.pitch_y)))
        prev = r
    return pd.DataFrame(recs)


# ----------------------------------------------------------------------
# Dışa aktarma klasörü üzerinde sonradan düzeltme
# ----------------------------------------------------------------------
def _load_tracking(export_dir: str) -> Tuple[pd.DataFrame, str]:
    csv_path = os.path.join(export_dir, config.EXPORT_CSV_FILENAME)
    sql_path = os.path.join(export_dir, config.EXPORT_SQL_FILENAME)
    if os.path.isfile(csv_path):
        return pd.read_csv(csv_path), "csv"
    with sqlite3.connect(sql_path) as conn:
        return pd.read_sql_query(f'SELECT * FROM "{config.EXPORT_SQL_TABLE_NAME}"', conn), "sql"


def apply_ball_path_export_dir(export_dir: str, params: Optional[BallPathParams] = None) -> Optional[Dict[str, Any]]:
    """`ball_candidates.csv` adaylarından yolu seçip CSV/DB'deki top satırlarını yerinde değiştirir.

    Aday dosyası veya takip verisi yoksa None. Doğrulamada önce klasörü kopyalayın.
    """
    cand_path = os.path.join(export_dir, CANDIDATES_FILENAME)
    meta_path = os.path.join(export_dir, META_FILENAME)
    csv_path = os.path.join(export_dir, config.EXPORT_CSV_FILENAME)
    sql_path = os.path.join(export_dir, config.EXPORT_SQL_FILENAME)
    if not os.path.isfile(cand_path) or not (os.path.isfile(csv_path) or os.path.isfile(sql_path)):
        return None
    meta = json.load(open(meta_path, encoding="utf-8")) if os.path.isfile(meta_path) else {}
    cands = pd.read_csv(cand_path)
    df, _ = _load_tracking(export_dir)
    fps = float(meta.get("fps") or 0.0)
    if fps <= 0:
        ts = df.dropna(subset=["timestamp_sec"])
        ts = ts[ts["timestamp_sec"] > 0]
        fps = float(ts["frame_idx"].iloc[0] / ts["timestamp_sec"].iloc[0]) if len(ts) else 25.0

    reset_frames = np.sort(df.loc[df["calib_reset"].astype(bool), "frame_idx"].unique()) if "calib_reset" in df else []
    break_frames = sorted(set(int(b) for b in meta.get("break_frames", [])) | set(int(r) for r in reset_frames))
    persons = df[df["class_name"].isin(_PERSON_CLASSES)]
    persons = persons[["frame_idx", "track_id", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]]

    params = params or BallPathParams.from_config()
    chosen = select_ball_path(cands, fps, break_frames, persons, params)
    rows = path_to_rows(chosen, fps, break_frames, reset_frames, params.max_gap_sec)

    old_ball = df[df["class_name"] == config.BALL_CLASS_NAME]
    rest = df[df["class_name"] != config.BALL_CLASS_NAME]
    summary = {
        "n_candidates": int(len(cands)),
        "frames_with_candidates": int(cands["frame_idx"].nunique()),
        "n_selected": int(len(chosen)),
        "n_interpolated": int(rows["is_predicted"].sum()) if len(rows) else 0,
        "old_ball_rows": int(len(old_ball)),
        "new_ball_rows": int(len(rows)),
        "params": {f.name: getattr(params, f.name) for f in fields(BallPathParams)},
    }

    if os.path.isfile(csv_path):
        merged = pd.concat([rest, rows], ignore_index=True) if len(rows) else rest
        merged = merged.assign(_k=merged["track_id"].astype(str))
        merged = merged.sort_values(["frame_idx", "_k"], kind="stable").drop(columns="_k")
        merged.to_csv(csv_path, index=False)
    if os.path.isfile(sql_path):
        conn = sqlite3.connect(sql_path)
        try:
            with conn:
                conn.execute(f'DELETE FROM "{config.EXPORT_SQL_TABLE_NAME}" WHERE class_name = ?',
                             (config.BALL_CLASS_NAME,))
                if len(rows):
                    from modules.data_exporter import DataExporter

                    cols = ",".join(DataExporter.COLUMNS)
                    ph = ",".join(["?"] * len(DataExporter.COLUMNS))
                    conn.executemany(
                        f'INSERT INTO "{config.EXPORT_SQL_TABLE_NAME}" ({cols}) VALUES ({ph})',
                        [DataExporter._to_sqlite_row(r) for r in rows.to_dict("records")],
                    )
        finally:
            conn.close()
    with open(os.path.join(export_dir, SUMMARY_FILENAME), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    return summary
