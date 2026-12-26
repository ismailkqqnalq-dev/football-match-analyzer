"""
ptz_pitch.py
============
Sabit yerde duran, yalnız dönen ve yakınlaştıran tribün kamerası için saha konumunu maç bitince
baştan hesaplar (`config.PITCH_FIXED_CAMERA_ENABLED`, varsayılan KAPALI).

Futbol benzetmesi: canlı yöntem her anda "şu karede gördüğüm çizgilere göre neredeyim?" diye sorar.
Burada ise kameranın tribündeki yeri çekim boyunca TEK nokta kabul edilir; her karede yalnız
başını nereye çevirdiği (3 açı) ve ne kadar yakınlaştırdığı (odak) aranır. Komşu kareler birbirinden
kopamaz (yumuşaklık), bu yüzden az çizgi görünen karede de konum ayakta kalır.

Uzlaşmayan veya az noktalı çekimde yedek: kare başı homografilerin 4 çapa noktasında zaman
ortancası; o da güvenilmezse kare boş bırakılır.

Tüm hesap "genişliği 1920 olan" bir görüntüde yapılır (başka çözünürlük ölçeklenir; piksel eşikleri
böylece değişmez).
"""

import json
import math
import os
import sqlite3
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from config import config
from modules.ball_path import CANDIDATES_FILENAME, META_FILENAME
from modules.rfdetr_pitch_calibrator import (
    RFDETRPitchCalibrator,
    load_rfdetr_keypoints_json,
    template_world_meters,
)

SUMMARY_FILENAME = "ptz_pitch_summary.json"
CANON_WIDTH = 1920.0                       # hesap görüntüsünün genişliği
CX, CY = 960.0, 540.0                      # hesap görüntüsünde ana nokta (dikeyde kaydırılarak)
NODE_CONF = 0.5                            # nokta güven eşiği
F_SCALE = 10.0                             # dayanıklı kayıp ölçeği (px)
INLIER_PX = 20.0                           # karenin noktası "uydu" sayılma sınırı
SHARE_PX, SHARE_MIN = 15.0, 0.6            # çekim uzlaşması: 6+ noktalı karelerin payı
MIN_FRAMES_6PT, MIN_FRAMES_6PT_DENSE = 6, 10  # adım > 2 / adım <= 2
SMOOTH_SIGMA = 0.5                         # yumuşaklık (px, (1/15 sn)^2 başına)
FALLBACK_WINDOW_SEC = 0.5
FALLBACK_MAX_DEV_M = 3.0
ANCHORS = np.array([(480, 540), (1440, 540), (200, 1000), (1720, 1000)], float)  # 1920x1080'e göre
SEED_CHUNK = 2000                          # tek seferde tohumlanan kare (bellek sınırı)
CSV_CHUNK = 200_000
_WORLD = {s: template_world_meters(s) for s in "LR"}

Obs = Tuple[np.ndarray, np.ndarray]        # (nokta kimlikleri, piksel (n, 2))
Shot = Tuple[int, int]                     # [a, b) işlenen kare aralığı


# ----------------------------------------------------------------------
# Kamera modeli: P = (kare, [rodrigues 3, log odak]), C = kamera merkezi (m), k1 = radyal bükülme
# ----------------------------------------------------------------------
def _rodrigues(r: np.ndarray) -> np.ndarray:
    th = np.maximum(np.linalg.norm(r, axis=1), 1e-12)
    k = r / th[:, None]
    K = np.zeros((len(r), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    K[:, 1, 0], K[:, 2, 0], K[:, 2, 1] = k[:, 2], -k[:, 1], k[:, 0]
    s, c = np.sin(th)[:, None, None], np.cos(th)[:, None, None]
    return np.eye(3) + s * K + (1 - c) * K @ K


def _resid(P, fi, W, uv, C, k1):
    """Gözlem başına kare indeksi fi, dünya W (n, 2), piksel uv (n, 2) -> (n, 2) artık."""
    R = _rodrigues(P[:, :3])[fi]
    f = np.exp(np.clip(P[fi, 3], 4, 11))
    X = np.c_[W, np.zeros(len(W))] - C
    c = np.einsum("nij,nj->ni", R, X)
    z = np.maximum(c[:, 2], 1.0)
    x, y = c[:, 0] / z, c[:, 1] / z
    if k1:
        r2 = x * x + y * y
        if k1 < 0:
            r2 = np.minimum(r2, -1 / (3 * k1))
        x, y = x * (1 + k1 * r2), y * (1 + k1 * r2)
    r = np.c_[f * x + CX, f * y + CY] - uv
    bad = c[:, 2] < 1.0
    r[bad] += (1e3 + 100 * (1.0 - c[bad, 2]))[:, None]
    return r


def _weight(r):
    return 1 / np.sqrt(1 + (r / F_SCALE) ** 2)


def _rho(r):
    return 2 * F_SCALE ** 2 * (np.sqrt(1 + (r / F_SCALE) ** 2) - 1)


def _jac(P, fi, W, uv, C, k1):
    r0 = _resid(P, fi, W, uv, C, k1)
    J = np.empty((len(fi), 2, 4))
    for j in range(4):
        Q = P.copy()
        Q[:, j] += 1e-6
        J[:, :, j] = (_resid(Q, fi, W, uv, C, k1) - r0) / 1e-6
    return r0, J


def _fit_independent(P, fi, W, uv, C, k1, iters=25):
    """Her kare ayrı, toplu Levenberg-Marquardt."""
    n = len(P)
    lam = np.full(n, 1e-2)

    def total(Q):
        return np.bincount(fi, _rho(_resid(Q, fi, W, uv, C, k1)).sum(1), n)

    cost = total(P)
    for _ in range(iters):
        r, J = _jac(P, fi, W, uv, C, k1)
        w = _weight(r)
        A = np.zeros((n, 4, 4))
        g = np.zeros((n, 4))
        np.add.at(A, fi, np.einsum("nki,nk,nkj->nij", J, w, J))
        np.add.at(g, fi, np.einsum("nki,nk,nk->ni", J, w, r))
        D = np.einsum("nii->ni", A)
        A[:, range(4), range(4)] += lam[:, None] * D + 1e-3
        Q = P - np.linalg.solve(A, g[..., None])[..., 0]
        c2 = total(Q)
        ok = c2 < cost
        P = np.where(ok[:, None], Q, P)
        cost = np.where(ok, c2, cost)
        lam = np.where(ok, lam / 4, lam * 8).clip(1e-6, 1e8)
    return P, cost


def _look_at(C, target):
    z = target - C
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1.0], z)
    x /= np.linalg.norm(x)
    return cv2.Rodrigues(np.vstack([x, np.cross(z, x), z]))[0].ravel()


def _seed(obs: List[Obs], C, k1):
    """Kare başına bağımsız oturtma (aday yön/odak taraması + LM, iki yarı saha) -> (P, side, medyan artık)."""
    cand = np.array([np.r_[_look_at(C, np.array([x, y, 0.0])), np.log(f)]
                     for x in np.arange(0, 106, 15) for y in (8, 30, 52)
                     for f in (1100, 1700, 2600, 4000, 6000, 9000)])
    K = 4
    out_P, out_side, out_med = [], [], []
    for start in range(0, len(obs), SEED_CHUNK):  # kareler birbirinden bağımsız: parça parça aynı sonuç
        part = obs[start:start + SEED_CHUNK]
        n = len(part)
        counts = [len(o[0]) for o in part]
        ids = np.concatenate([o[0] for o in part])
        uv = np.concatenate([o[1] for o in part])
        fr = np.repeat(np.arange(n), counts)
        best_P, best_c = [], []
        for s in "LR":
            W = _WORLD[s][ids]
            cc = np.empty((len(cand), n))
            for i, p in enumerate(cand):
                r = _resid(p[None], np.zeros(len(fr), int), W, uv, C, k1)
                cc[i] = np.bincount(fr, _rho(r).sum(1), n)
            top = np.argsort(cc, axis=0)[:K]
            P0 = cand[top].transpose(1, 0, 2).reshape(n * K, 4)
            fik = (fr[:, None] * K + np.arange(K)).ravel()
            P, cost = _fit_independent(P0, fik, np.repeat(W, K, 0), np.repeat(uv, K, 0), C, k1)
            cost = cost.reshape(n, K)
            j = cost.argmin(1)
            best_P.append(P.reshape(n, K, 4)[np.arange(n), j])
            best_c.append(cost[np.arange(n), j])
        side = np.where(best_c[0] <= best_c[1], "L", "R")
        P = np.where((side == "L")[:, None], best_P[0], best_P[1])
        W = np.concatenate([_WORLD[side[i]][part[i][0]] for i in range(n)])
        e = np.linalg.norm(_resid(P, fr, W, uv, C, k1), axis=1)
        out_P.append(P)
        out_side.append(side)
        out_med.extend(np.median(x) for x in np.split(e, np.cumsum(counts)[:-1]))
    return np.concatenate(out_P), np.concatenate(out_side), np.array(out_med)


def _fit_shared(obs, sides, P, C, k1, fit_k1, iters=30):
    """C (ve istenirse k1) ile kare parametreleri birlikte."""
    n = len(obs)
    ids = np.concatenate([o[0] for o in obs])
    uv = np.concatenate([o[1] for o in obs])
    fi = np.repeat(np.arange(n), [len(o[0]) for o in obs])
    W = np.concatenate([_WORLD[sides[i]][obs[i][0]] for i in range(n)])
    g_n = 4 if fit_k1 else 3
    G = np.r_[C, k1][:g_n]

    def unpack(G):
        return G[:3], (G[3] if fit_k1 else k1)

    def total(P, G):
        c, k = unpack(G)
        return _rho(_resid(P, fi, W, uv, c, k)).sum()

    cost = total(P, G)
    lam = 1e-2
    rows = np.repeat(np.arange(2 * len(fi)), 4)
    cols = (4 * np.repeat(fi, 2)[:, None] + np.arange(4)).ravel()
    for _ in range(iters):
        c, k = unpack(G)
        r, J = _jac(P, fi, W, uv, c, k)
        Jg = np.empty((len(fi), 2, g_n))
        for j in range(g_n):
            H = G.copy()
            H[j] += 1e-6
            c2, k2 = unpack(H)
            Jg[:, :, j] = (_resid(P, fi, W, uv, c2, k2) - r) / 1e-6
        A = sp.hstack([sp.csr_matrix((J.ravel(), (rows, cols)), (2 * len(fi), 4 * n)),
                       sp.csr_matrix(Jg.reshape(-1, g_n))]).tocsr()
        w = _weight(r).ravel()
        N = (A.T @ sp.diags(w) @ A).tocsc()
        g = A.T @ (w * r.ravel())
        step = spsolve((N + sp.diags(lam * N.diagonal() + 1e-3)).tocsc(), g)
        P2, G2 = P - step[:4 * n].reshape(n, 4), G - step[4 * n:]
        if fit_k1:
            G2[3] = np.clip(G2[3], -0.8, 0.8)
        c2 = total(P2, G2)
        if c2 < cost:
            done = cost - c2 < 1e-7 * cost
            P, G, cost, lam = P2, G2, c2, lam / 4
        else:
            done = False
            lam *= 8
        if done or lam > 1e9:
            break
    c, k = unpack(G)
    e = np.linalg.norm(_resid(P, fi, W, uv, c, k), axis=1)
    return c, float(k), P, e


def _smooth_solve(P, fi, W, uv, C, k1, dt, iters=25):
    """Tüm çekim: dayanıklı izdüşüm hatası + dönüş/odak ivmesi cezası (seyrek matris, O(kare))."""
    n = len(P)
    s = SMOOTH_SIGMA * (dt * 15) ** 2
    scale = np.exp(np.median(P[:, 3]))
    D = sp.diags([1.0, -2.0, 1.0], [0, 1, 2], (max(n - 2, 0), n))
    B = sp.kron(D, sp.diags([scale / s] * 3 + [600.0 / s])).tocsr()
    BtB = (B.T @ B).tocsc()
    rows = np.repeat(np.arange(2 * len(fi)), 4)
    cols = (4 * np.repeat(fi, 2)[:, None] + np.arange(4)).ravel()

    def total(Q):
        return _rho(_resid(Q, fi, W, uv, C, k1)).sum() + float(np.sum((B @ Q.ravel()) ** 2))

    cost = total(P)
    lam = 1e-3
    for _ in range(iters):
        r, J = _jac(P, fi, W, uv, C, k1)
        w = _weight(r).ravel()
        A = sp.csr_matrix((J.ravel(), (rows, cols)), (2 * len(fi), 4 * n))
        N = (A.T @ sp.diags(w) @ A + BtB).tocsc()
        g = A.T @ (w * r.ravel()) + BtB @ P.ravel()
        step = spsolve((N + sp.diags(lam * N.diagonal() + 1e-2)).tocsc(), g)
        Q = P - step.reshape(n, 4)
        c2 = total(Q)
        if c2 < cost:
            done = cost - c2 < 1e-6 * cost
            P, cost, lam = Q, c2, lam / 4
        else:
            done = False
            lam *= 8
        if done or lam > 1e9:
            break
    return P


def _plausible(C):
    """Kamera yakın taç tarafında, sahanın üstünde (Z aşağı +)."""
    return -20 < C[0] < 125 and 68 < C[1] < 160 and -40 < C[2] < -1


def _camera_from_points(obs: Obs, side: str) -> Optional[np.ndarray]:
    """Tek karenin homografisinden kamera merkezi (başlangıç tahmini)."""
    ids, uv = obs
    src = _WORLD[side][ids].astype(np.float32)
    H, _ = cv2.findHomography(src, uv.astype(np.float32), 0)
    if H is None:
        return None
    if (np.c_[src, np.ones(len(src))] @ H[2])[0] < 0:
        H = -H
    Hc = np.array([[1, 0, -CX], [0, 1, -CY], [0, 0, 1.0]]) @ H
    h1, h2, h3 = Hc[:, 0], Hc[:, 1], Hc[:, 2]
    est = []
    if abs(h1[2] * h2[2]) > 1e-12:
        f2 = -(h1[0] * h2[0] + h1[1] * h2[1]) / (h1[2] * h2[2])
        if f2 > 0:
            est.append(f2)
    if abs(h2[2] ** 2 - h1[2] ** 2) > 1e-12:
        f2 = (h1[0] ** 2 + h1[1] ** 2 - h2[0] ** 2 - h2[1] ** 2) / (h2[2] ** 2 - h1[2] ** 2)
        if f2 > 0:
            est.append(f2)
    if not est:
        return None
    f = float(np.sqrt(np.median(est)))
    Ki = np.diag([1 / f, 1 / f, 1.0])
    r1, r2, t = Ki @ h1, Ki @ h2, Ki @ h3
    lam = 2.0 / (np.linalg.norm(r1) + np.linalg.norm(r2))
    r1, r2, t = r1 * lam, r2 * lam, t * lam
    if t[2] < 0:
        r1, r2, t = -r1, -r2, -t
    U, _, Vt = np.linalg.svd(np.c_[r1, r2, np.cross(r1, r2)])
    return -(U @ Vt).T @ t


def _center(fr: Dict[int, Obs], frames6: List[int]):
    """Çekim için ortak kamera merkezi C ve k1."""
    sel = [frames6[i] for i in np.unique(np.linspace(0, len(frames6) - 1, min(60, len(frames6))).astype(int))]
    near = []
    for f in sel:
        ok = [C for s in "LR" if (C := _camera_from_points(fr[f], s)) is not None and _plausible(C)]
        if len(ok) == 1:
            near.append(ok[0])
    starts = [np.array([52.5, 90.0, -10.0]), np.array([52.5, 110.0, -20.0])]
    if len(near) >= 3:
        starts.insert(0, np.median(near, axis=0))
    obs = [fr[f] for f in sel]
    best = None
    for C in starts:
        P, side, med = _seed(obs, C, 0.0)
        for _ in range(2):
            good = np.flatnonzero(med < max(25.0, np.percentile(med, 60)))
            C = _fit_shared([obs[i] for i in good], side[good], P[good], C, 0.0, False)[0]
            P, side, med = _seed(obs, C, 0.0)
        if best is None or np.median(med) < np.median(best[1]):
            best = (C, med, P, side)
    C, med, P, side = best
    good = np.flatnonzero(med < max(25.0, np.percentile(med, 60)))
    go = [obs[i] for i in good]
    e0 = _fit_shared(go, side[good], P[good], C, 0.0, False)[3]
    Ck, k1, _, e1 = _fit_shared(go, side[good], P[good], C, 0.0, True, iters=50)
    m0, m1 = np.median(e0), np.median(e1)
    if m1 <= 0.8 * m0 and m0 - m1 >= 1.0 and _plausible(Ck):
        return Ck, k1
    return C, 0.0


def _trajectory(fr: Dict[int, Obs], keys: List[int], fit: Dict[int, tuple], C, k1, dt):
    """Yumuşatılmış P (len(keys), 4) ve kare yarıları; hiç oturan kare yoksa (None, None)."""
    have = [i for i, f in enumerate(keys) if f in fit and fit[f][2] < INLIER_PX]
    if not have:
        return None, None
    kf = np.array(keys, float)
    P = np.stack([np.interp(kf, kf[have], [fit[keys[i]][0][j] for i in have]) for j in range(4)], 1)
    side = np.array([fit[f][1] if f in fit and fit[f][2] < INLIER_PX else "" for f in keys])
    hs = np.flatnonzero(side != "")
    idx = np.arange(len(keys))
    pos = np.searchsorted(hs, idx)
    lo, hi = hs[np.maximum(pos - 1, 0)], hs[np.minimum(pos, len(hs) - 1)]
    side = side[np.where(np.abs(idx - lo) <= np.abs(idx - hi), lo, hi)]  # en yakın oturan karenin yarısı
    fi = np.repeat(idx, [len(fr[f][0]) for f in keys])
    ids = np.concatenate([fr[f][0] for f in keys]).astype(int)
    uv = np.concatenate([fr[f][1] for f in keys])
    for _ in range(2):
        W = np.empty((len(fi), 2))
        for s in "LR":
            m = side[fi] == s
            W[m] = _WORLD[s][ids[m]]
        P = _smooth_solve(P, fi, W, uv, C, k1, dt)
        e = {s: np.bincount(fi, np.minimum(np.linalg.norm(_resid(P, fi, _WORLD[s][ids], uv, C, k1), axis=1), 100),
                            len(keys)) for s in "LR"}
        side = np.where(e["L"] < e["R"], "L", np.where(e["R"] < e["L"], "R", side))
    return P, side


def _valid_nodes(fr, keys, fps, step, P, side, C, k1) -> np.ndarray:
    n = np.array([len(fr[f][0]) for f in keys])
    inl = np.zeros(len(keys))
    for i, f in enumerate(keys):
        if n[i]:
            r = _resid(P[i:i + 1], np.zeros(n[i], int), _WORLD[side[i]][fr[f][0]], fr[f][1], C, k1)
            inl[i] = (np.linalg.norm(r, axis=1) < INLIER_PX).sum()
    own = (n >= 3) & (inl >= 0.5 * n)
    kf = np.array(keys)
    w = max(0.5 * fps, step)
    a = kf[own]  # sıralı
    before = np.searchsorted(a, kf, "left") > np.searchsorted(a, kf - w, "left")
    after = np.searchsorted(a, kf + w, "right") > np.searchsorted(a, kf, "right")
    return own | ((n < 3) & before & after)


def _brackets(good, f, step):
    """f karesini saran güvenilir düğümler (lo, hi, t) veya None; good sıralı."""
    i = int(np.searchsorted(good, f))
    if i < len(good) and good[i] == f:
        return i, i, 0.0
    if 0 < i < len(good) and good[i] - good[i - 1] <= step:
        return i - 1, i, (f - good[i - 1]) / (good[i] - good[i - 1])
    near = [j for j in (i - 1, i) if 0 <= j < len(good) and abs(good[j] - f) <= step]
    if not near:
        return None
    j = min(near, key=lambda j: abs(good[j] - f))
    return j, j, 0.0


# ----------------------------------------------------------------------
# Çözüm
# ----------------------------------------------------------------------
class PtzSolution:
    """Kare -> (hesap görüntüsü pikseli -> saha metresi) tablosu."""

    def __init__(self, n_frames: int, image_size: Tuple[int, int]):
        width, height = image_size
        self.scale = CANON_WIDTH / width
        self.shift = CY - height * self.scale / 2.0      # dikeyde ana noktayı 540'a taşır (16:9'da 0)
        self.M = np.zeros((n_frames, 3, 3))
        self.f = np.ones(n_frames)
        self.k1 = np.zeros(n_frames)
        self.valid = np.zeros(n_frames, bool)
        self.shots: List[Dict[str, Any]] = []

    def set(self, frame: int, M: np.ndarray, f: float, k1: float) -> None:
        self.M[frame], self.f[frame], self.k1[frame], self.valid[frame] = M, f, k1, True

    def _lookup(self, frames) -> Tuple[np.ndarray, np.ndarray]:
        frames = np.asarray(frames, dtype=np.int64)
        inside = (frames >= 0) & (frames < len(self.valid))
        idx = np.where(inside, frames, 0)
        return idx, inside & self.valid[idx]

    def _undistort(self, u, v, f, k1):
        """Hesap görüntüsünde radyal bükülmeyi geri alır: x_d = x (1 + k1 r^2) (Newton)."""
        xd, yd = (u - CX) / f, (v - CY) / f
        rd = np.hypot(xd, yd)
        limit = np.where(k1 < 0, 0.995 * (2.0 / 3.0) / np.sqrt(-3.0 * np.where(k1 < 0, k1, -1.0)), np.inf)
        rd_eff = np.minimum(rd, limit)
        r = rd_eff.copy()
        for _ in range(10):
            r2 = r * r
            r = r - (r * (1.0 + k1 * r2) - rd_eff) / np.maximum(1.0 + 3.0 * k1 * r2, 1e-6)
        s = np.where(rd > 1e-12, r / np.where(rd > 1e-12, rd, 1.0), 1.0)
        bent = k1 != 0
        return np.where(bent, f * xd * s + CX, u), np.where(bent, f * yd * s + CY, v)

    def project(self, frames, u, v) -> Tuple[np.ndarray, np.ndarray]:
        """Video pikseli (u, v) -> saha metresi (2 hane); tablosu olmayan veya ufuk üstü nokta NaN."""
        idx, ok = self._lookup(frames)
        u = np.asarray(u, float) * self.scale
        v = np.asarray(v, float) * self.scale + self.shift
        u, v = self._undistort(u, v, self.f[idx], self.k1[idx])
        M = self.M[idx]
        with np.errstate(invalid="ignore", divide="ignore"):
            p = np.einsum("nij,nj->ni", M / np.linalg.norm(M[:, 2], axis=1)[:, None, None],
                          np.c_[u, v, np.ones(len(u))])
            good = ok & (p[:, 2] > 1e-6)
            X = np.where(good, p[:, 0] / p[:, 2], np.nan)
            Y = np.where(good, p[:, 1] / p[:, 2], np.nan)
        return X.round(2), Y.round(2)

    def pitch_columns(self, frames, x1, x2, y2):
        """Ayak noktasından (kutunun alt ortası) pitch_x, pitch_y, on_pitch (True/False/"")."""
        X, Y = self.project(frames, (np.asarray(x1, float) + np.asarray(x2, float)) / 2, y2)
        margin = float(getattr(config, "PITCH_ON_PITCH_MARGIN_M", 1.0))
        on = ((X >= -margin) & (X <= config.PITCH_LENGTH_M + margin)
              & (Y >= -margin) & (Y <= config.PITCH_WIDTH_M + margin)).astype(object)
        on[np.isnan(X) | np.isnan(Y)] = ""
        return X, Y, on

    def reposition(self, dets: List[Dict], frame_idx: Optional[int] = None) -> List[Dict]:
        """Tespit (`bbox`) veya dışa aktarım kaydı (`bbox_x1`...) listesinin saha alanlarını yeniden yazar."""
        if not dets:
            return dets
        boxes = np.array([d["bbox"] if "bbox" in d else
                          (d["bbox_x1"], d["bbox_y1"], d["bbox_x2"], d["bbox_y2"]) for d in dets], float)
        frames = [d["frame_idx"] if frame_idx is None else frame_idx for d in dets]
        for d, x, y, on in zip(dets, *self.pitch_columns(frames, boxes[:, 0], boxes[:, 2], boxes[:, 3])):
            has = on != ""
            d["pitch_x"], d["pitch_y"] = (float(x), float(y)) if has else (None, None)
            d["on_pitch"] = bool(on) if has else None
            d["calib_reset"] = False
        return dets

    def homographies(self, frames) -> Tuple[np.ndarray, np.ndarray]:
        """homography_log için video pikseli -> metre 3x3 ve çapalarda yaklaşıklık hatası (m).

        k1 = 0 iken tablo tamdır. k1 != 0 iken radyal bükülme 3x3 ile ifade edilemez; ana nokta
        çevresinde en iyi tek ölçek kullanılır ve hata döndürülür (CSV/DB konumları tam modelledir).
        Geçersiz karede NaN.
        """
        idx, ok = self._lookup(frames)
        n = len(idx)
        M, f, k1 = self.M[idx], self.f[idx], self.k1[idx]
        S = np.array([[self.scale, 0, 0], [0, self.scale, self.shift], [0, 0, 1.0]])
        A = np.tile(np.eye(3), (n, 1, 1))
        err = np.zeros(n)
        bent = np.flatnonzero(ok & (k1 != 0))
        if len(bent):
            height = 2 * (CY - self.shift)
            gu, gv = np.meshgrid(np.linspace(0, CANON_WIDTH, 9), np.linspace(0, height, 5) + self.shift)
            gu, gv = gu.ravel(), gv.ravel()
            k = len(gu)
            uu, vv = self._undistort(np.tile(gu, len(bent)), np.tile(gv, len(bent)),
                                     np.repeat(f[bent], k), np.repeat(k1[bent], k))
            du, dv = gu - CX, gv - CY
            a = ((uu.reshape(-1, k) - CX) @ du + (vv.reshape(-1, k) - CY) @ dv) / (du @ du + dv @ dv)
            A[bent, 0, 0] = A[bent, 1, 1] = a
            A[bent, 0, 2], A[bent, 1, 2] = (1 - a) * CX, (1 - a) * CY
            au = ANCHORS[:, 0]
            av = ANCHORS[:, 1] * height / 1080.0 + self.shift
            eu, ev = self._undistort(np.tile(au, len(bent)), np.tile(av, len(bent)),
                                     np.repeat(f[bent], 4), np.repeat(k1[bent], 4))
            exact = np.stack([eu, ev, np.ones(len(eu))], 1).reshape(len(bent), 4, 3)
            approx = np.einsum("nij,kj->nki", A[bent], np.c_[au, av, np.ones(4)])
            pe = np.einsum("nij,nkj->nki", M[bent], exact)
            pa = np.einsum("nij,nkj->nki", M[bent], approx)
            with np.errstate(invalid="ignore", divide="ignore"):
                d = np.linalg.norm(pe[..., :2] / pe[..., 2:] - pa[..., :2] / pa[..., 2:], axis=2)
            err[bent] = np.nanmax(np.where(pe[..., 2] > 0, d, 0.0), axis=1)
        H = M @ A @ S
        norm = np.linalg.norm(H[:, 2], axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            H = H / norm[:, None, None]
        H[~ok] = np.nan
        return H, err


def shot_ranges(sources: Sequence[Optional[str]]) -> List[Shot]:
    """homography_log'un `source` sütunundan çekim aralıkları (kalibrasyon yok oldu / yeniden kilitlendi)."""
    starts = [0]
    for f in range(1, len(sources)):
        s, p = sources[f], sources[f - 1]
        if (s == "none" and p != "none") or (s == "keypoint_lock" and p != "none"):
            starts.append(f)
    return list(zip(starts, starts[1:] + [len(sources)]))


def _fallback(sol: PtzSolution, cal, raw, keys, fps, step, a, b) -> None:
    """Uzlaşmayan çekim: kare başı homografilerin 4 çapadaki zaman ortancası."""
    size = (int(round(2 * (CY - sol.shift))), int(CANON_WIDTH))
    anchors = ANCHORS * (1.0, size[0] / 1080.0)

    def world_of(M):
        q = np.c_[anchors, np.ones(4)] @ M.T
        return q[:, :2] / q[:, 2:], q[:, 2]

    good_keys, W = [], []
    for f in keys:
        r = cal.estimate_homography_from_19_keypoints(raw[f], size)
        if not (r.success and r.homography_matrix is not None):
            continue
        M = np.asarray(r.homography_matrix, float)
        if (np.c_[anchors, np.ones(4)] @ M[2] < 0).all():
            M = -M
        xy, w = world_of(M)
        if (w > 1e-9).all():
            good_keys.append(f)
            W.append(xy)
    if not good_keys:
        return
    good_keys, W = np.array(good_keys), np.array(W)
    win = max(round(FALLBACK_WINDOW_SEC * fps), step)
    lo = np.searchsorted(good_keys, good_keys - win, "left")
    hi = np.searchsorted(good_keys, good_keys + win, "right")
    good, S = [], []
    for i, f in enumerate(good_keys):
        if hi[i] - lo[i] < 2:
            continue
        med = np.median(W[lo[i]:hi[i]], axis=0)
        if np.median(np.linalg.norm(W[i] - med, axis=1)) > FALLBACK_MAX_DEV_M:
            continue
        good.append(f)
        S.append(med)
    good = np.array(good)
    to_unshifted = np.array([[1, 0, 0], [0, 1, -sol.shift], [0, 0, 1.0]])
    for f in range(a, b):
        br = _brackets(good, f, step) if len(good) else None
        if br is None:
            continue
        i, j, t = br
        xy = (1 - t) * S[i] + t * S[j]
        M = cv2.getPerspectiveTransform(anchors.astype(np.float32), xy.astype(np.float32))
        if (np.c_[anchors, np.ones(4)] @ M[2] < 0).all():
            M = -M
        sol.set(f, M @ to_unshifted, 1.0, 0.0)


def solve(keypoints: Dict[int, np.ndarray], shots: Sequence[Shot], fps: float,
          image_size: Tuple[int, int], step: int) -> PtzSolution:
    """Saf çözücü.

    keypoints: işlenen kare -> 19x3 [x, y, güven] (video pikseli), yaklaşık her `step` karede bir.
    shots: [a, b) çekim aralıkları. fps: işlenen kare hızı. image_size: (genişlik, yükseklik).
    """
    sol = PtzSolution(shots[-1][1] if shots else 0, image_size)
    fr, raw = {}, {}
    for f, kp in keypoints.items():
        a = np.array(kp, float)
        a[:, :2] *= sol.scale
        raw[f] = a
        ids = np.flatnonzero(a[:, 2] > NODE_CONF)
        fr[f] = (ids, a[ids, :2] + (0.0, sol.shift))
    all_keys = np.array(sorted(fr), dtype=np.int64)
    cal = RFDETRPitchCalibrator(predictions={})
    min6 = MIN_FRAMES_6PT if step > 2 else MIN_FRAMES_6PT_DENSE
    for a, b in shots:
        keys = all_keys[np.searchsorted(all_keys, a):np.searchsorted(all_keys, b)].tolist()
        info: Dict[str, Any] = {"start": int(a), "end": int(b), "method": "fallback", "reason": "", "k1": 0.0}
        frames6 = [f for f in keys if len(fr[f][0]) >= 6]
        P = None
        if len(frames6) < min6:
            info["reason"] = f"6+ noktalı kare {len(frames6)}"
        else:
            C, k1 = _center(fr, frames6)
            keys3 = [f for f in keys if len(fr[f][0]) >= 3]
            fit = dict(zip(keys3, zip(*_seed([fr[f] for f in keys3], C, k1))))
            share = float(np.mean([fit[f][2] < SHARE_PX for f in frames6]))
            if share >= SHARE_MIN and _plausible(C):
                P, side = _trajectory(fr, keys, fit, C, k1, step / fps)
                if P is None:
                    info["reason"] = "yörünge yok"
            else:
                info["reason"] = f"uzlaşma %{100 * share:.0f}, kamera {np.round(C, 1).tolist()}"
        if P is not None:
            info.update(method="ptz", k1=float(k1), camera_m=np.round(C, 1).tolist())
            ok = _valid_nodes(fr, keys, fps, step, P, side, C, k1)
            good, Pg = np.array(keys)[ok], P[ok]
            R = _rodrigues(Pg[:, :3]) if len(Pg) else []
            for f in range(a, b):
                br = _brackets(good, f, step)
                if br is None:
                    continue
                i, j, t = br
                Rf = R[i] if not t else cv2.Rodrigues(t * cv2.Rodrigues(R[j] @ R[i].T)[0])[0] @ R[i]
                fpx = float(np.exp((1 - t) * Pg[i, 3] + t * Pg[j, 3]))
                H = np.array([[fpx, 0, CX], [0, fpx, CY], [0, 0, 1.0]]) @ np.c_[Rf[:, 0], Rf[:, 1], -Rf @ C]
                sol.set(f, np.linalg.inv(H), fpx, float(k1))
        else:
            _fallback(sol, cal, raw, keys, fps, step, a, b)
        info["covered"] = round(float(sol.valid[a:b].mean()), 3) if b > a else 0.0
        sol.shots.append(info)
    return sol


# ----------------------------------------------------------------------
# Dışa aktarma klasörü üzerinde sonradan düzeltme
# ----------------------------------------------------------------------
def keypoint_step(meta: Dict[str, Any], frames) -> int:
    """Nokta JSON'unun örnekleme adımı (meta yoksa kare numaralarından)."""
    return int(meta.get("step") or math.gcd(*(int(k) for k in frames)) or 0)


def _load_points(keypoints_json: str, image_size, frame_step: int, n_frames: int):
    node_step = int(config.PITCH_FIXED_CAMERA_STEP)
    preds, src_size, meta = load_rfdetr_keypoints_json(keypoints_json)
    if not preds:
        raise ValueError("nokta JSON'u boş")
    src_step = keypoint_step(meta, preds)
    if src_step <= 0 or node_step % src_step:
        raise ValueError(f"nokta JSON'u seyrek (adım {src_step}; {node_step} karede bir nokta gerekiyor)")
    ratio = (image_size[0] / src_size[0], image_size[1] / src_size[1]) if src_size else (1.0, 1.0)
    points = {}
    for src, kp in preds.items():
        if src % node_step == 0 and src % frame_step == 0 and src // frame_step < n_frames:
            points[src // frame_step] = kp * (*ratio, 1.0)
    # işlenen karelerde iki düğüm arası: kaynak adımı ile frame_step'in en küçük ortak katı
    return points, node_step * frame_step // math.gcd(node_step, frame_step) // frame_step


def _rewrite_csv(src: str, dst: str, update, **read_kwargs) -> None:
    """CSV'yi parça parça okuyup `update(parça)` ile yeniden yazar; diğer hücreler metin olarak aynen kalır."""
    pd.read_csv(src, nrows=0).to_csv(dst, index=False, lineterminator="\n")
    for chunk in pd.read_csv(src, dtype=str, keep_default_na=False, chunksize=CSV_CHUNK, **read_kwargs):
        update(chunk)
        chunk.to_csv(dst, mode="a", header=False, index=False, lineterminator="\n")


def _numbers(chunk: pd.DataFrame, col: str) -> np.ndarray:
    return pd.to_numeric(chunk[col], errors="coerce").to_numpy(float)


def _update_sql(conn: sqlite3.Connection, sol: PtzSolution) -> None:
    """Açık işlem (commit çağırana ait) içinde saha sütunlarını parça parça günceller."""
    table = config.EXPORT_SQL_TABLE_NAME
    last = 0
    while True:
        rows = conn.execute(
            f'SELECT rowid, frame_idx, bbox_x1, bbox_x2, bbox_y2 FROM "{table}" '
            "WHERE rowid > ? ORDER BY rowid LIMIT ?", (last, CSV_CHUNK)).fetchall()
        if not rows:
            return
        last = rows[-1][0]
        arr = np.array(rows, dtype=float)
        X, Y, on = sol.pitch_columns(arr[:, 1].astype(np.int64), arr[:, 2], arr[:, 3], arr[:, 4])
        conn.executemany(
            f'UPDATE "{table}" SET pitch_x = ?, pitch_y = ?, on_pitch = ?, calib_reset = 0 WHERE rowid = ?',
            ((None, None, None, r[0]) if o == "" else (float(x), float(y), int(o), r[0])
             for r, x, y, o in zip(rows, X, Y, on)))


def _write_outputs(export_dir: str, sol: PtzSolution) -> None:
    """Önce hepsini geçici dosyalara hazırlar, sonra yer değiştirir; hata olursa eski dosyalar geri gelir."""
    def path(name):
        return os.path.join(export_dir, name)

    pending: Dict[str, str] = {}   # hedef -> geçici

    def tmp(target):
        pending[target] = target + ".ptz_tmp"
        return pending[target]

    def tracking(c):
        X, Y, on = sol.pitch_columns(_numbers(c, "frame_idx"), _numbers(c, "bbox_x1"),
                                     _numbers(c, "bbox_x2"), _numbers(c, "bbox_y2"))
        c["pitch_x"], c["pitch_y"], c["on_pitch"], c["calib_reset"] = X, Y, on, False

    def candidates(c):
        c["pitch_x"], c["pitch_y"] = sol.project(
            _numbers(c, "frame_idx"), (_numbers(c, "x1") + _numbers(c, "x2")) / 2, _numbers(c, "y2"))

    errors: List[float] = []

    def log(c):
        H, err = sol.homographies(_numbers(c, "frame_idx"))
        errors.extend(err[err > 0])
        for i in range(9):
            col = H[:, i // 3, i % 3]
            c[f"h{i // 3}{i % 3}"] = ["" if v != v else f"{v:.12g}" for v in col]
        c["blend_dx_m"] = c["blend_dy_m"] = 0.0   # yumuşak geçiş düzeltmesi artık geçerli değil

    conn = None
    backups: List[str] = []
    try:
        csv_path, sql_path = path(config.EXPORT_CSV_FILENAME), path(config.EXPORT_SQL_FILENAME)
        if os.path.isfile(csv_path):
            _rewrite_csv(csv_path, tmp(csv_path), tracking)
        if os.path.isfile(path(CANDIDATES_FILENAME)):
            _rewrite_csv(path(CANDIDATES_FILENAME), tmp(path(CANDIDATES_FILENAME)), candidates)
        if os.path.isfile(path(META_FILENAME)):
            with open(path(META_FILENAME), encoding="utf-8") as fh:
                meta = json.load(fh)
            meta["break_frames"] = [s["start"] for s in sol.shots]
            with open(tmp(path(META_FILENAME)), "w", encoding="utf-8") as fh:
                json.dump(meta, fh)
        log_path = path(config.EXPORT_HOMOGRAPHY_LOG_FILENAME)
        _rewrite_csv(log_path, tmp(log_path), log)
        summary = {
            "frames": int(len(sol.valid)), "covered_frames": int(sol.valid.sum()), "shots": sol.shots,
            "homography_log_k1_error_m": {"median": round(float(np.median(errors)), 3),
                                          "max": round(float(np.max(errors)), 3)} if errors else None,
        }
        with open(tmp(path(SUMMARY_FILENAME)), "w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)
        if os.path.isfile(sql_path):
            conn = sqlite3.connect(sql_path)
            _update_sql(conn, sol)

        replaced: List[str] = []
        try:
            for target, temp in pending.items():
                if os.path.exists(target):
                    os.replace(target, target + ".ptz_bak")
                    backups.append(target)
                os.replace(temp, target)
                replaced.append(target)
            if conn is not None:
                conn.commit()
        except BaseException:
            for target in replaced:
                if target not in backups:
                    os.remove(target)
            for target in backups:
                os.replace(target + ".ptz_bak", target)
            raise
        for target in backups:
            os.remove(target + ".ptz_bak")
    finally:
        if conn is not None:
            conn.close()     # commit edilmemiş değişiklik geri alınır
        for temp in pending.values():
            if os.path.exists(temp):
                os.remove(temp)
    if errors:
        print(f"[Sabit Kamera] UYARI: mercek bükülmesi (k1) homography_log.csv'deki 3x3 tabloda tam ifade "
              f"edilemez; ortanca {np.median(errors):.2f} m, en çok {np.max(errors):.2f} m sapar "
              f"(CSV/DB konumları etkilenmez).")


def apply_ptz_export_dir(export_dir: str, keypoints_json: Optional[str], *, fps: float,
                         image_size: Tuple[int, int], frame_step: int = 1) -> Optional[PtzSolution]:
    """Maç bitince saha konumlarını sabit kamera çözümüyle yeniden yazar.

    Yazılanlar: CSV/DB'de pitch_x, pitch_y, on_pitch, calib_reset; ball_candidates.csv saha metresi;
    ball_candidates_meta.json break_frames; homography_log.csv tabloları; ptz_pitch_summary.json.
    Nokta yoksa, seyrekse veya çözüm başarısızsa None döner ve dosyalara dokunulmaz.
    """
    try:
        if not keypoints_json or not os.path.isfile(keypoints_json):
            raise ValueError("RF-DETR saha noktası yok")
        log_path = os.path.join(export_dir, config.EXPORT_HOMOGRAPHY_LOG_FILENAME)
        if not os.path.isfile(log_path):
            raise ValueError("homography_log.csv yok (--no-homography-log ile birlikte kullanılamaz)")
        log = pd.read_csv(log_path, usecols=["frame_idx", "source"])
        if log.empty:
            raise ValueError("homography_log.csv boş")
        sources: List[Optional[str]] = [None] * (int(log["frame_idx"].max()) + 1)
        for f, s in zip(log["frame_idx"], log["source"]):
            sources[int(f)] = s
        points, step = _load_points(keypoints_json, image_size, max(1, int(frame_step)), len(sources))
        print(f"[Sabit Kamera] Saha konumu yeniden hesaplanıyor ({len(points)} noktalı kare); "
              "uzun maçta dakikalar sürebilir...", flush=True)
        sol = solve(points, shot_ranges(sources), float(fps), image_size, step)
        if not sol.valid.any():
            raise ValueError("hiçbir karede güvenilir tablo çıkmadı")
        _write_outputs(export_dir, sol)
    except Exception as exc:
        print(f"[Sabit Kamera] UYARI: saha düzeltmesi atlandı, dosyalar değiştirilmedi: {exc}")
        return None
    n_ptz = sum(s["method"] == "ptz" for s in sol.shots)
    print(f"[Sabit Kamera] {len(sol.shots)} çekim ({n_ptz} sabit kamera, {len(sol.shots) - n_ptz} yedek) | "
          f"tablolu kare: {int(sol.valid.sum())}/{len(sol.valid)}")
    return sol
