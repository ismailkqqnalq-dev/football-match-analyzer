"""
background_pitch.py
-------------------
Tribünde sabit duran, yalnız dönen ve yakınlaştıran kamerada sahayı arka plana bakarak oturtur.

Futbol benzetmesi: orta sahada çizgi az görünür, ama tribün, ağaç ve direkler hep yerindedir.
Önce bu sabit şeylerden bir "panorama" kurulur, saha panoramanın üstüne bir kez oturtulur; sonra her
an için yalnız "kamera panoramanın neresine bakıyor?" diye sorulur.

Adımlar: `build_panorama` -> `fit_pitch` -> `track_camera` -> `write_positions`.
Hesap 1920 genişliğinde görüntüye göredir (`modules/ptz_pitch.py` ile aynı kamera modeli). Süre maç
başına dakikalar sürer ve NVIDIA ekran kartında belirgin hızlanır.
"""

import json
import os
import shutil
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Iterator, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from config import config
from modules import ptz_pitch as ptz
from modules.ball_path import CANDIDATES_FILENAME, META_FILENAME, apply_ball_path_export_dir
from modules.rfdetr_pitch_calibrator import load_rfdetr_keypoints_json

CENTER = np.array([ptz.CX, ptz.CY])
SIFT_WIDTH = 960               # arka plan izleri bu genişlikte aranır
FEATURE_THREADS = 4
SAMPLE_SEC = 10.0              # panorama için örnek aralığı
TRACK_SEC = 0.7                # maç boyunca kamera yönü bu aralıkla bulunur
MAX_GAP_SEC = 0.75             # iki ölçüm arası bundan uzunsa ara doldurulmaz
FOCALS = np.geomspace(700, 9000, 24)
MIN_PITCH_FIT = 0.25           # 1 derece içine oturan nokta payı; bilerek yanlış maçın noktalarıyla en çok 0,20, doğru sahada en az 0,34
MIN_COVERAGE = 0.5             # kameranın bulunduğu ölçümlerin payı


class BackgroundPitchError(RuntimeError):
    """Saha arka plandan oturtulamadı; liste çıkarılmamalı."""


# --- Kamera yönü yardımcıları: q = [dönme 3, log odak] ------------------------------
def _rot(q: np.ndarray) -> np.ndarray:
    return cv2.Rodrigues(np.asarray(q[:3], float))[0]


def _unit(a: np.ndarray) -> np.ndarray:
    return a / np.linalg.norm(a, axis=1)[:, None]


def _camera_rays(uv: np.ndarray, focal: float) -> np.ndarray:
    return _unit(np.c_[(uv - CENTER) / focal, np.ones(len(uv))])


def _rays(uv: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Piksel -> panorama yönü."""
    return _camera_rays(uv, np.exp(q[3])) @ _rot(q)


def _pixels(rays: np.ndarray, q: np.ndarray) -> np.ndarray:
    c = rays @ _rot(q).T
    return c[:, :2] / np.maximum(c[:, 2:], .05) * np.exp(q[3]) + CENTER


def _errors(rays, uv, q) -> np.ndarray:
    return np.linalg.norm(_pixels(rays, q) - uv, axis=1)


def _heading(q: np.ndarray) -> float:
    d = _rot(q).T @ [0, 0, 1.0]
    return float(np.degrees(np.arctan2(d[0], d[1])) % 360)


def _heading_gap(a, b):
    return np.abs((np.asarray(a) - b + 180) % 360 - 180)


def _align(rays: np.ndarray, uv: np.ndarray, focal: float) -> np.ndarray:
    """Verilen odakta yönleri piksellere oturtan dönme (Kabsch)."""
    u, _, vt = np.linalg.svd(_camera_rays(uv, focal).T @ rays)
    r = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
    return np.r_[cv2.Rodrigues(r)[0].ravel(), np.log(focal)]


def _best_align(rays, uv, focals) -> Tuple[float, np.ndarray]:
    tries = [(float(np.median(_errors(rays, uv, q))), q) for q in (_align(rays, uv, f) for f in focals)]
    return min(tries, key=lambda t: t[0])


# --- Arka plan izleri ------------------------------------------------------------------
class _Matcher:
    """SIFT izleri ve eşleştirme (varsa ekran kartında)."""

    def __init__(self):
        import torch

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def features(self, image: Optional[np.ndarray]):
        if image is None:
            return None
        if image.shape[1] > SIFT_WIDTH:
            h = round(image.shape[0] * SIFT_WIDTH / image.shape[1])
            image = cv2.resize(image, (SIFT_WIDTH, h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        mask = np.zeros_like(gray)
        mask[:int(.62 * gray.shape[0]), 4:] = 255            # alt kısım çim ve oyuncu
        kp, desc = cv2.SIFT_create(2500, contrastThreshold=.02).detectAndCompute(gray, mask)
        if desc is None or len(desc) < 30:
            return None
        desc = np.sqrt(desc / (desc.sum(1, keepdims=True) + 1e-9)).astype(np.float32)
        scale = ptz.CANON_WIDTH / image.shape[1]
        uv = np.array([k.pt for k in kp]) * scale
        uv[:, 1] += ptz.CY - gray.shape[0] * scale / 2
        return uv, self.torch.from_numpy(desc).to(self.device)

    def match(self, a, b) -> Tuple[np.ndarray, np.ndarray]:
        sim, idx = (a @ b.T).topk(2, dim=1)
        dist = (2 - 2 * sim).clamp_min(0).sqrt()
        keep = (dist[:, 0] < .75 * dist[:, 1]).nonzero()[:, 0]
        return keep.cpu().numpy(), idx[keep, 0].cpu().numpy()

    def locate(self, feat, keys, order) -> Tuple[int, Optional[np.ndarray]]:
        """Kareyi bilinen karelerle eşleyip kamera yönünü bulur: (uyan iz sayısı, q)."""
        uv, desc = feat
        best: Tuple[int, Optional[np.ndarray]] = (0, None)
        for i in order:
            rays, kdesc, kq = keys[i]
            a, b = self.match(desc, kdesc)
            if len(a) < 15:
                continue
            x, y = uv[a], rays[b]
            h, inl = cv2.findHomography(_pixels(y, kq), x, cv2.RANSAC, 8.0)
            if h is None or inl.sum() < 12:
                continue
            k = inl.ravel() > 0
            x, y = x[k], y[k]
            q = _best_align(y, x, FOCALS)[1]
            q = least_squares(lambda p: (_pixels(y, p) - x).ravel(), q, loss="soft_l1", f_scale=3).x
            u = int((_errors(y, x, q) < 6).sum())
            if u > best[0]:
                best = (u, q)
        return best

    def refine(self, feat, keys, headings, u, q) -> Tuple[int, np.ndarray]:
        """Bulunan yönü en yakın 5 anahtar karenin bütün izleriyle inceltir."""
        xs, ys = [], []
        for i in np.argsort(_heading_gap(headings, _heading(q)))[:5]:
            a, b = self.match(feat[1], keys[i][1])
            xs.append(feat[0][a])
            ys.append(keys[i][0][b])
        x, y = np.concatenate(xs), np.concatenate(ys)
        near = _errors(y, x, q) < 25
        if near.sum() >= 25:
            q = least_squares(lambda p: (_pixels(y[near], p) - x[near]).ravel(), q, loss="cauchy", f_scale=3).x
            u = int((_errors(y, x, q) < 6).sum())
        return u, q


def _frame_at(cap: cv2.VideoCapture, sec: float) -> Optional[np.ndarray]:
    cap.set(cv2.CAP_PROP_POS_MSEC, sec * 1000)
    ok, image = cap.read()
    return image if ok else None


# --- 1. Panorama ------------------------------------------------------------------------
def _load_points(keypoints_json: str) -> Tuple[Dict[int, ptz.Obs], float, int]:
    preds, size, meta = load_rfdetr_keypoints_json(keypoints_json)
    fps = float(meta.get("fps") or 0)
    if not preds or not size or fps <= 0:
        raise BackgroundPitchError("saha noktaları dosyası boş ya da eksik")
    scale = ptz.CANON_WIDTH / size[0]
    out = {}
    for f, kp in preds.items():
        a = np.array(kp, float)
        i = np.flatnonzero(a[:, 2] > ptz.NODE_CONF)
        out[int(f)] = (i, a[i, :2] * scale + [0, ptz.CY - size[1] * scale / 2])
    return out, fps, ptz.keypoint_step(meta, preds)


def _seed_views(points: Dict[int, ptz.Obs]):
    """Çok çizgi görünen karelerden ilk kamera yeri ve yönleri."""
    frames = [f for f in sorted(points) if len(points[f][0]) >= 8]
    if len(frames) < 20:
        raise BackgroundPitchError("saha çizgileri yeterince görünmüyor")
    obs = [points[f] for f in frames]
    c, best = ptz._center(points, frames)[0], None
    for _ in range(4):                                      # en çok kareyi tutan kamera yeri kalır
        p, side, med = ptz._seed(obs, c, 0.0)
        good = np.flatnonzero(med < 10)
        if best is None or len(good) > best[0]:
            best = (len(good), p, med)
        if len(good) < 10:
            break
        good = good[:: max(1, len(good) // 150)]
        c = ptz._fit_shared([obs[i] for i in good], side[good], p[good], c, 0.0, False)[0]
    n_good, p, med = best
    if n_good < 10:
        raise BackgroundPitchError("kamera tribünde sabit durmuyor ya da saha çizgileri tutmuyor")
    order = np.argsort(med)
    return [(frames[i], p[i]) for i in order[:400] if med[i] <= 8]


def _fix_focal(m: _Matcher, keys, feats):
    """Tohumun odağı yanlışsa hiçbir kare bağlanmaz: odağı kareler arası uyumdan yeniden seç."""
    best = None
    for rays, desc, q0 in keys[:3]:
        uv0, pairs = _pixels(rays, q0), []
        for uv, d in feats.values():
            a, b = m.match(d, desc)
            if len(a) < 20:
                continue
            x, y = uv[a], uv0[b]
            h, inl = cv2.findHomography(y, x, cv2.RANSAC, 6.0)
            if h is None or inl.sum() < 30:
                continue
            k = inl.ravel() > 0
            c = h @ np.r_[CENTER, 1.0]
            pairs.append((np.linalg.norm(c[:2] / c[2] - CENTER), x[k], y[k]))
        pairs = [e for e in sorted(pairs, key=lambda e: -e[0]) if e[0] < 1800][:25]
        if len(pairs) < 4:
            continue
        for f0 in np.geomspace(800, 8000, 28):
            q = np.r_[q0[:3], np.log(f0)]
            err = np.median([_best_align(_rays(y, q), x, np.geomspace(700, 9000, 40))[0] for _, x, y in pairs])
            if best is None or err < best[0]:
                best = (err, uv0, desc, q)
    return keys if best is None else [(_rays(best[1], best[3]), best[2], best[3])]


def _link_views(m: _Matcher, keys, feats) -> Dict[int, Tuple[int, np.ndarray]]:
    """Tohumlardan başlayıp komşudan komşuya bütün örnek kareleri panoramaya bağlar."""
    found: Dict[int, Tuple[int, np.ndarray]] = {}
    fresh, keys = keys[:], keys[:]
    for turn in range(12):
        for f, feat in feats.items():
            if f in found and found[f][0] >= 60:
                continue
            u, q = m.locate(feat, fresh, range(len(fresh)))
            if q is not None and u >= 25 and u > found.get(f, (0,))[0]:
                found[f] = (u, q)
        fresh = []
        for f, (u, q) in sorted(found.items(), key=lambda t: -t[1][0]):
            if u >= 40 and all(_heading_gap(_heading(q), _heading(k[2])) >= 4 for k in keys + fresh):
                fresh.append((_rays(feats[f][0], q), feats[f][1], q))
        if not fresh and turn == 0:
            keys = _fix_focal(m, keys, feats)
            fresh, found = keys[:], {}
            continue
        if not fresh:
            break
        keys += fresh
    return found


def _bundle(m: _Matcher, frames: List[int], q0: np.ndarray, feats, anchor: int) -> np.ndarray:
    """Anahtar kareleri birbirine göre birlikte düzeltir (kapanmayan panorama kaymasın)."""
    heads, n = np.array([_heading(q) for q in q0]), len(frames)
    rng = np.random.default_rng(0)
    left, right, ul, ur = [], [], [], []
    for i in range(n):
        for j in range(i + 1, n):
            if _heading_gap(heads[j], heads[i]) > 22:
                continue
            a, b = m.match(feats[frames[i]][1], feats[frames[j]][1])
            if len(a) < 20:
                continue
            x, y = feats[frames[i]][0][a], feats[frames[j]][0][b]
            h, inl = cv2.findHomography(x, y, cv2.RANSAC, 6.0)
            if h is None or inl.sum() < 20:
                continue
            w = np.flatnonzero(inl)
            w = rng.choice(w, min(50, len(w)), replace=False)
            left += [i] * len(w)
            right += [j] * len(w)
            ul.append(x[w])
            ur.append(y[w])
    if not left:
        raise BackgroundPitchError("arka plandaki kareler birbirine bağlanamadı")
    li, ri = np.array(left), np.array(right)
    ul_, ur_ = np.concatenate(ul), np.concatenate(ur)

    def residual(flat):
        q = flat.reshape(n, 4)
        r, f = ptz._rodrigues(q[:, :3]), np.exp(q[:, 3])
        v = np.c_[(ul_ - CENTER) / f[li][:, None], np.ones(len(li))]
        c = np.einsum("nij,nj->ni", r[ri], np.einsum("nji,nj->ni", r[li], v))
        e = c[:, :2] / np.maximum(c[:, 2:], .05) * f[ri][:, None] + CENTER - ur_
        return np.r_[e.ravel(), (q[anchor, :3] - q0[anchor, :3]) * 1e4]

    sparsity = lil_matrix((2 * len(li) + 3, 4 * n), dtype=int)
    rows = np.arange(len(li))
    for b in range(4):
        for h in (0, 1):
            sparsity[2 * rows + h, 4 * li + b] = 1
            sparsity[2 * rows + h, 4 * ri + b] = 1
    for b in range(3):
        sparsity[2 * len(li) + b, 4 * anchor + b] = 1
    return least_squares(residual, q0.ravel(), jac_sparsity=sparsity.tocsr(), loss="soft_l1", f_scale=3,
                         x_scale="jac", max_nfev=80).x.reshape(n, 4)


def build_panorama(video_path: str, keypoints_json: str) -> Dict[str, Any]:
    """Maçtan örnek kareleri tek panoramada birleştirir: kare -> kamera yönü, ayrıca anahtar kareler."""
    points, fps, step = _load_points(keypoints_json)
    seeds = _seed_views(points)
    m = _Matcher()
    cap = cv2.VideoCapture(video_path)
    try:
        last = max(points)
        sample = sorted({int(round(t * fps / step)) * step for t in np.arange(SAMPLE_SEC, last / fps - 5, SAMPLE_SEC)})
        feats = {f: v for f in sample if (v := m.features(_frame_at(cap, f / fps)))}
        keys = []
        for f, q in seeds:
            if any(_heading_gap(_heading(q), _heading(k[2])) < 5 for k in keys):
                continue
            feat = m.features(_frame_at(cap, f / fps))
            if feat:
                keys.append((_rays(feat[0], q), feat[1], q))
    finally:
        cap.release()
    if not keys or not feats:
        raise BackgroundPitchError("videodan arka plan izi çıkmadı")
    print(f"[Önemli Anlar] Panorama: {len(feats)} örnek kare birleştiriliyor...", flush=True)
    found = _link_views(m, keys, feats)

    picked: List[Tuple[float, int]] = []                    # her 1,5 derecede en iyi kare
    for f, (u, q) in sorted(found.items(), key=lambda t: -t[1][0]):
        a = _heading(q)
        if u >= 60 and all(_heading_gap(a, b) >= 1.5 for b, _ in picked):
            picked.append((a, f))
    if len(picked) < 3 or len(found) < MIN_COVERAGE * len(feats):
        raise BackgroundPitchError(f"kareler ortak arka plana bağlanamadı ({len(found)}/{len(feats)})")
    frames = [f for _, f in sorted(picked)]
    q0 = np.array([found[f][1] for f in frames])
    kq = _bundle(m, frames, q0, feats, int(np.argmax([found[f][0] for f in frames])))

    keys = [(_rays(feats[f][0], q), feats[f][1], q) for f, q in zip(frames, kq)]
    heads = np.array([_heading(q) for q in kq])
    views = dict(zip(frames, kq))
    for f, feat in feats.items():
        if f in views:
            continue
        order = (np.argsort(_heading_gap(heads, _heading(found[f][1])))[:5] if f in found
                 else range(0, len(keys), 4))
        u, q = m.locate(feat, keys, order)
        if q is not None and u >= 25:
            views[f] = m.refine(feat, keys, heads, u, q)[1]
    return {"views": views, "key_frames": frames, "key_q": kq, "fps": fps}


# --- 2. Saha ----------------------------------------------------------------------------
def _pitch_points(length: float, width: float) -> np.ndarray:
    """19 saha noktasının iki yarıdaki yeri, sahanın ortası (0, 0) olacak şekilde."""
    out = []
    for s in "LR":
        x, y = np.array(ptz._WORLD[s], float)[:, :2].T
        dy = y - 34
        dy = np.where(np.abs(dy) > 33, np.sign(dy) * width / 2, dy)
        mid = x - 52.5
        xx = np.where(x < 52.5, x - length / 2, length / 2 - (105 - x))
        xx = np.where(np.abs(mid) < .1, 0, xx)
        xx = np.where(np.abs(np.abs(mid) - 9.15) < .1, np.sign(mid) * 9.15, xx)
        out.append(np.c_[xx, dy, np.zeros(len(x))])
    return np.array(out)


def fit_pitch(panorama: Dict[str, Any], keypoints_json: str) -> Dict[str, Any]:
    """Sahayı panoramaya oturtur: dönme, kamera yeri, saha boyu ve eni; `fit` = 1 derece içindeki nokta payı."""
    points = _load_points(keypoints_json)[0]
    rays, ids = [], []
    for f, q in panorama["views"].items():
        if f in points and len(points[f][0]):
            rays.append(_rays(points[f][1], q))
            ids.append(points[f][0])
    if not rays:
        raise BackgroundPitchError("panoramada saha noktası yok")
    v, i = np.concatenate(rays), np.concatenate(ids)
    ok = v[:, 2] > -.05
    v, i = v[ok], i[ok]
    close = np.degrees(np.arccos(np.clip(v @ v.T, -1, 1))) < .8
    repeat = np.array([(close[a] & (i == i[a])).sum() for a in range(len(v))])
    w = (repeat >= 4) / np.sqrt(np.bincount(i, minlength=33)[i])          # yalnız tekrar eden noktalar
    if (w > 0).sum() < 40:
        raise BackgroundPitchError("saha noktaları birbirini tutmuyor")
    w /= w.sum()

    def view(t):
        d = _pitch_points(t[6], t[7]) - t[3:6]
        y = d / np.linalg.norm(d, axis=2)[:, :, None] @ ptz._rodrigues(t[None, :3])[0].T
        gap = np.linalg.norm(y[:, i] - v, axis=2)
        side = gap.argmin(0)
        return y, side, np.degrees(gap.min(0))

    def score(t, tol):
        return float((w * np.maximum(0, 1 - (view(t)[2] / tol) ** 2)).sum())

    def rz(a):
        return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.]])

    def rx(a):
        return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])

    grid = []
    for yaw in np.radians(np.arange(-45, 46, 5)):
        for tilt in np.radians((-4, -2, 0, 2, 4)):
            r = cv2.Rodrigues(rx(tilt) @ rz(yaw))[0].ravel()
            for cx in (-16, -8, 0, 8, 16):
                for cy in (36, 44, 52, 60):
                    for cz in (-5, -8, -12):
                        t = np.r_[r, cx, cy, cz, 105, 66]
                        grid.append((score(t, 4), t))
    grid.sort(key=lambda g: -g[0])
    lo, hi = np.array([-1.5] * 3 + [-30, 25, -25, 88, 55]), np.array([1.5] * 3 + [30, 90, -2, 120, 80])
    pad = np.array([.1] * 3 + [1, 1, 1, 1, 1])
    best = None
    for _, t in grid[:60]:
        for tol in (4, 2, 1.2):
            for _ in range(3):
                _, side, a = view(t)
                g = (a < tol) & (w > 0)
                if g.sum() < 40:
                    break
                sw = np.sqrt(w[g] / w[g].mean())[:, None]

                def residual(p):
                    e = np.degrees(view(p)[0][side[g], i[g]] - v[g]) * sw
                    return np.r_[e.ravel() / tol * 3, (p[6] - 105) / 20 * 3, (p[7] - 68) / 10 * 3]

                t = least_squares(residual, np.clip(t, lo, hi), loss="cauchy", bounds=(lo - pad, hi + pad)).x
        s = score(t, 1)
        if best is None or s > best[0]:
            best = (s, t)
    t = best[1]
    return {"pitch": t, "fit": float(w[view(t)[2] < 1].sum())}


# --- 3. Kamerayı izle ----------------------------------------------------------------------
def _sampled_features(cap: cv2.VideoCapture, step: int, m: _Matcher) -> Iterator[Tuple[int, Any]]:
    """Videoyu atlamadan okur; `step` karede bir (kare no, izler). İzler birkaç iş parçacığında önden aranır."""
    with ThreadPoolExecutor(FEATURE_THREADS) as pool:
        queue: deque = deque()
        frame = -1
        while cap.grab():
            frame += 1
            if frame % step:
                continue
            ok, image = cap.retrieve()
            queue.append((frame, pool.submit(m.features, image if ok else None)))
            if len(queue) > 2 * FEATURE_THREADS:
                f, job = queue.popleft()
                yield f, job.result()
        for f, job in queue:
            yield f, job.result()


def track_camera(video_path: str, panorama: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Maç boyunca `TRACK_SEC` aralıkla kamera yönü: zaman (sn), q ve denenen kare sayısı."""
    m = _Matcher()
    cap = cv2.VideoCapture(video_path)
    try:
        keys = []
        for f, q in zip(panorama["key_frames"], panorama["key_q"]):
            feat = m.features(_frame_at(cap, f / panorama["fps"]))
            if feat:
                keys.append((_rays(feat[0], q), feat[1], q))
        heads = np.array([_heading(k[2]) for k in keys])
    finally:
        cap.release()
    cap = cv2.VideoCapture(video_path)                     # baştan, atlamadan oku
    times, qs, tried, prev = [], [], 0, None
    fps = cap.get(cv2.CAP_PROP_FPS) or panorama["fps"]
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(round(TRACK_SEC * fps)))
    try:
        for frame, feat in _sampled_features(cap, step, m):
            tried += 1
            if feat is None:
                prev = None
                continue
            if tried % 1000 == 0:
                print(f"[Önemli Anlar] Kamera izleniyor: %{100 * frame // max(1, total)}", flush=True)
            u, q = (0, None) if prev is None else m.locate(feat, keys, np.argsort(_heading_gap(heads, prev))[:3])
            if u < 40:
                wide = m.locate(feat, keys, range(0, len(keys), 4))
                u, q = wide if wide[0] > u else (u, q)
            if q is None or u < 25:
                prev = None
                continue
            q = m.refine(feat, keys, heads, u, q)[1]
            times.append(frame / fps)
            qs.append(q)
            prev = _heading(q)
    finally:
        cap.release()
    return {"times": np.array(times), "q": np.array(qs).reshape(-1, 4), "tried": np.array(tried)}


# --- 4. Konumları yaz ------------------------------------------------------------------------
def camera_solution(track: Dict[str, np.ndarray], pitch: np.ndarray, n_frames: int, fps: float,
                    image_size: Tuple[int, int]) -> ptz.PtzSolution:
    """Ölçülen kamera yönlerinden her işlenen kare için piksel -> saha metresi tablosu."""
    times, logf = track["times"], track["q"][:, 3]
    rot = Rotation.from_rotvec(track["q"][:, :3])
    cam, (length, width), base = pitch[3:6], pitch[6:], ptz._rodrigues(pitch[None, :3])[0]
    to_std = np.array([[105 / length, 0, 52.5], [0, 68 / width, 34], [0, 0, 1.]])
    sol = ptz.PtzSolution(n_frames, image_size)
    for f in range(n_frames):
        s = f / fps
        i = int(np.searchsorted(times, s))
        if i < len(times) and abs(times[i] - s) < .06:
            r, focal = rot[i], float(np.exp(logf[i]))
        elif 0 < i < len(times) and times[i] - times[i - 1] <= MAX_GAP_SEC:
            a = (s - times[i - 1]) / (times[i] - times[i - 1])
            r = rot[i - 1] * Rotation.from_rotvec(a * (rot[i - 1].inv() * rot[i]).as_rotvec())
            focal = float(np.exp((1 - a) * logf[i - 1] + a * logf[i]))
        else:
            continue
        m = r.as_matrix() @ base
        k = np.array([[focal, 0, ptz.CX], [0, focal, ptz.CY], [0, 0, 1.]])
        sol.set(f, to_std @ np.linalg.inv(k @ np.c_[m[:, 0], m[:, 1], -m @ cam]), focal, 0.)
    return sol


def write_positions(export_dir: str, work_dir: str, track: Dict[str, np.ndarray], pitch: np.ndarray,
                    image_size: Tuple[int, int]) -> None:
    """Maç çıktısının KOPYASINA yeni saha konumlarını ve top yolunu yazar; asıl çıktı değişmez."""
    for name in (config.EXPORT_CSV_FILENAME, config.EXPORT_HOMOGRAPHY_LOG_FILENAME, CANDIDATES_FILENAME, META_FILENAME):
        shutil.copy(os.path.join(export_dir, name), work_dir)
    log_path = os.path.join(work_dir, config.EXPORT_HOMOGRAPHY_LOG_FILENAME)
    log = pd.read_csv(log_path, usecols=["frame_idx", "source"])
    n = int(log.frame_idx.max()) + 1
    sources: List[Optional[str]] = [None] * n
    for f, s in zip(log.frame_idx, log.source):
        sources[int(f)] = s
    t = pd.read_csv(os.path.join(work_dir, config.EXPORT_CSV_FILENAME), usecols=["frame_idx", "timestamp_sec"])
    sol = camera_solution(track, pitch, n, float(t.frame_idx.max() / t.timestamp_sec.max()), image_size)
    sol.shots = [{"start": int(a), "end": int(b), "method": "background"} for a, b in ptz.shot_ranges(sources)]
    ptz._write_outputs(work_dir, sol)
    log = pd.read_csv(log_path, low_memory=False)
    log["source"] = np.where(sol.valid[log.frame_idx], "ptz", "none")
    log.to_csv(log_path, index=False)
    apply_ball_path_export_dir(work_dir)


def locate_pitch(video_path: str, keypoints_json: str, cache_path: str) -> Dict[str, Any]:
    """Panorama + saha + kamera takibi; aynı video ve noktalar için kayıtlı sonuç yeniden kullanılır."""
    key = json.dumps([[os.path.basename(p), os.path.getsize(p)] for p in (video_path, keypoints_json)])
    if os.path.isfile(cache_path):
        with np.load(cache_path) as z:
            if str(z["key"]) == key:
                return {k: z[k] for k in ("times", "q", "tried", "pitch", "fit")}
    pano = build_panorama(video_path, keypoints_json)
    pitch = fit_pitch(pano, keypoints_json)
    if pitch["fit"] < MIN_PITCH_FIT:
        raise BackgroundPitchError(f"saha arka plana oturmadı (uyum %{100 * pitch['fit']:.0f})")
    print(f"[Önemli Anlar] Saha oturdu (uyum %{100 * pitch['fit']:.0f}); kamera maç boyunca izleniyor...", flush=True)
    track = track_camera(video_path, pano)
    if len(track["times"]) < MIN_COVERAGE * max(1, int(track["tried"])):
        raise BackgroundPitchError(f"kameranın yönü maçın çoğunda bulunamadı ({len(track['times'])}/{int(track['tried'])})")
    out = {**track, "pitch": pitch["pitch"], "fit": np.array(pitch["fit"])}
    np.savez(cache_path, key=np.array(key), **out)
    return out
