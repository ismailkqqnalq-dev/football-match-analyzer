"""
Maç sonu gözetimsiz takım/diğer etiketi düzeltici (config.TEAM_RELABEL_ENABLED, varsayılan KAPALI).

Tespit modeli koyu formalı oyuncuları sık sık "referee" sanıyor. Burada analiz sırasında toplanan
küçük oyuncu kesitleriyle iki takım maç bitince baştan bulunur:
    1) renk + hazır ağırlıklı ResNet18 özetiyle iki dengeli takım tohumu (azınlık kümeler soyulur),
    2) iki turlu öz-etiketleme, ardından iz boyunca Viterbi (numara kayarsa iz ikiye bölünür),
    3) iki takıma da uymayan ve sahada aynı anda az görülen izler "Other" (hakem/kaleci/kenar).
Ürüne yalnız iki takımdan birine bağlanan satırlar yazılır; "Other" eski etiketi değiştirmez. Hakem satırları da
ancak maçta sahte hakem varsa (saha içinde aynı anda birden çok "hakem") takıma çevrilir.

Sayısal yöntem ve sabitler 6 ayar maçında seçilip donduruldu; 6 görülmemiş maçta takım doğruluğu
%72 -> %97,3 (sınav 540p videodan, top çevresindeki kesitlerle yapıldı). Sabitleri değiştirmek o ölçümü geçersiz kılar.
"""

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize

from config import config

SEED = 42
OOD_JOINT_THR = 4.0             # "diğer" adayı: birleşik (görüntü + renk) aykırılık puanı
OOD_COL_THR = 2.0               # ... ve yalnız renk aykırılık puanı
MAX_ON_PITCH_OTHER_SHARE = 0.09
MAX_CONCURRENT_P95 = 3.5        # "diğer" kümesi aynı karede en çok bu kadar kişi olabilir
VITERBI_PENALTY = 5.0
VITERBI_GAP_FRAMES = 15         # iki kesit arası bu kadar kareyse takım değiştirme cezası yarıya iner
RECALIB_REF_DOM_SHARE = 0.65
MAX_PLAYERS_PER_TEAM = 11

# Bundan az veriyle yöntem denenmez (sınanan maçlarda ~100 bin kesit, binlerce iz vardı)
MIN_CROPS = 1000
MIN_TRACKS = 30                 # en az 5 kesiti olan iz sayısı

# Saha içinde tek orta hakem olur. Çizgilerden bu kadar içeride görülen "hakem" sayısının kare ortancası sınıra
# ulaşmıyorsa dedektör hakemi doğru buluyor demektir ve hakem satırlarına dokunulmaz.
REFEREE_LINE_MARGIN_M = 3.0
MIN_FALSE_REFEREE_MEDIAN = 2

TEAMS = ["Team A", "Team B"]
_SWAP = {"Team A": "Team B", "Team B": "Team A"}
_TABLE_COLUMNS = ["frame_idx", "track_id", "class_name", "team", "bbox_y1", "bbox_y2", "on_pitch"]
_EXPORT_COLUMNS = _TABLE_COLUMNS + ["pitch_x", "pitch_y"]

Labels = Dict[Tuple[int, str], Tuple[str, str]]  # (kare, iz) -> (team, class_name)


class CropCollector:
    """Her `stride` işlenen karede bir, görülen bütün kişilerin 48x24 BGR kesitini saklar."""

    def __init__(self, stride: Optional[int] = None, max_crops: Optional[int] = None):
        self.stride = max(1, int(stride or config.TEAM_RELABEL_SAMPLE_STRIDE))
        self.max_crops = max(1, int(max_crops or config.TEAM_RELABEL_MAX_CROPS))
        self._n_frames = 0
        self._samples: List[tuple] = []  # örneklenen kare başına (kare, iz numaraları, kesitler)
        self.count = 0

    def add(self, frame_idx: int, dets: List[Dict], frame: np.ndarray) -> None:
        self._n_frames += 1
        if (self._n_frames - 1) % self.stride:
            return
        tids, crops = [], []
        for det in dets:
            if det.get("track_id") is None or det.get("is_predicted") or det.get("class_name") == config.BALL_CLASS_NAME:
                continue
            x1, y1, x2, y2 = (max(0, int(round(v))) for v in det["bbox"])
            crop = frame[y1:y2, x1:x2]
            if crop.size:
                tids.append(int(det["track_id"]))
                crops.append(cv2.resize(crop, (24, 48), interpolation=cv2.INTER_AREA))
        self._samples.append((int(frame_idx), np.array(tids, dtype=np.int64),
                              np.array(crops, dtype=np.uint8).reshape(-1, 48, 24, 3)))
        self.count += len(tids)
        while self.count > self.max_crops and len(self._samples) > 1:  # bütün maça yayılı kalsın
            del self._samples[1::2]
            self.stride *= 2
            self.count = sum(len(s[1]) for s in self._samples)

    def arrays(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(kesitler, kare numaraları, iz numaraları)"""
        if not self.count:
            return np.zeros((0, 48, 24, 3), np.uint8), np.zeros(0, np.int64), np.zeros(0, np.int64)
        crops = np.concatenate([s[2] for s in self._samples])
        frames = np.concatenate([np.full(len(s[1]), s[0], dtype=np.int64) for s in self._samples])
        return crops, frames, np.concatenate([s[1] for s in self._samples])


# ---------------------------------------------------------------- özellikler
def _embed(crops: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    """ImageNet ağırlıklı ResNet18'in ara katman özeti (gövde + şort, 2x1 havuz)."""
    import torch
    import torchvision

    net = torchvision.models.resnet18(weights="DEFAULT")
    net = torch.nn.Sequential(
        *list(net.children())[:-3], torch.nn.AdaptiveAvgPool2d((2, 1)), torch.nn.Flatten()
    ).eval()
    cuda = torch.cuda.is_available()
    dev, dtype = ("cuda", torch.float16) if cuda else ("cpu", torch.float32)
    net = net.to(dev).to(dtype)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev, dtype=dtype)[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=dev, dtype=dtype)[:, None, None]
    out = []
    with torch.no_grad():
        for i in range(0, len(crops), batch_size):
            x = torch.from_numpy(crops[i:i + batch_size][:, :, :, ::-1].copy()).to(dev)
            x = x.permute(0, 3, 1, 2).to(dtype) / 255.0
            x = torch.nn.functional.interpolate(x, (128, 64), mode="bilinear", align_corners=False)
            out.append(net((x - mean) / std).float().cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float32)


def _tone(lab: np.ndarray) -> np.ndarray:
    """LAB -> ışığa az duyarlı ton (bkz. TeamClassifier._tone_feature ile aynı fikir)."""
    lum = lab[:, 0:1]
    scale = 160.0 / (lum + 40.0)
    return np.concatenate([
        12.0 * np.log((lum + 10.0) / 10.0), (lab[:, 1:2] - 128.0) * scale, (lab[:, 2:3] - 128.0) * scale,
    ], axis=1)


def _band_features(crops: np.ndarray) -> np.ndarray:
    """Dört yatay bandın log-oran renkleri (17 boyut)."""
    pix = crops.astype(np.float32) + 4.0
    edge = np.concatenate([pix[:, 4:40, :2].reshape(len(pix), -1, 3), pix[:, 4:40, -2:].reshape(len(pix), -1, 3)], axis=1)
    edge = np.median(edge, axis=1)
    cols = []
    for y0, y1 in ((9, 15), (15, 22), (24, 31), (36, 44)):
        p = np.median(pix[:, y0:y1, 8:17].reshape(len(pix), -1, 3), axis=1)
        cols += [
            np.log(p[:, 2] / p[:, 1]),
            np.log(p[:, 0] / p[:, 1]),
            0.5 * np.log(p[:, 1] / edge[:, 1]),
            0.35 * np.log(p.mean(axis=1) / 60.0),
        ]
    cols += [0.5 * np.log(edge[:, 2] / edge[:, 1])]
    return np.nan_to_num(np.stack(cols, axis=1)).astype(np.float32)


def _is_green(pix: np.ndarray) -> np.ndarray:
    return (pix[:, :, 1] > pix[:, :, 2] + 12.0) & (pix[:, :, 1] > pix[:, :, 0] + 10.0)


def _weighted_mean(values: np.ndarray, mask: np.ndarray):
    w = mask.astype(np.float32)[:, :, None]
    total = np.maximum(w.sum(axis=1), 1.0)
    return (values * w).sum(axis=1) / total, w, total


def _color_features(crops: np.ndarray) -> np.ndarray:
    """Çim maskeli gövde/şort LAB + ton + bant renkleri (41 boyut)."""
    n = len(crops)
    torso = crops[:, 7:23, 5:19, :]
    shorts = crops[:, 24:34, 6:18, :]
    edges = np.concatenate([crops[:, 4:40, :2, :], crops[:, 4:40, -2:, :]], axis=2)
    t_flat = torso.reshape(n, -1, 3).astype(np.float32)
    s_flat = shorts.reshape(n, -1, 3).astype(np.float32)
    bg_med = np.median(edges.reshape(n, -1, 3).astype(np.float32), axis=1)

    t_green = _is_green(t_flat)
    t_fg = (~t_green) & (np.abs(t_flat - bg_med[:, None, :]).sum(axis=2) > 25.0)
    t_fg_cnt = t_fg.sum(axis=1)
    t_mask = np.where(
        (t_fg_cnt >= 20)[:, None],
        t_fg,
        np.where(((~t_green).sum(axis=1) >= 20)[:, None], ~t_green, np.ones_like(t_fg)),
    )
    s_green = _is_green(s_flat)
    s_mask = np.where(((~s_green).sum(axis=1) >= 12)[:, None], ~s_green, np.ones_like(s_green))

    def to_lab(img, width):
        return cv2.cvtColor(img.reshape(-1, width, 3), cv2.COLOR_BGR2LAB).reshape(n, -1, 3).astype(np.float32)

    torso_lab, short_lab = to_lab(torso, 14), to_lab(shorts, 12)
    bg_lab_med = np.median(to_lab(edges, 4), axis=1)

    t_mean, tw, tw_sum = _weighted_mean(torso_lab, t_mask)
    t_std = np.sqrt(np.maximum((((torso_lab - t_mean[:, None, :]) ** 2) * tw).sum(axis=1) / tw_sum, 0.0))
    t_bgr = (t_flat * tw).sum(axis=1) / tw_sum
    t_nrgb = t_bgr / (t_bgr.sum(axis=1, keepdims=True) + 1e-3)
    s_mean = _weighted_mean(short_lab, s_mask)[0]

    t_l = np.where(t_mask, torso_lab[:, :, 0], np.nan)
    t_l_p20 = np.nan_to_num(np.nanpercentile(t_l, 20, axis=1, keepdims=True), nan=128.0)
    t_l_p80 = np.nan_to_num(np.nanpercentile(t_l, 80, axis=1, keepdims=True), nan=128.0)
    t_fg_frac = (t_fg_cnt / float(t_flat.shape[1])).astype(np.float32)[:, None]

    extra = np.concatenate([
        t_mean, t_std, _tone(t_mean), t_mean - bg_lab_med, t_nrgb, s_mean, _tone(s_mean),
        t_l_p20, t_l_p80, t_fg_frac,
    ], axis=1).astype(np.float32)
    return np.nan_to_num(np.hstack([_band_features(crops), extra])).astype(np.float32)


def _white_balanced_tone(crops: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """Çime göre (500 karelik pencerede) beyaz dengesi yapılmış üst gövde + şort tonu (6 boyut)."""
    n = len(crops)
    pix = crops.astype(np.float32)
    edge = np.concatenate([pix[:, 6:38, :2, :], pix[:, 6:38, -2:, :]], axis=2).reshape(n, -1, 3)
    edge_med = np.median(edge, axis=1)

    blocks, block_of = np.unique((frames // 500).astype(np.int64), return_inverse=True)
    green = (edge_med[:, 1] > edge_med[:, 2] + 5.0) & (edge_med[:, 1] > edge_med[:, 0] + 5.0)
    global_grass = np.median(edge_med[green], axis=0) if green.sum() > 50 else np.median(edge_med, axis=0)
    grass = np.zeros((len(blocks), 3), dtype=np.float32)
    for i in range(len(blocks)):
        m = (block_of == i) & green
        grass[i] = np.median(edge_med[m], axis=0) if m.sum() >= 20 else global_grass
    scale = np.array([75.0, 125.0, 85.0], dtype=np.float32) / np.maximum(grass[block_of], 15.0)

    def tone_of(y0, y1):
        bgr = np.median(pix[:, y0:y1, 7:17, :].reshape(n, -1, 3), axis=1)
        bgr = np.clip(bgr * scale, 0, 255).astype(np.uint8)
        return _tone(cv2.cvtColor(bgr.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(n, 3).astype(np.float32))

    return np.hstack([tone_of(8, 18), 0.5 * tone_of(25, 34)]).astype(np.float32)


# ---------------------------------------------------------------- kümeleme adımları
def _track_median(X: np.ndarray, tid: np.ndarray):
    """(iz numaraları, kesit -> iz sırası, iz başına kesit sayısı, iz başına medyan özellik)"""
    order = np.argsort(tid, kind="mergesort")
    tracks, starts, counts = np.unique(tid[order], return_index=True, return_counts=True)
    X_s = X[order]
    medians = np.empty((len(tracks), X.shape[1]), dtype=np.float32)
    for i, (s, c) in enumerate(zip(starts, counts)):
        medians[i] = np.median(X_s[s:s + c], axis=0)
    return tracks, np.unique(tid, return_inverse=True)[1], counts, medians


def _viterbi(probs: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """Bir izin kesit olasılıklarından takım yolu (0/1); takım değiştirmek ceza öder."""
    n = len(probs)
    if n <= 1:
        return (probs >= 0.5).astype(np.int8)
    p = np.clip(probs, 1e-4, 1.0 - 1e-4)
    cost = np.stack([np.minimum(-np.log(1.0 - p), 3.0), np.minimum(-np.log(p), 3.0)], axis=1)
    dp = cost[0].astype(np.float64)
    back = np.zeros((n, 2), dtype=np.int8)
    gaps = np.diff(frames)
    for i in range(1, n):
        penalty = VITERBI_PENALTY * (0.5 if gaps[i - 1] >= VITERBI_GAP_FRAMES else 1.0)
        prev0, prev1 = dp[0], dp[1]
        from1, from0 = prev1 + penalty, prev0 + penalty
        back[i, 0] = 1 if from1 < prev0 else 0
        back[i, 1] = 0 if from0 < prev1 else 1
        dp = np.array([min(from1, prev0) + cost[i, 0], min(from0, prev1) + cost[i, 1]], dtype=np.float64)
    path = np.empty(n, dtype=np.int8)
    path[-1] = 0 if dp[0] <= dp[1] else 1
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path


def _viterbi_all(probs: np.ndarray, frames: np.ndarray, tid: np.ndarray) -> np.ndarray:
    order = np.lexsort((frames, tid))
    _, starts, counts = np.unique(tid[order], return_index=True, return_counts=True)
    out = np.empty(len(tid), dtype=np.int8)
    for s, c in zip(starts, counts):
        idx = order[s:s + c]
        out[idx] = _viterbi(probs[idx], frames[idx])
    return out


def _team_seeds(X, valid, count, frame_weight, n_frames, min_share=0.22, max_peels=4):
    """
    İki dengeli küme bulana kadar azınlık kümeyi (hakem, yelekli) soyan 2-means.
    Dönüş: (kullanılan izler, iz başına taraf payı (+: küme 0), küme 0'a uzaklık, küme 1'e uzaklık)
    """
    def fit(idx):
        scaler = StandardScaler().fit(X[idx])
        weights = np.minimum(count[idx], 80).astype(np.float64)
        km = KMeans(n_clusters=2, n_init=20, random_state=SEED).fit(scaler.transform(X[idx]), sample_weight=weights)
        return scaler, km, weights

    active = valid.copy()
    for step in range(max_peels + 1):
        idx = np.flatnonzero(active)
        if len(idx) < 30:
            scaler, km, _ = fit(idx)
            break
        scaler, km, w = fit(idx)
        lbl = km.labels_
        wf0, wf1 = frame_weight[idx[lbl == 0]].sum(), frame_weight[idx[lbl == 1]].sum()
        wt0, wt1 = w[lbl == 0].sum(), w[lbl == 1].sum()
        total = wf0 + wf1 + 1e-9
        smallest = min(wf0 / total, wf1 / total, wt0 / (wt0 + wt1 + 1e-9), wt1 / (wt0 + wt1 + 1e-9))
        per0, per1 = wf0 / n_frames, wf1 / n_frames
        if step == max_peels or not (smallest < min_share or min(per0, per1) < 0.30 * max(per0, per1)):
            break
        active[idx[lbl == (0 if wf0 < wf1 else 1)]] = False
    X_s = scaler.transform(X)
    d0 = np.linalg.norm(X_s - km.cluster_centers_[0], axis=1)
    d1 = np.linalg.norm(X_s - km.cluster_centers_[1], axis=1)
    return active, (d1 - d0) / (d0 + d1 + 1e-6), d0, d1


def _rare_clusters(people: pd.DataFrame, tracks: np.ndarray, candidate: np.ndarray, track_Z: np.ndarray) -> np.ndarray:
    """Aykırı adaylardan, aynı karede az kişiyle görülen görünüm kümelerini "diğer" sayar (takım kalabalıktır)."""
    idx = np.flatnonzero(candidate)
    if len(idx) < 10:
        return candidate.copy()
    k = min(6, max(2, len(idx) // 15))
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(track_Z[idx])
    keep = np.zeros(len(tracks), dtype=bool)
    on_pitch = people[people["_on_p"]]
    for c in range(k):
        sub = idx[km.labels_ == c]
        rows = on_pitch[on_pitch["_tid"].isin(set(tracks[sub].tolist()))]
        p95 = float(np.quantile(rows.groupby("frame_idx")["_tid"].nunique().to_numpy(), 0.95)) if len(rows) else 0.0
        if p95 <= MAX_CONCURRENT_P95:
            keep[sub] = True
    return keep


def _outlier_score(track_feat: np.ndarray, core0: np.ndarray, core1: np.ndarray) -> np.ndarray:
    """İki takım çekirdeğinden en yakınına uzaklığın, çekirdeğin kendi saçılımına göre z-puanı."""
    d = track_feat.shape[1]
    d0, d1 = (np.sqrt(np.maximum(LedoitWolf().fit(track_feat[m]).mahalanobis(track_feat), 0.0) / d)
              for m in (core0, core1))
    core = np.concatenate([d0[core0], d1[core1]])
    med = float(np.median(core))
    mad = float(np.median(np.abs(core - med))) * 1.4826 + 1e-6
    return (np.minimum(d0, d1) - med) / mad


def _classify_crops(crops: np.ndarray, frames: np.ndarray, tid: np.ndarray,
                    people: pd.DataFrame, n_frames: int) -> np.ndarray:
    """Kesit başına "Team A" / "Team B" / "Other"."""
    color, emb = _color_features(crops), _embed(crops)
    wb = _white_balanced_tone(crops, frames)

    # 1) İz özellikleri (arka plan/tribün kanalları hariç saf oyuncu rengi)
    rng = np.random.default_rng(SEED)
    seed_feat = color[:, list(range(0, 16)) + list(range(17, 26)) + list(range(29, 41))]
    tracks, inv, count, track_X = _track_median(seed_feat, tid)
    meta = people.groupby("_tid").agg(on_p=("_on_p", "mean"), bh=("_bh", "median")).reindex(tracks)
    height = meta["bh"].fillna(meta["bh"].median()).to_numpy()
    on_p = meta["on_p"].fillna(1.0).to_numpy()
    height_med = float(np.median(height[count >= 5])) if (count >= 5).any() else float(np.median(height))
    w_on = people[people["_on_p"]].groupby("_tid")["frame_idx"].size().reindex(tracks).fillna(0).to_numpy(dtype=np.float64)
    w_all = people.groupby("_tid")["frame_idx"].size().reindex(tracks).fillna(0).to_numpy(dtype=np.float64)
    frame_weight = w_all if w_on.sum() < 0.25 * w_all.sum() else w_on

    valid = (count >= 5) & (height >= 0.70 * height_med) & (height <= 1.30 * height_med)
    if (valid & (on_p >= 0.5)).sum() >= 60:
        valid = valid & (on_p >= 0.5)
    if valid.sum() < 40:
        valid = count >= 3

    # 2) İki dengeli takım tohumu
    active, margin, d0, d1 = _team_seeds(track_X, valid, count, frame_weight, n_frames)
    m0, m1 = active & (margin > 0), active & (margin < 0)
    seed0 = m0 & (margin >= np.quantile(margin[m0], 0.40)) & (d0 <= np.quantile(d0[m0], 0.70))
    seed1 = m1 & (margin <= np.quantile(margin[m1], 0.60)) & (d1 <= np.quantile(d1[m1], 0.70))

    # 3) İki turlu öz-etiketleme
    full = np.hstack([emb, np.repeat(color[:, :17], 4, axis=1), np.repeat(wb, 2, axis=1)])
    sample = rng.choice(len(full), min(30000, len(full)), replace=False)
    scaler = StandardScaler().fit(full[sample])
    for _ in range(2):
        seed = np.full(len(tracks), -1, dtype=int)
        seed[seed0], seed[seed1] = 0, 1
        idx0, idx1 = np.flatnonzero(seed[inv] == 0), np.flatnonzero(seed[inv] == 1)
        n_per = min(5000, len(idx0), len(idx1))
        sel = np.concatenate([rng.choice(idx0, n_per, replace=False), rng.choice(idx1, n_per, replace=False)])
        y = np.concatenate([np.zeros(n_per, dtype=int), np.ones(n_per, dtype=int)])
        clf = LogisticRegression(C=0.003, max_iter=500).fit(scaler.transform(full[sel]), y)
        probs = np.empty(len(full), dtype=np.float32)
        for i in range(0, len(full), 32768):
            probs[i:i + 32768] = clf.predict_proba(scaler.transform(full[i:i + 32768]))[:, 1]
        track_p = np.zeros(len(tracks), dtype=np.float64)
        np.add.at(track_p, inv, probs)
        track_p /= count
        seed0, seed1 = active & (track_p <= 0.12), active & (track_p >= 0.88)

    # 4) İz boyunca takım yolu
    path = _viterbi_all(probs, frames, tid)

    # 5) İki aşamalı aykırı ayıklama ("Other" = hakem / kaleci / kenardaki)
    emb_n = normalize(emb)
    Z_e = StandardScaler().fit_transform(PCA(n_components=24, random_state=SEED).fit(emb_n[sample]).transform(emb_n))
    C = StandardScaler().fit_transform(seed_feat)
    Z_c = StandardScaler().fit_transform(PCA(n_components=12, random_state=SEED).fit(C[sample]).transform(C))
    track_Z = _track_median(np.hstack([Z_e, Z_c]).astype(np.float32), tid)[3]
    track_Zc = _track_median(Z_c.astype(np.float32), tid)[3]

    c0, c1 = active & (track_p <= 0.10), active & (track_p >= 0.90)
    z_color = _outlier_score(track_Zc, c0, c1)
    clean = (count >= 5) & (on_p >= 0.5) & (z_color <= 1.8)
    core0, core1 = clean & (track_p <= 0.06), clean & (track_p >= 0.94)
    z_joint = _outlier_score(track_Z, core0 if core0.sum() >= 40 else c0, core1 if core1.sum() >= 40 else c1)

    other = _rare_clusters(people, tracks, (z_joint >= OOD_JOINT_THR) & (z_color >= OOD_COL_THR), track_Z)
    total = frame_weight.sum() + 1e-9
    if frame_weight[other].sum() / total > MAX_ON_PITCH_OTHER_SHARE:  # fiziksel tavan: en aykırılar kalır
        idx = np.flatnonzero(other)
        idx = idx[np.argsort(-z_joint[idx])]
        keep = int(np.searchsorted(np.cumsum(frame_weight[idx]) / total, MAX_ON_PITCH_OTHER_SHARE))
        other = np.zeros_like(other)
        other[idx[:keep]] = True

    return np.where(other[inv], "Other", np.where(path == 0, "Team A", "Team B"))


# ---------------------------------------------------------------- tabloya yazım
def relabel(crops: np.ndarray, frames: np.ndarray, tid: np.ndarray, table: pd.DataFrame) -> pd.DataFrame:
    """
    `table`: tracking_data satırları (frame_idx, track_id, class_name, team, bbox_y1, bbox_y2, on_pitch).
    Dönüş: kişi satırlarının `team` ("Team A"/"Team B"/"Other") ve `class_name`
    ("player"/"goalkeeper"/"referee"/"other") sütunları düzeltilmiş kopya. A/B adları girdiden bağımsızdır.
    """
    frames, tid = np.asarray(frames, dtype=np.int64), np.asarray(tid, dtype=np.int64)
    tid_num = pd.to_numeric(table.loc[table["class_name"] != config.BALL_CLASS_NAME, "track_id"], errors="coerce").dropna()
    rows = table.loc[tid_num.index]
    people = pd.DataFrame({
        "frame_idx": rows["frame_idx"].astype(np.int64),
        "_tid": tid_num.astype(np.int64),
        "_bh": (rows["bbox_y2"] - rows["bbox_y1"]).astype(np.float32),
        "_on_p": rows["on_pitch"].eq(True),
        "_is_ref": rows["class_name"].eq("referee"),
        "_team": rows["team"].fillna("None").astype(str),
        "_cls": rows["class_name"].fillna("player").astype(str),
    }, index=rows.index)
    n_frames = max(1, int(people["frame_idx"].nunique()))
    crop_label = _classify_crops(crops, frames, tid, people, n_frames)

    # İz (ve takım değiştiren izin parçaları) -> etiket
    order = np.lexsort((frames, tid))
    tracks, starts, counts = np.unique(tid[order], return_index=True, return_counts=True)
    label_s, frame_s = crop_label[order], frames[order]
    first = {int(t): label_s[s] for t, s in zip(tracks, starts)}
    mapped = people["_tid"].map(first)
    for t, s, c in zip(tracks, starts, counts):
        labels = label_s[s:s + c]
        for i in np.flatnonzero(labels[1:] != labels[:-1]) + 1:
            mapped.loc[(people["_tid"] == t) & (people["frame_idx"] >= frame_s[s + i])] = labels[i]

    # Kesiti olmayan izler: eski A/B adı yeni adlara hizalanır
    old = people["_team"]
    both = mapped.isin(TEAMS) & old.isin(TEAMS)
    aligned = old.replace(_SWAP) if (mapped[both] != old[both]).sum() > (mapped[both] == old[both]).sum() else old
    final = mapped.fillna(aligned.where(aligned.isin(TEAMS), "Other"))

    # Kesiti olmayan hakem izleri: kesitli hakem izlerinin çoğu tek takıma döndüyse o takıma (en çok 11)
    ref_share = people.groupby("_tid")["_is_ref"].mean()
    was_ref = [first[int(t)] for t in tracks if ref_share.get(int(t), 0.0) >= 0.5]
    if len(was_ref) >= 15:
        for team in TEAMS:
            if was_ref.count(team) / len(was_ref) >= RECALIB_REF_DOM_SHARE:
                cand = mapped.isna() & (old == "Referee") & people["_on_p"]
                present = (final == team).groupby(people["frame_idx"]).transform("sum")
                rank = cand.groupby(people["frame_idx"]).cumsum()
                final = final.mask(cand & ((present + rank) <= MAX_PLAYERS_PER_TEAM), team)
                break

    cls = people["_cls"]
    cls = cls.where(cls.isin(["goalkeeper", "referee"]), "other").where(~final.isin(TEAMS), "player")
    out = table.copy()
    out["team"] = out["team"].astype(object)
    out.loc[people.index, "team"] = final.to_numpy()
    out.loc[people.index, "class_name"] = cls.to_numpy()
    return out


def _has_false_referees(table: pd.DataFrame) -> bool:
    """Saha içinde aynı anda birden çok "hakem" mi görünüyor? (koyu formalı oyuncular hakem sanılıyor)"""
    m = REFEREE_LINE_MARGIN_M
    inside = (table["class_name"].eq("referee")
              & pd.to_numeric(table["pitch_x"], errors="coerce").between(m, config.PITCH_LENGTH_M - m)
              & pd.to_numeric(table["pitch_y"], errors="coerce").between(m, config.PITCH_WIDTH_M - m))
    per_frame = inside.groupby(table["frame_idx"]).sum()
    return bool(len(per_frame)) and per_frame.median() >= MIN_FALSE_REFEREE_MEDIAN


def _product_labels(table: pd.DataFrame, fixed: pd.DataFrame) -> Labels:
    """
    `relabel` çıktısını ürünün diline çevirir; yalnız iki takımdan birine bağlanan satırlar değişir.
    "Other" kararı eski etiketi değiştirmez: o kümede hakemle birlikte kaleciler de var, hangisi olduğu bilinmiyor.
    Hakem satırı yalnız maçta sahte hakem varsa takıma çevrilir (`_has_false_referees`), yoksa gerçek hakem
    takıma yazılırdı. Dedektörün kaleci dediği satırlara dokunulmaz. A/B adları eskisiyle aynı kalır.
    """
    person = (table["class_name"] != config.BALL_CLASS_NAME) & (table["class_name"] != "goalkeeper")
    person &= pd.to_numeric(table["track_id"], errors="coerce").notna()
    old, new = table.loc[person, "team"], fixed.loc[person, "team"]
    both = old.isin(TEAMS) & new.isin(TEAMS)
    if (old[both] != new[both]).sum() > (old[both] == new[both]).sum():
        new = new.replace(_SWAP)

    sizes = new[new.isin(TEAMS)].value_counts()
    share = sizes.min() / sizes.sum() if len(sizes) == 2 else 0.0
    if share < config.TEAM_CLASSIFIER_MIN_TEAM_SHARE:
        raise ValueError(f"iki takım ayrışmadı (küçük takım payı %{100 * share:.0f})")

    usable = new.isin(TEAMS)
    if not _has_false_referees(table):
        usable &= table.loc[person, "class_name"].ne("referee") & old.ne("Referee")

    labels: Labels = {}  # yalnız değişen satırlar
    changed = new.index[usable & (new.ne(old) | table.loc[person, "class_name"].ne("player"))]
    for frame_idx, track_id, team in zip(table.loc[changed, "frame_idx"], table.loc[changed, "track_id"], new[changed]):
        labels[int(frame_idx), str(int(float(track_id)))] = (team, "player")
    return labels


def apply_labels(dets: List[Dict], frame_idx: int, labels: Labels) -> List[Dict]:
    """Çıktı videosunun kare kayıtlarına düzeltilmiş etiketi yazar."""
    for det in dets:
        label = labels.get((int(frame_idx), str(det.get("track_id"))))
        if label is not None and det.get("class_name") != "goalkeeper":
            det["team"], det["class_name"] = label
    return dets


def relabel_export(collector: CropCollector, exporter, csv_path: Optional[str], sql_path: Optional[str],
                   splits: Optional[Dict] = None) -> Labels:
    """
    Dışa aktarılmış CSV/SQLite ve bellekteki kayıtların takım etiketlerini düzeltir.
    Herhangi bir nedenle olmazsa hiçbir şeye dokunmaz, tek satır uyarı yazar ve boş sözlük döner.
    """
    try:
        crops, frames, tid = collector.arrays()
        for old_id, parts in (splits or {}).items():  # takım kümelemesinin böldüğü izler yeni numarayı taşır
            original = tid == int(old_id)
            for start, new_id in parts:
                tid[original & (frames >= start)] = new_id
        enough = int((np.unique(tid, return_counts=True)[1] >= 5).sum())
        if len(crops) < MIN_CROPS or enough < MIN_TRACKS:
            raise ValueError(f"kesit az ({len(crops)} kesit, {enough} iz)")

        if csv_path:
            table = pd.read_csv(csv_path, usecols=_EXPORT_COLUMNS, low_memory=False)
        else:
            import sqlite3

            conn = sqlite3.connect(sql_path)
            try:
                table = pd.read_sql_query(
                    f'SELECT {", ".join(_EXPORT_COLUMNS)} FROM "{config.EXPORT_SQL_TABLE_NAME}"', conn)
            finally:
                conn.close()
        fixed = relabel(crops, frames, tid, table)
        labels = _product_labels(table, fixed)
        exporter.relabel_rows(labels, csv_path, sql_path)
    except Exception as exc:
        reason = " ".join(str(exc).split())[:200] or type(exc).__name__
        print(f"[Takım Düzeltme] UYARI: uygulanamadı, eski etiketler korundu: {reason}")
        return {}
    print(f"[Takım Düzeltme] {len(crops)} kesit; {len(labels)} satırın takımı düzeltildi.")
    return labels
