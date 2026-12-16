"""
tv_ball_track.py
----------------
Tribün / TV açısı videoları için **görüntü üzerinde** (piksel) top takibi ve pas anı tespiti.
Saha kalibrasyonu (metre) gerektirmez; "tek video, iki yöntem" kararının görüntü tarafıdır.

Adımlar:
1. ``track_ball``: her karedeki top adaylarından (dedektör çıktısı, kare başına birden çok aday)
   dinamik programlamayla tek bir en iyi yol seçer. Güveni yüksek aday puan kazandırır;
   önceki seçime fiziksel olarak ulaşılabilen aday devamlılık puanı alır; ani uzak sıçrama
   cezalandırılır. Kısa boşluklar doğrusal ara doldurulur.
2. ``estimate_camera_shift`` / ``compensate``: kamera dönüşünü (faz korelasyonu) toptan çıkarır;
   kamera dönünce top ekranda "yön değiştirmiş" görünmesin.
3. ``detect_pass_moments``: kamera düzeltmeli top yolunda yön kırılması (>= ``PASS_MIN_ANGLE_DEG``)
   ya da ani hızlanma ve ardından >= ``PASS_MIN_TRAVEL_PX`` yol = topun ayaktan çıktığı an.

Ölçüm (2026-12-16, Rochdale–Boston CC BY tribün çekimi, 10 dk, kullanıcı 95 pas işaretledi,
±1,5 sn): ilk 5 dk'da ayar, son 5 dk'da sınav 31/43 pas + 14 yanlış alarm; 10 dk toplam
69/95 + 24 yanlış (eski boru hattı aynı klipte 9/95). Değerler yaklaşıktır; video türüne ve
top modeline göre yeniden ölçülmelidir ("sıfır uydurma").
"""

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# --- Top takibi (dinamik programlama) ---
TRACK_TAU = 0.7          # bu güvenin üstündeki aday kendi başına puan kazandırır (ln(conf/TAU))
TRACK_CONT_BONUS = 1.0   # önceki seçime ulaşılabilir aday için devamlılık puanı
TRACK_START_PENALTY = 1.0  # her yeni yol parçası için ceza
TRACK_EXCESS_COST = 0.05   # ulaşılabilir mesafeyi aşan her piksel için ceza
TRACK_GAP_COST = 0.1       # atlanan her adım için ceza
TRACK_MAX_GAP = 4          # en fazla bu kadar adım boşluk köprülenir (ve ara doldurulur)
TRACK_R0_PX = 12.0         # adım başına sabit tolerans
TRACK_VMAX_PX = 40.0       # adım başına ulaşılabilir en büyük yol (30 adım/sn'de ~1200 px/sn)

# --- Pas anı ---
PASS_WINDOW_STEPS = 8      # önce/sonra bakılan adım (30 adım/sn'de 0,27 sn)
PASS_MIN_TRAVEL_PX = 100.0  # sonraki pencerede topun en az gideceği yol
PASS_MIN_ANGLE_DEG = 45.0
PASS_ACCEL_RATIO = 2.5
PASS_MERGE_STEPS = 30      # bu kadar adım içindeki ardışık tetiklenmeler tek olaydır

Candidates = Sequence[np.ndarray]  # her adım için (n, 3) dizisi: x, y, conf


def track_ball(cands: Candidates) -> Dict[int, Tuple[float, float, str]]:
    """Adım başına adaylardan en iyi top yolunu seçer.

    Dönüş: ``{adım: (x, y, tür)}``; tür ``"det"`` (seçilen aday) ya da ``"interp"`` (ara doldurma).
    Top bulunamayan adımlar sözlükte yer almaz.
    """
    T = len(cands)
    f: List[np.ndarray] = [np.zeros(0)] * T
    back: List[list] = [[] for _ in range(T)]
    best_val, best_ptr = 0.0, (-1, -1)
    for t in range(T):
        c = np.asarray(cands[t], dtype=float).reshape(-1, 3)
        n = len(c)
        if n:
            e = np.log(np.maximum(c[:, 2], 1e-6) / TRACK_TAU)
            val = e - TRACK_START_PENALTY + best_val
            bk = [best_ptr] * n
            for dt in range(1, TRACK_MAX_GAP + 1):
                tp = t - dt
                if tp < 0:
                    break
                prev = np.asarray(cands[tp], dtype=float).reshape(-1, 3)
                if len(prev) == 0:
                    continue
                d = np.linalg.norm(c[None, :, :2] - prev[:, None, :2], axis=2)
                excess = np.maximum(0.0, d - (TRACK_R0_PX + TRACK_VMAX_PX * dt))
                sc = (f[tp][:, None] + np.where(excess == 0, TRACK_CONT_BONUS, 0.0)
                      - TRACK_EXCESS_COST * excess - TRACK_GAP_COST * (dt - 1))
                i_best = sc.argmax(axis=0)
                v = sc[i_best, np.arange(n)] + e
                for j in np.nonzero(v > val)[0]:
                    val[j] = v[j]
                    bk[j] = (tp, int(i_best[j]))
            f[t] = val
            back[t] = bk
            if val.max() > best_val:
                best_val, best_ptr = float(val.max()), (t, int(val.argmax()))
    chosen = []
    t, j = best_ptr
    while t >= 0:
        chosen.append((t, j))
        t, j = back[t][j]
    chosen.reverse()
    out: Dict[int, Tuple[float, float, str]] = {}
    for t, j in chosen:
        x, y = np.asarray(cands[t], dtype=float).reshape(-1, 3)[j, :2]
        out[t] = (float(x), float(y), "det")
    for (t1, j1), (t2, j2) in zip(chosen, chosen[1:]):
        if 1 < t2 - t1 <= TRACK_MAX_GAP:
            a = np.asarray(cands[t1], dtype=float).reshape(-1, 3)[j1]
            b = np.asarray(cands[t2], dtype=float).reshape(-1, 3)[j2]
            for tt in range(t1 + 1, t2):
                w = (tt - t1) / (t2 - t1)
                out[tt] = (float(a[0] + w * (b[0] - a[0])), float(a[1] + w * (b[1] - a[1])), "interp")
    return out


def estimate_camera_shift(prev_gray: np.ndarray, gray: np.ndarray, scale: int = 4) -> Tuple[float, float]:
    """İki gri kare arasında içeriğin kayması (tam çözünürlük piksel). Faz korelasyonu, 1/scale ölçek."""
    import cv2

    h, w = gray.shape[:2]
    a = cv2.resize(prev_gray, (w // scale, h // scale)).astype(np.float32)
    b = cv2.resize(gray, (w // scale, h // scale)).astype(np.float32)
    win = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(a, b, win)
    return float(dx * scale), float(dy * scale)


def compensate(track: Dict[int, Tuple[float, float, str]], shifts: np.ndarray, T: int) -> np.ndarray:
    """Top yolundan birikimli kamera kaymasını çıkarır. ``shifts[t]`` = t adımında içeriğin kayması.

    Dönüş: (T, 2) dizisi; top olmayan adımlar NaN.
    """
    cum = np.cumsum(np.asarray(shifts, dtype=float).reshape(-1, 2)[:T], axis=0)
    P = np.full((T, 2), np.nan)
    for t, v in track.items():
        if t < len(cum):
            P[t] = np.array(v[:2]) - cum[t]
    return P


def detect_pass_moments(P: np.ndarray) -> List[int]:
    """Kamera düzeltmeli top yolundan pas anlarını (adım indeksleri) döndürür."""
    H = PASS_WINDOW_STEPS
    T = len(P)
    ev = []
    for t in range(H, T - H):
        a, b, d = P[t - H], P[t], P[t + H]
        if np.isnan(a).any() or np.isnan(b).any() or np.isnan(d).any():
            continue
        v1, v2 = b - a, d - b
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if n2 < PASS_MIN_TRAVEL_PX:
            continue
        ang = float(np.degrees(np.arccos(np.clip(v1 @ v2 / (n1 * n2 + 1e-9), -1, 1)))) if n1 > 5 else 180.0
        if ang >= PASS_MIN_ANGLE_DEG or n2 >= PASS_ACCEL_RATIO * max(n1, 1.0):
            ev.append((t, n2))
    groups: List[list] = []
    for e in ev:
        if not groups or e[0] - groups[-1][-1][0] > PASS_MERGE_STEPS:
            groups.append([e])
        else:
            groups[-1].append(e)
    return [max(g, key=lambda e: e[1])[0] for g in groups]


def coverage(track: Dict[int, Tuple[float, float, str]], T: int) -> Optional[float]:
    """Topun konumu bilinen adım oranı; T=0 ise None."""
    return (len([t for t in track if t < T]) / T) if T else None
