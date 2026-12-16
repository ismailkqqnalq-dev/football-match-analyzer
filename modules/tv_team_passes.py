"""
tv_team_passes.py
-----------------
Tribün / TV açısında bulunan pas anlarına **takım**, **karambol** ve **isabet** bilgisi ekler.
Kalibrasyon gerektirmez; her şey görüntü (piksel) üzerinde.

Adımlar:
1. ``torso_color``: oyuncu kutusunun gövde bölgesinin rengi. Oyuncunun hemen yanındaki çimin
   rengi ölçülür ve gövdede ona benzeyen pikseller atılır (güneşli çim sarı görünüp formaya
   karışmasın). Parlaklık düşük ağırlıkla tutulur (beyaz / lacivert formalar ayrılsın).
2. ``fit_team_colors``: yalnızca topa yakın insanların renkleri iki kümeye ayrılır (topun
   yanındakiler neredeyse hep oyuncudur; yedek kulübesi, görevli, seyirci karışmaz).
3. ``classify_moments``: pas anından hemen önceki pencerede topa (kutu kenarı mesafesiyle)
   en yakın oyuncunun takımı oylanır. Topun dibinde iki takımdan da oyuncu olan kareler
   çoğunluktaysa an **karambol** sayılır ve normal pas sayımına girmez.
4. ``pass_outcomes``: bir normal pası atan takım, sonraki normal pası atan takımla aynıysa
   isabetli; farklıysa isabetsiz. Sonraki an karambolse ya da takım bilinmiyorsa belirsiz.

Ölçüm (2026-12-16; ürünün kendi bulduğu pas anları, takımlar elle etiketli; Rochdale 10 dk +
üç CC BY klip 2'şer dk): sayılan paslarda takım 68/70; iki an da gerçek pas olduğunda isabet
kararı 31/32. İsabet kararlarının ~yarısında anlardan biri yanlış alarm (oyun dururken dokunuş,
havadaki top) olduğundan isabet oranı kaba göstergedir. Karambol filtresi etiketli karambollerin
19/29'unu, normal pasların 12/78'ini eler. Örnekler küçüktür; değerler yaklaşıktır.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# --- Gövde rengi ---
GRASS_COLOR_DIST = 18.0   # Lab uzaklığı; yerel çime bundan yakın gövde pikseli atılır (18-28 arası duyarsız)
LIGHTNESS_WEIGHT = 0.5    # L kanalının ağırlığı (0: yalnız renk tonu; beyaz/lacivert ayrımı için >0)

# --- Takım / karambol ---
MIN_PLAYER_HEIGHT_PX = 25
FIT_RADIUS = 2.0          # kümeleme örneği: topa kutu-kenarı mesafesi / boy <= bu
OWNER_RADIUS = 1.0        # pası atan aday: topa mesafe / boy <= bu
SCRAMBLE_RADIUS = 0.5     # bu yakınlıkta iki takımdan oyuncu = karambol karesi
SCRAMBLE_MIN_FRAC = 0.5   # penceredeki karelerin bu oranı karambolse an karambol
WINDOW_BEFORE_SEC = 0.5   # pas anından önceki oylama penceresi

Box = Tuple[float, float, float, float]


def torso_color(lab_img: np.ndarray, box: Box) -> Optional[np.ndarray]:
    """``lab_img`` (OpenCV 8 bit Lab) içinde kutunun gövde rengi -> [L*w, a, b] ya da None."""
    H, W = lab_img.shape[:2]
    a, b, c, d = (int(round(v)) for v in box)
    h, w = d - b, c - a
    if h <= 0 or w <= 0:
        return None
    p = max(4, int(0.15 * w))
    y0, y1 = max(b + int(0.15 * h), 0), min(b + int(0.5 * h), H)
    torso = lab_img[y0:y1, max(a + int(0.2 * w), 0):min(a + int(0.8 * w), W)].reshape(-1, 3).astype(float)
    if len(torso) == 0:
        return None
    ys = slice(y0, min(b + int(0.6 * h), H))
    ring = np.concatenate([lab_img[ys, max(a - p, 0):max(a, 0)].reshape(-1, 3),
                           lab_img[ys, min(c, W):min(c + p, W)].reshape(-1, 3)]).astype(float)
    keep = torso
    if len(ring) > 10:
        grass = np.median(ring, axis=0)
        k = torso[np.linalg.norm(torso - grass, axis=1) > GRASS_COLOR_DIST]
        if len(k) >= max(10, 0.1 * len(torso)):
            keep = k
    med = np.median(keep, axis=0)
    return np.array([med[0] * LIGHTNESS_WEIGHT, med[1], med[2]])


def box_distance(ball_xy: Sequence[float], box: Box) -> float:
    """Topun kutuya (kenarına) uzaklığı / kutu boyu; top kutunun içindeyse 0 (taç, kafa vuruşu)."""
    x1, y1, x2, y2 = box
    dx = max(x1 - ball_xy[0], 0.0, ball_xy[0] - x2)
    dy = max(y1 - ball_xy[1], 0.0, ball_xy[1] - y2)
    return float(np.hypot(dx, dy) / max(y2 - y1, 1e-6))


def fit_team_colors(colors: np.ndarray, iters: int = 50) -> Optional[np.ndarray]:
    """İki kümeli k-ortalama (deterministik başlangıç: en uzak iki nokta). 2x3 merkez ya da None."""
    X = np.asarray(colors, dtype=float)
    if len(X) < 2:
        return None
    c0 = X[np.argmax(np.linalg.norm(X - X.mean(axis=0), axis=1))]
    c1 = X[np.argmax(np.linalg.norm(X - c0, axis=1))]
    C = np.stack([c0, c1])
    for _ in range(iters):
        lbl = np.argmin(np.linalg.norm(X[:, None] - C[None], axis=2), axis=1)
        new = np.stack([X[lbl == k].mean(axis=0) if np.any(lbl == k) else C[k] for k in range(2)])
        if np.allclose(new, C):
            break
        C = new
    return C


def assign_team(color: np.ndarray, centers: np.ndarray) -> int:
    return int(np.argmin(np.linalg.norm(centers - np.asarray(color, dtype=float), axis=1)))


def classify_moments(
    moment_steps: Sequence[int],
    ball: Dict[int, Tuple[float, float]],
    players: Dict[int, List[Tuple[Box, int]]],
    steps_per_sec: float,
) -> List[Tuple[Optional[int], bool]]:
    """Her pas anı için (takım 0/1 ya da None, karambol mu).

    ``ball``: adım -> (x, y); ``players``: adım -> [(kutu, takım)].
    """
    win = max(1, int(round(WINDOW_BEFORE_SEC * steps_per_sec)))
    out = []
    for m in moment_steps:
        votes = [0, 0]
        scramble = n = 0
        for t in range(m - win, m + 1):
            if t not in ball:
                continue
            near = sorted((box_distance(ball[t], bx), tm) for bx, tm in players.get(t, ()))
            near = [x for x in near if x[0] <= OWNER_RADIUS]
            n += 1
            scramble += len({tm for d, tm in near if d <= SCRAMBLE_RADIUS}) >= 2
            if near:
                votes[near[0][1]] += 1
        team = None if votes[0] == votes[1] else int(np.argmax(votes))
        out.append((team, n > 0 and scramble / n >= SCRAMBLE_MIN_FRAC))
    return out


def pass_outcomes(classified: Sequence[Tuple[Optional[int], bool]]) -> List[Optional[bool]]:
    """Her an için isabet: True / False / None (karambol, son an ya da belirsiz)."""
    res: List[Optional[bool]] = []
    for i, (team, scr) in enumerate(classified):
        if scr or team is None or i + 1 >= len(classified):
            res.append(None)
            continue
        nteam, nscr = classified[i + 1]
        res.append(None if (nscr or nteam is None) else team == nteam)
    return res


def team_summary(classified, outcomes) -> dict:
    """Takım başına normal pas / isabetli / isabetsiz sayıları + karambol sayısı."""
    teams = []
    for k in range(2):
        idx = [i for i, (t, s) in enumerate(classified) if t == k and not s]
        teams.append({
            "passes": len(idx),
            "accurate": sum(outcomes[i] is True for i in idx),
            "inaccurate": sum(outcomes[i] is False for i in idx),
        })
    return {
        "normal_passes": sum(1 for t, s in classified if not s and t is not None),
        "scramble_moments": sum(1 for _, s in classified if s),
        "unknown_team": sum(1 for t, s in classified if not s and t is None),
        "teams": teams,
    }
