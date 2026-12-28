"""
tactical_shapes.py
------------------
Klip çizimlerinin taktik hesabı: takım hatları, diziliş, adam markajı ve pas üçgeni.

Çizim yapmaz; `tactical_overlay`in video karelerine taşıdığı konumlarla çalışır. Dizilerin ilk
ekseni oyuncu, ikincisi video karesidir. Derinlik, takımın kendi kale çizgisine uzaklıktır (m).

Ortak ilke: emin olunmayan şey döndürülmez.
"""

from itertools import combinations
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from modules.formation_phases import DUP_DIST_M, GK_MAX_X, LINE_PENALTY, LINE_SIGMA_M, _classify

_OUTFIELD = 10

_DEPTH_WINDOW_SEC = 1.5
_KEEPER_GAP_M = 6.0         # en gerideki tek oyuncu bu kadar kopuksa kaleci sayılır
_SHAPE_MIN_PLAYERS = 6
_SHAPE_MAX_LINES = 4
_SHAPE_MIN_COVERAGE = 0.6   # oyuncuların bu kadarı bir hatta oturmuyorsa takım hat halinde değildir
_LINE_REACH_ENTER_M = 3.5   # hattın ortasından bu kadar uzaktaki oyuncu o hatta sayılmaz
_LINE_REACH_STAY_M = 4.5
_LINE_SEPARATION_M = 5.0    # komşu hat ortalamaları arası
_SHAPE_SWITCH_SEC = 0.7     # yeni hat dağılımı bu kadar sürmeden benimsenmez
_SHAPE_MIN_SEC = 1.0
_SHAPE_HOLD_SEC = 1.0       # hatlar saniyede en fazla bir kez yeniden düzenlenir

_FORMATION_MAX_SPREAD_M = 10.0   # bir hattın en ön ve en gerideki oyuncusu arası
_FORMATION_MIN_SEC = 2.0
_FORMATION_MIN_SHARE = 0.6      # on kişinin göründüğü karelerin bu kadarı aynı dizilişi demeli
_FORMATION_MIN_CONFIDENCE = 0.4  # kalıplar arası paylaşımda kazananın payı; altı "iki arada" demektir

_MARK_ENTER_M = 3.0
_MARK_STAY_M = 4.5
_MARK_WINDOW_SEC = 1.5
_MARK_WINDOW_SHARE = 0.8
_MARK_MAX_HEIGHTS = 3.0     # ayaklar arası ekran uzaklığı, oyuncu boyu cinsinden
_MARK_MIN_SEC = 1.0
_MARK_BRIDGE_SEC = 0.5

_PASS_MIN_M = 4.0
_PASS_MAX_M = 28.0
_PASS_STAY_MAX_M = 32.0
_PASS_THIRD_MAX_M = 22.0
_PASS_CLEAR_M = 2.0         # rakip pas yoluna bundan yakınsa yol kapalı
_PASS_STAY_CLEAR_M = 1.2
_PASS_MIN_ANGLE = 25.0
_PASS_STAY_ANGLE = 15.0
_PASS_HOLD_SEC = 0.4        # topu bundan kısa tutan için şekil kurulmaz
_PASS_GRACE_SEC = 0.3
_PASS_MIN_SEC = 0.6


def smooth_depth(depth: np.ndarray, fps: float) -> np.ndarray:
    """Ortalanmış hareketli medyan; NaN kareler NaN kalır."""
    window = int(round(_DEPTH_WINDOW_SEC * fps)) | 1
    out = pd.DataFrame(depth.T).rolling(window, center=True, min_periods=1).median().to_numpy().T.copy()
    out[~np.isfinite(depth)] = np.nan
    return out


def _runs(values) -> List[Tuple[int, int]]:
    """Doğru değerlerin kesintisiz [başlangıç, bitiş) aralıkları."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(values, dtype=np.int8), [0]])))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _calm(on: np.ndarray, bridge: int, min_run: int) -> np.ndarray:
    """Kısa boşlukları doldurur, sonra kısa parlamaları siler."""
    out = np.array(on, dtype=bool)
    for start, end in _runs(~out):
        if 0 < start and end < len(out) and end - start <= bridge:
            out[start:end] = True
    for start, end in _runs(out):
        if end - start < min_run:
            out[start:end] = False
    return out


def _outfield_now(depth: np.ndarray, lateral: np.ndarray, visible: np.ndarray, i: int) -> List[int]:
    """Karede sayılabilecek saha oyuncuları, geriden öne: çift izler ve sızan kaleci atılır."""
    kept: List[int] = []
    for k in np.flatnonzero(visible[:, i]):
        if all(np.hypot(depth[k, i] - depth[j, i], lateral[k, i] - lateral[j, i]) > DUP_DIST_M for j in kept):
            kept.append(int(k))
    kept.sort(key=lambda k: depth[k, i])
    if len(kept) > 1 and depth[kept[0], i] < GK_MAX_X and depth[kept[1], i] - depth[kept[0], i] >= _KEEPER_GAP_M:
        kept = kept[1:]
    return kept


def split_lines(depths: np.ndarray) -> List[int]:
    """Geriden öne sıralı derinlikleri hatlara böler; her oyuncunun hat numarası (0 = en geri).

    `formation_phases` ile aynı maliyet: hat içi dağılım + her ek hat için ceza.
    """
    n = len(depths)
    if not n:
        return []

    def cost(a: int, b: int) -> float:
        seg = depths[a:b]
        return float(((seg - seg.mean()) ** 2).sum()) / LINE_SIGMA_M ** 2

    best = [(0.0, [])] + [(np.inf, []) for _ in range(n)]
    options = []
    for count in range(1, min(_SHAPE_MAX_LINES, n) + 1):
        step = [(np.inf, []) for _ in range(n + 1)]
        for end in range(count, n + 1):
            step[end] = min(
                (best[a][0] + cost(a, end), best[a][1] + [end - a]) for a in range(count - 1, end)
                if np.isfinite(best[a][0])
            )
        best = step
        options.append((best[n][0] + LINE_PENALTY * (count - 1), best[n][1]))
    sizes = min(options)[1]
    return [line for line, size in enumerate(sizes) for _ in range(size)]


def _clear_lines(groups: Dict[int, List[int]], depth: np.ndarray, i: int, previous: set) -> Dict[int, List[int]]:
    """Gerçekten hat gibi duran gruplar: en az iki kişi, aynı derinlikte, komşusundan ayrık.

    Arada kalan oyuncu (hattın ortasından uzak) zorla bir hatta bağlanmaz.
    """
    cores = {}
    for g, members in groups.items():
        center = float(np.median(depth[members, i]))
        core = [k for k in members
                if abs(depth[k, i] - center) <= (_LINE_REACH_STAY_M if k in previous else _LINE_REACH_ENTER_M)]
        if len(core) >= 2:
            cores[g] = core
    means = {g: float(np.mean(depth[core, i])) for g, core in cores.items()}
    return {
        g: core for g, core in cores.items()
        if all(abs(means[g] - m) >= _LINE_SEPARATION_M for other, m in means.items() if other != g)
    }


def read_formation(
    depth: np.ndarray, lateral: np.ndarray, visible: np.ndarray, fps: float
) -> Tuple[Optional[str], str]:
    """Klip boyunca on saha oyuncusu birlikte görünüyorsa diziliş adı; yoksa (None, neden)."""
    n = visible.shape[1]
    names: List[Optional[str]] = []
    most = crowded = 0
    for i in range(n):
        now = _outfield_now(depth, lateral, visible, i)
        most = max(most, min(len(now), _OUTFIELD))
        if len(now) > _OUTFIELD:
            crowded += 1
        if len(now) != _OUTFIELD:
            continue
        slots = np.column_stack([depth[now, i], lateral[now, i]])
        ranked, lines = _classify(slots)
        groups = {line: [k for k, at in zip(now, lines) if at == line] for line in set(lines.tolist())}
        means = [float(np.mean(depth[members, i])) for _, members in sorted(groups.items())]
        tidy = all(float(np.ptp(depth[m, i])) <= _FORMATION_MAX_SPREAD_M for m in groups.values())
        sure = ranked[0][2] >= _FORMATION_MIN_CONFIDENCE
        names.append(ranked[0][0] if sure and tidy and np.all(np.diff(means) >= _LINE_SEPARATION_M) else None)

    if crowded > len(names):
        return None, "takımda 10'dan fazla saha oyuncusu sayılıyor (takım etiketi karışmış olabilir)"
    if len(names) < _FORMATION_MIN_SEC * fps:
        return None, f"10 saha oyuncusu birlikte yeterince görünmüyor (en fazla {most} sayıldı)"
    known = [name for name in names if name]
    if known:
        top = max(sorted(set(known)), key=known.count)
        if known.count(top) >= _FORMATION_MIN_SHARE * len(names):
            return top, ""
    return None, "hatlar belirgin bir dizilişe oturmuyor"


def shape_lines(
    depth: np.ndarray, lateral: np.ndarray, visible: np.ndarray, fps: float, formation: Optional[str] = None
) -> List[List[List[int]]]:
    """Kare başına hatlar (geriden öne); her hat, saha genişliğine göre sıralı oyuncu listesi."""
    count, n = visible.shape
    sizes = [int(part) for part in formation.split("-")] if formation else None
    together: Dict[Tuple[int, int], np.ndarray] = {}   # aynı hatta çizilen oyuncu çiftleri
    accepted: Dict[int, int] = {}
    pending = 0
    previous: set = set()
    for i in range(n):
        now = _outfield_now(depth, lateral, visible, i)
        current: Dict[int, int] = {}
        if _SHAPE_MIN_PLAYERS <= len(now) <= _OUTFIELD:
            if sizes and len(now) == _OUTFIELD:
                numbers = [line for line, size in enumerate(sizes) for _ in range(size)]
            else:
                numbers = split_lines(depth[now, i])
            candidate = dict(zip(now, numbers))
            same = all(
                (accepted[a] == accepted[b]) == (candidate[a] == candidate[b])
                for a, b in combinations(sorted(set(accepted) & set(candidate)), 2)
            )
            pending = 0 if same else pending + 1
            if same or pending >= _SHAPE_SWITCH_SEC * fps:
                accepted, pending = candidate, 0
            current = {k: accepted[k] for k in now if k in accepted}
        groups: Dict[int, List[int]] = {}
        for k, line in current.items():
            groups.setdefault(line, []).append(k)
        clear = _clear_lines(groups, depth, i, previous)
        if len(clear) < 2 or sum(map(len, clear.values())) < _SHAPE_MIN_COVERAGE * len(current):
            clear = {}
        previous = {k for members in clear.values() for k in members}
        for members in clear.values():
            for pair in combinations(sorted(members), 2):
                together.setdefault(pair, np.zeros(n, dtype=bool))[i] = True

    bridge, min_run = int(round(_SHAPE_SWITCH_SEC * fps)), int(round(_SHAPE_MIN_SEC * fps))
    for (a, b), on in together.items():
        together[a, b] = _calm(on, bridge, min_run) & visible[a] & visible[b]

    out: List[List[List[int]]] = []
    held: List[set] = []
    since = -n
    for i in range(n):
        line_of: Dict[int, set] = {}
        for (a, b), on in together.items():
            if on[i]:
                merged = line_of.get(a, {a}) | line_of.get(b, {b})
                line_of.update({k: merged for k in merged})
        found = [m for m in {min(m): m for m in line_of.values()}.values()
                 if np.ptp([depth[k, i] for k in m]) <= 2 * _LINE_REACH_STAY_M]
        if i - since >= _SHAPE_HOLD_SEC * fps and sorted(map(sorted, found)) != sorted(map(sorted, held)):
            held, since = found, i
        lines = [[k for k in m if visible[k, i]] for m in held]
        lines = sorted((m for m in lines if len(m) >= 2), key=lambda m: np.mean([depth[k, i] for k in m]))
        out.append([sorted(m, key=lambda k: lateral[k, i]) for m in lines])

    shown = _calm([len(lines) >= 2 for lines in out], 0, min_run)
    return [lines if on else [] for lines, on in zip(out, shown)]


def marking_pairs(
    defenders: np.ndarray, attackers: np.ndarray, fps: float
) -> List[List[Tuple[int, int]]]:
    """Kare başına (savunan, rakip) bağları; bir oyuncu en fazla bir bağda.

    Girdi sütunları (oyuncu, kare, 5): pitch_x, pitch_y, ayak_x, ayak_y, boy. Görünmeyen kare NaN.
    """
    n = defenders.shape[1]
    out: List[List[Tuple[int, int]]] = [[] for _ in range(n)]
    if not len(defenders) or not len(attackers):
        return out
    d, a = defenders[:, None], attackers[None]
    with np.errstate(invalid="ignore"):
        metres = np.hypot(d[..., 0] - a[..., 0], d[..., 1] - a[..., 1])
        pixels = np.hypot(d[..., 2] - a[..., 2], d[..., 3] - a[..., 3])
        near = pixels <= _MARK_MAX_HEIGHTS * np.maximum(d[..., 4], a[..., 4])
        enter = near & (metres <= _MARK_ENTER_M)
        stay = near & (metres <= _MARK_STAY_M)

    window = int(round(_MARK_WINDOW_SEC * fps)) | 1
    flat = enter.reshape(-1, n).astype(float)
    share = pd.DataFrame(flat.T).rolling(window, center=True, min_periods=window // 2 + 1).mean()
    sustained = (share.to_numpy().T >= _MARK_WINDOW_SHARE).reshape(enter.shape)

    bonded = np.zeros(metres.shape, dtype=bool)
    current: set = set()
    for i in range(n):
        candidates = [(pair not in current, metres[pair][i], pair)
                      for pair in map(tuple, np.argwhere(stay[..., i]).tolist())
                      if pair in current or sustained[pair][i]]
        current, taken_d, taken_a = set(), set(), set()
        for _, _, (j, k) in sorted(candidates):
            if j not in taken_d and k not in taken_a:
                taken_d.add(j)
                taken_a.add(k)
                current.add((j, k))
                bonded[j, k, i] = True

    bridge = _MARK_BRIDGE_SEC * fps
    for j, k in zip(*np.nonzero(bonded.any(axis=2))):
        # Kısa kopmada bağ sürer; ama o sırada ikisinden biri başkasıyla bağlanmadıysa
        for start, end in _runs(~bonded[j, k]):
            if 0 < start and end < n and end - start <= bridge and stay[j, k, start:end].all() \
                    and not bonded[j, :, start:end].any() and not bonded[:, k, start:end].any():
                bonded[j, k, start:end] = True
        for start, end in _runs(bonded[j, k]):
            if end - start >= _MARK_MIN_SEC * fps:
                for i in range(start, end):
                    out[i].append((int(j), int(k)))
    return out


def _lane_clearance(start: np.ndarray, end: np.ndarray, others: np.ndarray) -> float:
    """Rakiplerin pas yoluna en kısa uzaklığı; iki uca 1 m'den yakın kesim sayılmaz."""
    if not len(others):
        return np.inf
    lane = end - start
    length = float(np.hypot(*lane))
    edge = min(0.45, 1.0 / length)
    t = np.clip((others - start) @ lane / length ** 2, edge, 1.0 - edge)
    gaps = others - (start + t[:, None] * lane)
    return float(np.hypot(gaps[:, 0], gaps[:, 1]).min())


def _turn(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return float((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))


def _arrange(holder: np.ndarray, mates: Dict[int, np.ndarray], min_angle: float) -> Optional[List[int]]:
    """Arkadaşları topu tutana göre açı sırasına dizer; şekil üçgen/baklava olmuyorsa None."""
    ids = list(mates)
    angles = np.array([np.arctan2(*(mates[k] - holder)[::-1]) for k in ids])
    order = np.argsort(angles)
    ids, angles = [ids[o] for o in order], angles[order]
    gaps = np.degrees(np.diff(np.concatenate([angles, [angles[0] + 2 * np.pi]])))
    # En geniş boşluk şeklin arkasıdır: sıra oradan sonra başlar
    start = (int(np.argmax(gaps)) + 1) % len(ids)
    ids = ids[start:] + ids[:start]
    gaps = np.concatenate([gaps[start:], gaps[:start]])[:-1]
    if (gaps < min_angle).any() or gaps.sum() > 180.0 - min_angle:
        return None
    if len(ids) > 2:
        corners = [holder] + [mates[k] for k in ids]
        turns = [_turn(corners[c - 2], corners[c - 1], corners[c]) for c in range(len(corners))]
        if not (all(t > 0 for t in turns) or all(t < 0 for t in turns)):
            return None
    return ids


def _open_mates(
    xy: np.ndarray, sides: List[str], usable: np.ndarray, holder: int, i: int, max_m: float, clear_m: float
) -> Dict[int, float]:
    """Arası açık ve makul uzaklıktaki takım arkadaşları: {oyuncu: uzaklık}."""
    start = xy[holder, i]
    seen = np.isfinite(xy[:, i, 0])
    rivals = xy[[k for k in np.flatnonzero(seen) if sides[k] != sides[holder]], i]
    out = {}
    for k in np.flatnonzero(seen & usable):
        if k == holder or sides[k] != sides[holder]:
            continue
        dist = float(np.hypot(*(xy[k, i] - start)))
        if _PASS_MIN_M <= dist <= max_m and _lane_clearance(start, xy[k, i], rivals) >= clear_m:
            out[int(k)] = dist
    return out


def _best_shape(xy: np.ndarray, holder: int, mates: Dict[int, float], i: int) -> List[int]:
    """En uygun 3'lü (baklava) yoksa 2'li (üçgen): yakın ve açık olanlar önce."""
    for count, max_m in ((3, _PASS_THIRD_MAX_M), (2, _PASS_MAX_M)):
        near = sorted(k for k, dist in mates.items() if dist <= max_m)
        scored = []
        for group in combinations(near, count):
            ordered = _arrange(xy[holder, i], {k: xy[k, i] for k in group}, _PASS_MIN_ANGLE)
            if ordered:
                scored.append((sum(mates[k] for k in group), ordered))
        if scored:
            return min(scored)[1]
    return []


def passing_shapes(
    xy: np.ndarray, sides: List[str], usable: np.ndarray, holders: List[Optional[int]], fps: float
) -> List[List[int]]:
    """Kare başına [topu tutan, arkadaşlar açı sırasıyla]; kurulamıyorsa boş liste.

    `xy` (oyuncu, kare, 2) görünmeyen oyuncuda NaN; `usable` pas verilebilecek oyuncular.
    """
    n = len(holders)
    out: List[List[int]] = [[] for _ in range(n)]
    start = 0
    for end in range(1, n + 1):
        if end < n and holders[end] == holders[start]:
            continue
        holder = holders[start]
        if holder is not None and usable[holder] and end - start >= _PASS_HOLD_SEC * fps:
            current: List[int] = []
            missed = 0
            for i in range(start, end):
                if not np.isfinite(xy[holder, i, 0]):
                    current = []
                    continue
                if current:
                    still = _open_mates(xy, sides, usable, holder, i, _PASS_STAY_MAX_M, _PASS_STAY_CLEAR_M)
                    ordered = _arrange(xy[holder, i], {k: xy[k, i] for k in current}, _PASS_STAY_ANGLE) \
                        if all(k in still for k in current) else None
                    missed = 0 if ordered else missed + 1
                    if ordered:
                        current = ordered
                    elif missed >= _PASS_GRACE_SEC * fps or not all(np.isfinite(xy[k, i, 0]) for k in current):
                        current = []
                if not current:
                    mates = _open_mates(xy, sides, usable, holder, i, _PASS_MAX_M, _PASS_CLEAR_M)
                    current, missed = _best_shape(xy, holder, mates, i), 0
                if current:
                    out[i] = [holder] + current
        start = end

    for first, last in _runs([bool(shape) for shape in out]):
        if last - first < _PASS_MIN_SEC * fps:
            out[first:last] = [[] for _ in range(first, last)]
    return out
