"""
tactical_overlay.py
-------------------
Kliplerin üstüne isteğe bağlı taktik çizim: takım renkli oyuncu halkaları (`rings`),
savunan takımın son savunma çizgisi (`line`), toplu oyuncunun ışığı (`ball`), takım hatları (`shape`),
adam markajı bağları (`marking`), pas üçgeni (`triangles`) ve diziliş yazısı (`formation`).
Hesaplar `tactical_shapes` içindedir; burada veri hazırlanır ve çizilir.

Girdi yalnız `tracking_data.csv`dir; zaman eşlemesi `timestamp_sec` ile yapılır, bu yüzden
`frame_step` ile atlamalı analizler ve 30/60 fps videolar aynı şekilde çalışır.

Veride güvenilir kaleci etiketi olmadığı için kaleci ve takım yönü konumdan bulunur.
"""

import io
import math
import os
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

from config import config
from modules import tactics_board
from modules.report import tactical_shapes as shapes

DRAW_ITEMS = ("rings", "line", "ball", "shape", "marking", "triangles", "formation")
DRAW_PACKAGES = {
    "defense": ("line", "shape", "marking", "formation", "rings"),
    "attack": ("ball", "triangles", "formation", "rings"),
    "all": DRAW_ITEMS,
}
SHAPE_TEAMS = ("defending", "attacking")
_SIDE_ITEMS = (                       # hangi takımın savunduğunu bilmek gereken öğeler
    ("line", "Savunma çizgisi"), ("shape", "takım hatları"),
    ("marking", "markaj bağı"), ("formation", "diziliş yazısı"),
)
TEAMS = ("Team A", "Team B")
TEAM_COLORS = {"Team A": (255, 170, 40), "Team B": (60, 220, 255)}  # BGR: mavi, sarı

_COLUMNS = (
    "frame_idx", "timestamp_sec", "track_id", "class_name", "team",
    "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "pitch_x", "pitch_y",
)
_BLOCK_LINES = 5000

_CONTEXT_SEC = 60.0        # takım yönü ve kaleci için klip çevresinden okunan pay
_EDGE_SEC = 1.0            # yumuşatmanın klip kenarında bozulmaması için pay
_PLAYER_GAP_SEC = 0.5      # bundan uzun iz boşluğu doldurulmaz
_BALL_GAP_SEC = 0.35
_SMOOTH_SEC = 0.33
_DEPTH_SMOOTH_SEC = 1.0

_TEAM_MAX_PLAYERS = 11

_GK_MAX_DEPTH_M = 22.0
_GK_MAX_LATERAL_M = 18.0
_GK_MIN_DEEPEST_SHARE = 0.7
_GK_MIN_GAP_M = 4.0
_GK_GOALMOUTH_DEPTH_M = 8.0

_SIDE_MIN_DIFF_M = 2.0     # takım ortalamaları arasındaki en az fark
_SIDE_MIN_AGREE = 0.75
_PLAY_MARGIN_M = 5.0       # oyunun bir yarıda sayılması için orta çizgiden uzaklık
_POSSESSION_MIN_SEC = 1.0
_POSSESSION_MIN_SHARE = 0.7

_LINE_ENTER_M = 4.0
_LINE_STAY_M = 6.0
_LINE_MIN_PLAYERS = 3
_LINE_MIN_RUN_SEC = 0.5

_HOLD_MAX_HEIGHTS = 0.8    # top - ayak uzaklığı, oyuncu boyu cinsinden
_HOLD_MAX_M = 6.0
_HOLD_MIN_SEC = 0.2
_HOLD_BRIDGE_SEC = 0.5
_HOLD_FADE_SEC = 0.15

_GRASS_DISTANCE = 24.0     # Lab uzaklığı; bunu aşan piksel çim değil, oyuncu sayılır
_MAX_BOX_SHARE = 0.35      # kare yüksekliğine göre; daha büyük kutu yakın plandır


def parse_draw_items(text: str) -> FrozenSet[str]:
    """`rings,line` veya `defense`/`attack`/`all` paketlerini öğe kümesine çevirir."""
    names = [part.strip().lower() for part in str(text).split(",") if part.strip()]
    unknown = [n for n in names if n not in DRAW_ITEMS and n not in DRAW_PACKAGES]
    if unknown or not names:
        raise ValueError(
            f"Bilinmeyen çizim öğesi: {', '.join(unknown) or repr(text)}. "
            f"Geçerli olanlar: {', '.join(DRAW_ITEMS)}, {', '.join(DRAW_PACKAGES)} (virgülle ayırın)."
        )
    return frozenset(item for n in names for item in DRAW_PACKAGES.get(n, (n,)))


class TrackingSource:
    """Büyük tracking CSV'sini bir kez tarar; sonra yalnız istenen zaman aralığını okur."""

    def __init__(self, csv_path: str):
        if not os.path.isfile(csv_path):
            raise ValueError(f"Takip dosyası bulunamadı: {csv_path}")
        self.path = csv_path
        with open(csv_path, "rb") as fh:
            self._header = fh.readline()
        names = self._header.decode("utf-8-sig").strip().split(",")
        missing = [c for c in _COLUMNS if c not in names]
        if missing:
            raise ValueError(f"Takip dosyasında sütun eksik: {', '.join(missing)} ({csv_path})")
        self._ts_col = names.index("timestamp_sec")
        self._blocks: Optional[List[Tuple[int, int, float, float]]] = None

    def _build_index(self) -> List[Tuple[int, int, float, float]]:
        blocks: List[Tuple[int, int, float, float]] = []
        col = self._ts_col
        with open(self.path, "rb") as fh:
            offset = len(fh.readline())
            start, count, lo, hi = offset, 0, math.inf, -math.inf
            for line in fh:
                offset += len(line)
                count += 1
                try:
                    ts = float(line.split(b",", col + 1)[col])
                except (ValueError, IndexError):
                    ts = math.nan
                if ts < lo:
                    lo = ts
                if ts > hi:
                    hi = ts
                if count >= _BLOCK_LINES:
                    blocks.append((start, offset, lo, hi))
                    start, count, lo, hi = offset, 0, math.inf, -math.inf
            if count:
                blocks.append((start, offset, lo, hi))
        return blocks

    def read(self, t0: float, t1: float) -> pd.DataFrame:
        if self._blocks is None:
            self._blocks = self._build_index()
        chunks = [self._header]
        with open(self.path, "rb") as fh:
            for start, end, lo, hi in self._blocks:
                if hi >= t0 and lo <= t1:
                    fh.seek(start)
                    chunks.append(fh.read(end - start))
        df = pd.read_csv(
            io.BytesIO(b"".join(chunks)), encoding="utf-8-sig", low_memory=False,
            dtype={"track_id": str, "class_name": str, "team": str},
        )
        return df[(df["timestamp_sec"] >= t0) & (df["timestamp_sec"] <= t1)].copy()


def _majority(values: pd.Series) -> str:
    counts = values.dropna().value_counts()
    return str(counts.index[0]) if len(counts) else ""


def _split_humans(df: pd.DataFrame) -> pd.DataFrame:
    """Top ve saha dışı satırları atar; iz başına tek takım (`side`) atar, hakem izlerini çıkarır.

    Tür ve takım satır satır değil izin verilen aralıktaki çoğunluğuyla belirlenir: arada bir
    "referee" okunan oyuncu kalır, arada bir "player" okunan hakem çıkar.
    """
    humans = df[df["class_name"].isin(("player", "person", "goalkeeper", "referee"))].copy()
    if "on_pitch" in humans.columns:
        humans = humans[humans["on_pitch"].astype(str).str.lower() != "false"]
    if humans.empty:
        return humans.assign(side=pd.Series(dtype=str))
    referee_share = humans["class_name"].eq("referee").groupby(humans["track_id"]).mean()
    humans = humans[~humans["track_id"].isin(referee_share[referee_share > 0.5].index)]
    if humans.empty:
        return humans.assign(side=pd.Series(dtype=str))
    teams = humans[humans["team"] != "Referee"].groupby("track_id")["team"].agg(_majority)
    humans["side"] = humans["track_id"].map(teams).fillna("")
    return _drop_bystanders(humans)


def _drop_bystanders(humans: pd.DataFrame) -> pd.DataFrame:
    """Seyirci ve yedekleri çıkarır: saha dışında duranlar ve takımın 11 kişiyi aşan kenardaki fazlası.

    Kalibrasyon hatası kenardaki seyirciyi birkaç metre içeride gösterebildiği için saha sınırı tek başına yetmez.
    """
    inside = pd.concat([
        humans["pitch_x"], config.PITCH_LENGTH_M - humans["pitch_x"],
        humans["pitch_y"], config.PITCH_WIDTH_M - humans["pitch_y"],
    ], axis=1).min(axis=1, skipna=False)
    outside = inside.groupby(humans["track_id"]).median() < 0
    keep = ~humans["track_id"].map(outside)
    humans = humans[keep]

    touchline = np.minimum(humans["pitch_y"], config.PITCH_WIDTH_M - humans["pitch_y"])
    rank = touchline.groupby([humans["frame_idx"], humans["side"]]).rank(method="first", ascending=False)
    extra = ((rank > _TEAM_MAX_PLAYERS) & humans["side"].isin(TEAMS)).groupby(humans["track_id"]).mean() > 0.5
    return humans[~humans["track_id"].map(extra).astype(bool)].copy()


def _goalkeeper_ids(humans: pd.DataFrame) -> set:
    """Kale önünde, herkesin gerisinde ve yalnız duran izler (etiket/renk yanıltsa da)."""
    if humans.empty:
        return set()
    labelled = humans[(humans["class_name"] == "goalkeeper") | (humans["team"] == "Goalkeeper")]
    share = labelled.groupby("track_id").size() / humans.groupby("track_id").size()
    keepers = set(share[share > 0.5].index)

    pos = humans.dropna(subset=["pitch_x", "pitch_y"])
    for goal_x in (0.0, config.PITCH_LENGTH_M):
        d = pd.DataFrame({
            "frame": pos["frame_idx"], "track": pos["track_id"],
            "depth": (pos["pitch_x"] - goal_x).abs(),
            "lateral": (pos["pitch_y"] - config.PITCH_WIDTH_M / 2.0).abs(),
        }).sort_values(["frame", "depth"], kind="stable")
        by_frame = d.groupby("frame")["depth"]
        d["deepest"] = by_frame.cumcount() == 0
        d["gap"] = (by_frame.shift(-1) - d["depth"]).fillna(config.PITCH_LENGTH_M).where(d["deepest"])
        stats = d.groupby("track").agg(
            n=("depth", "size"), depth=("depth", "median"), lateral=("lateral", "median"),
            deepest=("deepest", "mean"), gap=("gap", "median"),
        )
        hit = stats[
            (stats["n"] >= 5)
            & (stats["depth"] <= _GK_MAX_DEPTH_M)
            & (stats["lateral"] <= _GK_MAX_LATERAL_M)
            & (stats["deepest"] >= _GK_MIN_DEEPEST_SHARE)
            & ((stats["depth"] <= _GK_GOALMOUTH_DEPTH_M) | (stats["gap"] >= _GK_MIN_GAP_M))
        ]
        keepers.update(hit.index)
    return keepers


def _right_side_team(outfield: pd.DataFrame) -> Optional[str]:
    """Sağ kaleyi (x = 105) savunan takım: oyuncuları ortalamada daha sağda duran."""
    pos = outfield[outfield["side"].isin(TEAMS)].dropna(subset=["pitch_x"])
    if pos.empty:
        return None
    stats = pos.groupby(["frame_idx", "side"])["pitch_x"].agg(["mean", "size"])
    means = stats["mean"].where(stats["size"] >= 3).unstack("side")
    if not set(TEAMS) <= set(means.columns):
        return None
    diff = (means["Team A"] - means["Team B"]).dropna()
    if diff.empty:
        return None
    mid = float(diff.median())
    if abs(mid) < _SIDE_MIN_DIFF_M or float((np.sign(diff) == np.sign(mid)).mean()) < _SIDE_MIN_AGREE:
        return None
    return "Team A" if mid > 0 else "Team B"


def _resample(
    times: np.ndarray, values: np.ndarray, grid: np.ndarray, max_gap: float
) -> np.ndarray:
    """Örnekleri video karelerine taşır; `max_gap`ten uzun boşlukta NaN bırakır."""
    out = np.full((len(grid), values.shape[1]), np.nan)
    if not len(times):
        return out
    after = np.searchsorted(times, grid, side="left")
    lo = times[np.clip(after - 1, 0, len(times) - 1)]
    hi = times[np.clip(after, 0, len(times) - 1)]
    near = np.minimum(np.abs(grid - lo), np.abs(hi - grid))
    valid = ((grid >= lo) & (grid <= hi) & (hi - lo <= max_gap)) | (near <= 0.05)
    for c in range(values.shape[1]):
        known = np.isfinite(values[:, c])
        if known.any():
            out[valid, c] = np.interp(grid[valid], times[known], values[known, c])
    return out


def _smooth(values: np.ndarray, window: int) -> np.ndarray:
    """Ortalanmış hareketli ortalama (gecikmesiz); NaN kareler NaN kalır."""
    if window < 2:
        return values
    rolled = pd.DataFrame(values).rolling(window, center=True, min_periods=1).mean().to_numpy()
    rolled[~np.isfinite(values)] = np.nan
    return rolled


def _runs(labels: List[Any]) -> List[Tuple[int, int, Any]]:
    out, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            out.append((start, i, labels[start]))
            start = i
    return out


def _steady(labels: List[Any], bridge: int, min_run: int) -> List[Any]:
    """İki yanı aynı olan kısa boşlukları doldurur, sonra kısa parlamaları siler."""
    out = list(labels)
    for start, end, label in _runs(out):
        if label is None and end - start <= bridge and 0 < start and end < len(out) and out[start - 1] == out[end]:
            out[start:end] = [out[end]] * (end - start)
    for start, end, label in _runs(out):
        if label is not None and end - start < min_run and start > 0 and end < len(out):
            out[start:end] = [None] * (end - start)
    return out


class ClipScene:
    """Bir klibin kare kare çizim bilgisi ve çizicisi."""

    def __init__(self, items: FrozenSet[str], first_frame: int):
        self.items = items
        self.first_frame = first_frame
        self.warnings: List[str] = []
        self.defending_team: Optional[str] = None
        self.keepers: set = set()
        self.tracks: Dict[str, np.ndarray] = {}   # sütunlar: x1, y1, x2, y2, pitch_x, pitch_y
        self.sides: Dict[str, str] = {}
        self.line: List[List[str]] = []
        self.holder: List[Optional[str]] = []
        self.holder_alpha: List[float] = []
        self.shape_team: Optional[str] = None
        self.shape: List[List[List[str]]] = []      # kare başına hatlar, geriden öne
        self.marking: List[List[Tuple[str, str]]] = []   # kare başına (savunan, rakip)
        self.triangle: List[List[str]] = []         # kare başına [topu tutan, arkadaşlar]
        self.triangle_alpha: List[float] = []
        self.formation: List[Tuple[str, str]] = []  # klip boyunca sabit (takım, yazı)
        self.others: Dict[str, np.ndarray] = {}   # hakem: çizim almaz ama çizimin önünde kalır
        self.max_box_h = math.inf

    def _box(self, tid: str, i: int) -> Optional[Tuple[float, float, float, float]]:
        """(ayak_x, ayak_y, boy, genişlik); oyuncu o karede yoksa veya yakın plandaysa None."""
        x1, y1, x2, y2 = self.tracks[tid][i, :4]
        h = y2 - y1
        if not np.isfinite(x1 + h) or h <= 0 or h > self.max_box_h:
            return None
        return (x1 + x2) / 2.0, y2, h, x2 - x1

    def state(self, frame_index: int) -> Dict[str, Any]:
        """Karede neyin çizileceği (iz kimlikleri)."""
        i = frame_index - self.first_frame
        n = len(self.holder)
        if not 0 <= i < n:
            return {"rings": [], "line": [], "holder": None, "alpha": 0.0,
                    "shape": [], "marking": [], "triangle": [], "formation": []}
        rings = [
            t for t in self.tracks
            if "rings" in self.items and self.sides[t] in TEAMS and t not in self.keepers and self._box(t, i)
        ]
        shape = [[t for t in line if self._box(t, i)] for line in self.shape[i]]
        shape = [line for line in shape if len(line) >= 2]
        triangle = self.triangle[i] if all(self._box(t, i) for t in self.triangle[i]) else []
        # Savunan takımın hatları çiziliyorsa son savunma çizgisi onların içindedir; üst üste binmesin
        covered = bool(shape) and self.shape_team == self.defending_team
        return {
            "rings": rings,
            "line": [] if covered else [t for t in self.line[i] if self._box(t, i)],
            "holder": self.holder[i] if "ball" in self.items else None,
            "alpha": self.holder_alpha[i],
            "shape": shape,
            "marking": [p for p in self.marking[i] if self._box(p[0], i) and self._box(p[1], i)],
            "triangle": triangle,
            "formation": [text for _, text in self.formation],
        }

    def draw(self, frame: np.ndarray, frame_index: int) -> None:
        """Çizimi kareye yerinde işler; oyuncu gövdeleri çizimin önünde kalır."""
        state = self.state(frame_index)
        holder = state["holder"]
        holder_box = self._box(holder, frame_index - self.first_frame) if holder else None
        ground = any(state[k] for k in ("rings", "line", "shape", "marking", "triangle")) or holder_box
        if not ground:
            self._write_formation(frame)
            return
        i = frame_index - self.first_frame
        height, width = frame.shape[:2]
        unit = width / 1920.0
        layer = frame.copy()
        glow = np.zeros_like(frame)

        if state["triangle"]:
            layer = self._draw_triangle(layer, state["triangle"], i, unit)

        # Bağ kısa olduğu için tutulan rakibin ayağına ayrıca ince bir halka konur
        for tid, rival in state["marking"]:
            a = tuple(int(v) for v in self._box(tid, i)[:2])
            x, y, h, _ = self._box(rival, i)
            b, r = (int(x), int(y)), max(4, int(h * 0.3))
            color = _light(TEAM_COLORS[self.sides[tid]])
            thick = max(1, round(3 * unit))
            cv2.line(layer, a, b, color, thick, cv2.LINE_AA)
            cv2.circle(layer, a, max(2, round(5 * unit)), color, -1, cv2.LINE_AA)
            cv2.ellipse(layer, b, (r, max(2, int(r * 0.4))), 0, 0, 360, color, thick, cv2.LINE_AA)

        for tid in state["rings"]:
            fx, fy, h, _ = self._box(tid, i)
            color = TEAM_COLORS[self.sides[tid]]
            a = max(3, int(h * 0.42))
            center = (int(fx), int(fy - 2))
            cv2.ellipse(glow, center, (a + 5, int(a * 0.42) + 3), 0, 0, 360, color, -1, cv2.LINE_AA)
            cv2.ellipse(layer, center, (a, max(2, int(a * 0.4))), 0, 0, 360, color,
                        max(1, round((3 if a > 25 else 2) * unit)), cv2.LINE_AA)

        if state["line"]:
            self._draw_chain(layer, state["line"], i, TEAM_COLORS[self.defending_team], unit)

        for line in state["shape"]:
            self._draw_chain(layer, line, i, TEAM_COLORS[self.shape_team], unit)

        if holder_box:
            fx, fy, h, _ = holder_box
            alpha = state["alpha"]
            a, x, y = int(h * 0.5), int(fx), int(fy)
            beam = np.array([[x - a // 2, 0], [x + a // 2, 0], [x + a, y], [x - a, y]])
            light = np.zeros_like(frame)
            cv2.fillPoly(light, [beam], (int(120 * alpha),) * 3)
            glow = cv2.add(glow, light)
            ringed = layer.copy()
            cv2.ellipse(ringed, (x, y - 2), (a + 8, int((a + 8) * 0.4)), 0, 0, 360, (255, 255, 255),
                        max(1, round(4 * unit)), cv2.LINE_AA)
            layer = cv2.addWeighted(ringed, alpha, layer, 1.0 - alpha, 0)

        small = cv2.resize(glow, (max(1, width // 4), max(1, height // 4)), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), max(0.6, 7 * unit / 4))
        soft = cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)
        layer = cv2.addWeighted(layer, 1.0, soft, 0.55, 0)

        front = self._foreground(frame, i)
        np.copyto(frame, np.where(front[..., None], frame, layer))
        self._write_formation(frame)

    def _draw_chain(self, layer: np.ndarray, ids: List[str], i: int, color, unit: float) -> None:
        points = [np.array(self._box(t, i)[:2]) for t in ids]
        for p, q in zip(points, points[1:]):
            _dashed_line(layer, p, q, color, unit)

    def _draw_triangle(self, layer: np.ndarray, ids: List[str], i: int, unit: float) -> np.ndarray:
        """Hafif boyalı şekil: topu tutanın pas yolları belirgin, arkadaşlar arası kenar ince."""
        corners = np.array([self._box(t, i)[:2] for t in ids], dtype=np.int32)
        color = TEAM_COLORS[self.sides[ids[0]]]
        painted = layer.copy()
        cv2.fillPoly(painted, [corners], color, cv2.LINE_AA)
        painted = cv2.addWeighted(painted, 0.22, layer, 0.78, 0)
        for k in range(1, len(corners) - 1):
            cv2.line(painted, tuple(corners[k]), tuple(corners[k + 1]), color, max(1, round(2 * unit)), cv2.LINE_AA)
        for corner in corners[1:]:
            cv2.line(painted, tuple(corners[0]), tuple(corner), color, max(1, round(4 * unit)), cv2.LINE_AA)
        alpha = self.triangle_alpha[i]
        return cv2.addWeighted(painted, alpha, layer, 1.0 - alpha, 0)

    def _write_formation(self, frame: np.ndarray) -> None:
        """Diziliş yazıları sağ üstte; olay başlığı sol üstte olduğu için çakışmaz."""
        unit = frame.shape[1] / 1920.0
        size = max(14, int(round(34 * unit)))
        pad, y = size // 2, max(8, int(round(20 * unit)))
        for team, text in self.formation:
            width = int(tactics_board._text_width(text, size)) + 2 * pad
            height = size + pad
            x = frame.shape[1] - width - max(8, int(round(20 * unit)))
            box = frame[y:y + height, x:x + width]
            box[:] = (box * 0.3).astype(np.uint8)
            tactics_board._draw_text(frame, text, (x + width // 2, y + height // 2), size, TEAM_COLORS[team])
            y += height + max(4, pad // 2)

    def _foreground(self, frame: np.ndarray, i: int) -> np.ndarray:
        """Oyuncu kutuları içinde çim olmayan ve gövdeye bağlı pikseller."""
        height, width = frame.shape[:2]
        front = np.zeros((height, width), dtype=bool)
        boxes = [a[i, :4] for a in list(self.tracks.values()) + list(self.others.values())]
        for x1, y1, x2, y2 in boxes:
            h = y2 - y1
            if not np.isfinite(x1 + h) or h <= 0 or h > self.max_box_h:
                continue
            half = min(max(x2 - x1, 0.3 * h), 0.6 * h) / 2.0
            left, right = max(0, int((x1 + x2) / 2 - half)), min(width, int((x1 + x2) / 2 + half) + 1)
            top, bottom = max(0, int(y1)), min(height, int(y2) + 2)
            if right - left < 2 or bottom - top < 2:
                continue
            body = _not_grass(frame, left, right, top, bottom)
            _, labels = cv2.connectedComponents(body)
            torso = np.unique(labels[int(0.15 * (bottom - top)): int(0.6 * (bottom - top)) + 1])
            front[top:bottom, left:right] |= np.isin(labels, torso[torso > 0])
        return front


def _not_grass(frame: np.ndarray, left: int, right: int, top: int, bottom: int) -> np.ndarray:
    """Kutunun iki yanındaki çimin renginden belirgin ayrılan pikseller (0/255)."""
    # Çim rengi ışığa ve sahaya göre değişir; sabit renk aralığı yerine kutunun yanından öğrenilir
    pad = max(4, right - left)
    x0, x1 = max(0, left - pad), min(frame.shape[1], right + pad)
    lab = cv2.cvtColor(frame[top:bottom, x0:x1], cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 0.4     # parlaklık az sayılır: gölgedeki çim yine çimdir
    lab = cv2.medianBlur(lab, 3)
    inner = slice(left - x0, right - x0)
    outside = np.ones(x1 - x0, dtype=bool)
    outside[inner] = False
    sample = lab[(bottom - top) // 2:, outside] if outside.any() else lab[-2:]
    grass = np.median(sample.reshape(-1, 3), axis=0)
    body = (np.linalg.norm(lab[:, inner] - grass, axis=2) > _GRASS_DISTANCE).astype(np.uint8) * 255
    return cv2.morphologyEx(body, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))


def _light(color) -> Tuple[int, int, int]:
    return tuple(int(c * 0.4 + 255 * 0.6) for c in color)


def _dashed_line(img, p: np.ndarray, q: np.ndarray, color, unit: float) -> None:
    length = float(np.hypot(*(q - p)))
    if length < 1:
        return
    step = (q - p) / length
    gap, dash, pitch = 22 * unit, 14 * unit, 24 * unit
    for s in np.arange(gap, length - gap, max(2.0, pitch)):
        a = p + step * s
        b = p + step * min(s + dash, length)
        cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), color,
                 max(1, round(6 * unit)), cv2.LINE_AA)


class TacticalOverlay:
    """İstenen çizim öğeleri + takip verisi; her klip için bir `ClipScene` hazırlar."""

    def __init__(
        self, tracking_csv: str, items: FrozenSet[str], defending_team: Optional[str] = None,
        shape_team: str = "defending",
    ):
        if shape_team not in SHAPE_TEAMS:
            raise ValueError(f"shape_team {SHAPE_TEAMS} değerlerinden biri olmalı: {shape_team!r}")
        self.source = TrackingSource(tracking_csv)
        self.items = frozenset(items)
        self.defending_team = defending_team
        self.shape_team = shape_team

    def prepare(self, start_frame: int, end_frame: int, fps: float, width: int, height: int) -> ClipScene:
        edge = int(round(_EDGE_SEC * fps))
        first = max(0, start_frame - edge)
        grid = np.arange(first, end_frame + edge + 1) / fps
        scene = ClipScene(self.items, first)
        scene.max_box_h = _MAX_BOX_SHARE * height
        n = len(grid)
        scene.line = [[] for _ in range(n)]
        scene.holder = [None] * n
        scene.holder_alpha = [0.0] * n
        scene.shape = [[] for _ in range(n)]
        scene.marking = [[] for _ in range(n)]
        scene.triangle = [[] for _ in range(n)]
        scene.triangle_alpha = [0.0] * n

        t0, t1 = start_frame / fps, end_frame / fps
        context = self.source.read(t0 - _CONTEXT_SEC, t1 + _CONTEXT_SEC)
        window = context[(context["timestamp_sec"] >= grid[0]) & (context["timestamp_sec"] <= grid[-1])]
        if not ((window["timestamp_sec"] >= t0) & (window["timestamp_sec"] <= t1)).any():
            scene.warnings.append(
                f"{t0:.1f}-{t1:.1f} sn aralığında takip verisi yok; bu klibe çizim yapılmadı."
            )
            return scene
        # Takipçinin tahmin kutuları kareden biraz taşabilir; yalnız yaygın taşma yanlış videodur
        if window["bbox_x2"].quantile(0.95) > width * 1.05 or window["bbox_y2"].quantile(0.95) > height * 1.05:
            scene.warnings.append(
                "Takip kutuları video karesine sığmıyor (farklı çözünürlükte bir videoya ait olabilir); "
                "bu klibe çizim yapılmadı."
            )
            return scene

        humans = _split_humans(context)
        scene.keepers = _goalkeeper_ids(humans)
        self._load_tracks(scene, _split_humans(window), grid)
        referees = window[(window["class_name"] == "referee") & ~window["track_id"].isin(scene.tracks)]
        for tid, g in referees.groupby("track_id"):
            g = g.drop_duplicates("timestamp_sec").sort_values("timestamp_sec")
            scene.others[tid] = _resample(
                g["timestamp_sec"].to_numpy(float),
                g[["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]].to_numpy(float), grid, _PLAYER_GAP_SEC,
            )

        if self.items - {"rings"}:
            self._find_holder(scene, window, grid, fps)
        clip = (start_frame - first, end_frame - first + 1)   # ısınma payı hariç kareler
        if self.items & {name for name, _ in _SIDE_ITEMS}:
            defends_right = self._defending_side(scene, humans, (t0, t1), fps)
            if defends_right is not None:
                self._find_tactics(scene, defends_right, clip, fps)
        if "triangles" in self.items:
            self._find_triangles(scene, clip, fps)
        return scene

    def _load_tracks(self, scene: ClipScene, humans: pd.DataFrame, grid: np.ndarray) -> None:
        # Tek sayı: çift pencere yarım kare geride kalır
        window = int(round(_SMOOTH_SEC / (grid[1] - grid[0]))) | 1 if len(grid) > 1 else 1
        columns = ["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "pitch_x", "pitch_y"]
        for tid, g in humans.groupby("track_id"):
            g = g.drop_duplicates("timestamp_sec").sort_values("timestamp_sec")
            values = _resample(
                g["timestamp_sec"].to_numpy(float), g[columns].to_numpy(float), grid, _PLAYER_GAP_SEC
            )
            scene.tracks[tid] = _smooth(values, window)
            scene.sides[tid] = str(g["side"].iloc[0])

    def _find_holder(self, scene: ClipScene, window: pd.DataFrame, grid: np.ndarray, fps: float) -> None:
        ball = window[window["class_name"] == config.BALL_CLASS_NAME]
        ball = ball.dropna(subset=["bbox_x1", "bbox_x2", "bbox_y2"])
        ball = ball.drop_duplicates("timestamp_sec").sort_values("timestamp_sec")
        if ball.empty or not scene.tracks:
            return
        values = np.column_stack([
            (ball["bbox_x1"] + ball["bbox_x2"]) / 2.0, ball["bbox_y2"],
            ball["pitch_x"], ball["pitch_y"],
        ]).astype(float)
        pos = _resample(ball["timestamp_sec"].to_numpy(float), values, grid, _BALL_GAP_SEC)

        ids = list(scene.tracks)
        stack = np.stack([scene.tracks[t] for t in ids])            # (iz, kare, 6)
        h = stack[..., 3] - stack[..., 1]
        with np.errstate(invalid="ignore", divide="ignore"):
            feet = np.hypot((stack[..., 0] + stack[..., 2]) / 2.0 - pos[:, 0], stack[..., 3] - pos[:, 1]) / h
            metres = np.hypot(stack[..., 4] - pos[:, 2], stack[..., 5] - pos[:, 3])
            ok = (feet <= _HOLD_MAX_HEIGHTS) & ~(metres > _HOLD_MAX_M) & (h <= scene.max_box_h)
        feet = np.where(ok, feet, np.inf)
        best = np.argmin(feet, axis=0)
        raw = [ids[b] if np.isfinite(feet[b, i]) else None for i, b in enumerate(best)]
        scene.holder = _steady(raw, int(_HOLD_BRIDGE_SEC * fps), int(round(_HOLD_MIN_SEC * fps)))
        fade = max(1.0, _HOLD_FADE_SEC * fps)
        for start, end, tid in _runs(scene.holder):
            if tid is not None:
                for i in range(start, end):
                    scene.holder_alpha[i] = min(1.0, (i - start + 1) / fade, (end - i) / fade)

    def _defending_side(
        self, scene: ClipScene, humans: pd.DataFrame, clip: Tuple[float, float], fps: float
    ) -> Optional[bool]:
        """Savunan takımı `scene`e yazar; sağ kaleyi savunuyorsa True. Belirsizse uyarır, None döner."""
        outfield = humans[~humans["track_id"].isin(scene.keepers)]
        right_team = _right_side_team(outfield)

        in_clip = outfield[(outfield["timestamp_sec"] >= clip[0]) & (outfield["timestamp_sec"] <= clip[1])]
        in_clip = in_clip[in_clip["side"].isin(TEAMS)].dropna(subset=["pitch_x"])
        play_x = in_clip.groupby("frame_idx")["pitch_x"].median().median()
        half_line = config.PITCH_LENGTH_M / 2.0
        play_side = None
        if pd.notna(play_x) and abs(play_x - half_line) >= _PLAY_MARGIN_M:
            play_side = "right" if play_x > half_line else "left"

        names = ", ".join(label for item, label in _SIDE_ITEMS if item in self.items)
        missed = f"{names[0].upper()}{names[1:]} çizilmedi"
        team = self.defending_team
        if team is None:
            team, reason = self._auto_defending_team(scene, right_team, play_side, fps)
            if team is None:
                scene.warnings.append(f"{missed}: {reason}. --defending-team ile takımı verebilirsiniz.")
                return None
        if right_team is not None:
            defends_right = team == right_team
        elif play_side is not None:
            defends_right = play_side == "right"
        else:
            scene.warnings.append(f"{missed}: {team} takımının hangi kaleyi savunduğu belirsiz.")
            return None
        scene.defending_team = team
        return defends_right

    def _find_line(self, scene: ClipScene, defends_right: bool, fps: float) -> None:
        team = scene.defending_team
        ids = self._outfield(scene, team)
        if not ids:
            scene.warnings.append(f"Savunma çizgisi çizilmedi: {team} oyuncusu görünmüyor.")
            return
        window = int(round(_DEPTH_SMOOTH_SEC * fps)) | 1
        x = np.stack([scene.tracks[t][:, 4] for t in ids], axis=1)
        depth = _smooth(config.PITCH_LENGTH_M - x if defends_right else x, window)
        visible = np.stack(
            [[scene._box(t, i) is not None for t in ids] for i in range(len(scene.line))]
        ) & np.isfinite(depth)

        member = np.zeros_like(visible)
        previous = np.zeros(len(ids), dtype=bool)
        for i in range(len(scene.line)):
            if visible[i].sum() < _LINE_MIN_PLAYERS:
                continue
            reference = np.median(np.sort(depth[i][visible[i]])[:4])
            limit = reference + np.where(previous, _LINE_STAY_M, _LINE_ENTER_M)
            previous = visible[i] & (depth[i] <= limit)
            member[i] = previous

        min_run = int(round(_LINE_MIN_RUN_SEC * fps))
        for k in range(len(ids)):
            steady = _steady([True if m else None for m in member[:, k]], min_run, min_run)
            member[:, k] = np.array([bool(s) for s in steady]) & visible[:, k]

        for i in range(len(scene.line)):
            chosen = [(scene.tracks[t][i, 5], t) for k, t in enumerate(ids) if member[i, k]]
            if len(chosen) >= _LINE_MIN_PLAYERS:
                scene.line[i] = [t for _, t in sorted(chosen)]
        if not any(scene.line):
            scene.warnings.append(
                f"Savunma çizgisi çizilmedi: {team} savunmasında aynı anda en az "
                f"{_LINE_MIN_PLAYERS} oyuncu görünmüyor."
            )

    @staticmethod
    def _outfield(scene: ClipScene, team: str) -> List[str]:
        return [t for t in scene.tracks if scene.sides[t] == team and t not in scene.keepers]

    @staticmethod
    def _visible(scene: ClipScene, ids: List[str]) -> np.ndarray:
        """(oyuncu, kare): kutusu çizilebilen ve saha konumu olan kareler."""
        n = len(scene.holder)
        out = np.array([[scene._box(t, i) is not None for i in range(n)] for t in ids], dtype=bool)
        out = out.reshape(len(ids), n)
        for k, t in enumerate(ids):
            out[k] &= np.isfinite(scene.tracks[t][:, 4:6]).all(axis=1)
        return out

    def _attack_view(
        self, scene: ClipScene, ids: List[str], defends_right: bool, fps: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(derinlik, yan konum, görünürlük): derinlik takımın kendi kalesinden ölçülür."""
        stack = np.stack([scene.tracks[t] for t in ids]) if ids else np.empty((0, len(scene.holder), 6))
        x = stack[..., 4]
        depth = shapes.smooth_depth(config.PITCH_LENGTH_M - x if defends_right else x, fps)
        return depth, stack[..., 5], self._visible(scene, ids) & np.isfinite(depth)

    def _find_tactics(
        self, scene: ClipScene, defends_right: bool, clip: Tuple[int, int], fps: float
    ) -> None:
        defending = scene.defending_team
        attacking = TEAMS[1 - TEAMS.index(defending)]
        if "line" in self.items:
            self._find_line(scene, defends_right, fps)

        sides = {defending: defends_right, attacking: not defends_right}
        formations: Dict[str, str] = {}
        if self.items & {"formation", "shape"}:
            for team, label in ((defending, "Savunma"), (attacking, "Hücum")):
                depth, lateral, visible = self._attack_view(scene, self._outfield(scene, team), sides[team], fps)
                name, reason = shapes.read_formation(
                    depth[:, slice(*clip)], lateral[:, slice(*clip)], visible[:, slice(*clip)], fps
                )
                if name:
                    formations[team] = name
                    if "formation" in self.items:
                        scene.formation.append((team, f"{label} {name}"))
                elif "formation" in self.items:
                    scene.warnings.append(f"{label} dizilişi yazılmadı: {team} — {reason}.")

        if "shape" in self.items:
            team = defending if self.shape_team == "defending" else attacking
            scene.shape_team = team
            ids = self._outfield(scene, team)
            depth, lateral, visible = self._attack_view(scene, ids, sides[team], fps)
            lines = shapes.shape_lines(depth, lateral, visible, fps, formations.get(team))
            scene.shape = [[[ids[k] for k in line] for line in frame] for frame in lines]
            if not any(scene.shape[slice(*clip)]):
                scene.warnings.append(
                    f"Takım hatları çizilmedi: {team} oyuncularından belirgin en az iki hat görünmüyor."
                )

        if "marking" in self.items:
            self._find_marking(scene, defending, attacking, clip, fps)

    def _find_marking(
        self, scene: ClipScene, defending: str, attacking: str, clip: Tuple[int, int], fps: float
    ) -> None:
        def table(ids: List[str]) -> np.ndarray:
            out = np.full((len(ids), len(scene.holder), 5), np.nan)
            for k, (t, visible) in enumerate(zip(ids, self._visible(scene, ids))):
                x1, y1, x2, y2, px, py = scene.tracks[t].T
                out[k] = np.where(visible[:, None], np.column_stack([px, py, (x1 + x2) / 2.0, y2, y2 - y1]), np.nan)
            return out

        ours, theirs = self._outfield(scene, defending), self._outfield(scene, attacking)
        pairs = shapes.marking_pairs(table(ours), table(theirs), fps)
        scene.marking = [[(ours[j], theirs[k]) for j, k in frame] for frame in pairs]
        if not any(scene.marking[slice(*clip)]):
            scene.warnings.append("Markaj bağı çizilmedi: bir süre yakın kalıp birlikte giden çift yok.")

    def _find_triangles(self, scene: ClipScene, clip: Tuple[int, int], fps: float) -> None:
        ids = list(scene.tracks)
        xy = np.stack([scene.tracks[t][:, 4:6] for t in ids]) if ids else np.empty((0, len(scene.holder), 2))
        xy = np.where(self._visible(scene, ids)[..., None], xy, np.nan)
        usable = np.array([scene.sides[t] in TEAMS and t not in scene.keepers for t in ids], dtype=bool)
        index = {t: k for k, t in enumerate(ids)}
        holders = [None if t is None else index[t] for t in scene.holder]
        found = shapes.passing_shapes(xy, [scene.sides[t] for t in ids], usable, holders, fps)
        scene.triangle = [[ids[k] for k in shape] for shape in found]
        fade = max(1.0, _HOLD_FADE_SEC * fps)
        for start, end, on in _runs([bool(shape) for shape in scene.triangle]):
            if on:
                for i in range(start, end):
                    scene.triangle_alpha[i] = min(1.0, (i - start + 1) / fade, (end - i) / fade)
        if not any(scene.triangle[slice(*clip)]):
            reason = "iki takım arkadaşına açık pas yolu yok" if any(scene.holder) else "topu tutan oyuncu belli değil"
            scene.warnings.append(f"Pas üçgeni çizilmedi: {reason}.")

    @staticmethod
    def _auto_defending_team(
        scene: ClipScene, right_team: Optional[str], play_side: Optional[str], fps: float
    ) -> Tuple[Optional[str], str]:
        """Konum (oyun kimin yarısında) ve top (kimde) oyları çelişirse takım seçilmez."""
        if right_team is None:
            return None, "takımların hangi kaleyi savunduğu belirsiz"
        other = {"Team A": "Team B", "Team B": "Team A"}
        by_position = None
        if play_side is not None:
            by_position = right_team if play_side == "right" else other[right_team]

        held = [scene.sides[t] for t in scene.holder if t and t not in scene.keepers and scene.sides[t] in TEAMS]
        by_ball = None
        if len(held) >= _POSSESSION_MIN_SEC * fps:
            for team in TEAMS:
                if held.count(team) / len(held) >= _POSSESSION_MIN_SHARE:
                    by_ball = other[team]

        if by_position and by_ball and by_position != by_ball:
            return None, "oyunun olduğu yarı ile topun kimde olduğu çelişiyor"
        team = by_position or by_ball
        return team, "" if team else "oyun orta sahada ve topun hangi takımda olduğu belli değil"
