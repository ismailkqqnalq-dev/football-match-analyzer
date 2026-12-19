"""
tactics_board.py
----------------
Dikey (9:16) "taktik tahtası" videosu için ÇİZİM modülü. Yalnızca saha düzlemindeki (metre)
veriyi çizer; görüntüden konum çıkarma işi burada yok.

Koordinatlar: X 0..105 (uzunluk), Y 0..68 (genişlik), metre.
Saha dikey çizilir: X ekranın yüksekliği boyunca YUKARI doğru artar (x=0 alt kale çizgisi,
x=105 üst kale çizgisi); Y soldan sağa artar (y=0 sol kenar çizgisi).

Düzen: üst %10 başlık, alt %8 yazı boşluğu; saha ikisinin arasındaki bantta ortalanır.

Çizim fonksiyonları görüntüyü yerinde değiştirir ve aynı görüntüyü döndürür (zincirlenebilir).
Renkler OpenCV'deki gibi BGR'dir.

Demo (PNG + 3 sn mp4):
    python -m modules.tactics_board --demo <çıktı_klasörü>
"""

import argparse
import math
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# --- Saha ölçüleri (metre) ---
PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
CENTER_CIRCLE_R = 9.15
PENALTY_AREA = (16.5, 40.32)     # (derinlik, genişlik)
GOAL_AREA = (5.5, 18.32)
PENALTY_SPOT = 11.0

# --- Video düzeni ---
TOP_FRAC = 0.10
BOTTOM_FRAC = 0.08
SIDE_FRAC = 0.04

# --- Renkler (BGR) ---
BG_COLOR = (22, 50, 24)
PITCH_STRIPES = ((38, 95, 40), (34, 88, 36))
LINE_COLOR = (245, 245, 245)
DEFAULT_TEAM_COLORS: Dict[int, Tuple[int, int, int]] = {0: (235, 120, 40), 1: (45, 45, 220)}  # mavi, kırmızı
NEUTRAL_COLOR = (230, 230, 230)
RING_COLOR = (0, 140, 255)       # turuncu
PRESS_COLOR = (0, 215, 255)      # sarı

DEFAULT_LINE_GAP_M = 6.0         # aynı hattaki oyuncuların x farkı bu değerden küçük

Color = Tuple[int, int, int]
Point = Tuple[float, float]

_TR_TO_ASCII = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


# ----------------------------------------------------------------------------
# Geometri
# ----------------------------------------------------------------------------
class BoardGeometry:
    """Metre -> piksel dönüşümü. Saha, başlık/yazı bantları arasında yatayda ve dikeyde ortalanır."""

    def __init__(self, width: int = 1080, height: int = 1920):
        self.width = int(width)
        self.height = int(height)
        band_top = self.height * TOP_FRAC
        band_h = self.height * (1.0 - TOP_FRAC - BOTTOM_FRAC)
        band_w = self.width * (1.0 - 2.0 * SIDE_FRAC)
        self.scale = min(band_h / PITCH_LENGTH, band_w / PITCH_WIDTH)  # piksel / metre
        self.pitch_w_px = PITCH_WIDTH * self.scale
        self.pitch_h_px = PITCH_LENGTH * self.scale
        self.left = (self.width - self.pitch_w_px) / 2.0
        self.top = band_top + (band_h - self.pitch_h_px) / 2.0
        self.bottom = self.top + self.pitch_h_px
        self.line_px = max(2, int(round(self.scale * 0.18)))
        self.player_radius_px = max(10, int(round(self.scale * 1.7)))

    def to_px(self, x: float, y: float) -> Tuple[int, int]:
        """(x, y) metre -> (sütun, satır) piksel. x yukarı, y sağa doğru artar."""
        return int(round(self.left + y * self.scale)), int(round(self.bottom - x * self.scale))

    def to_px_array(self, pts: Sequence[Point]) -> np.ndarray:
        """(N, 2) metre -> (N, 2) int32 piksel (cv2.polylines'a hazır)."""
        a = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        out = np.empty_like(a)
        out[:, 0] = self.left + a[:, 1] * self.scale
        out[:, 1] = self.bottom - a[:, 0] * self.scale
        return np.round(out).astype(np.int32)

    def pitch_rect_px(self) -> Tuple[int, int, int, int]:
        """(sol, üst, genişlik, yükseklik) piksel."""
        return int(round(self.left)), int(round(self.top)), int(round(self.pitch_w_px)), int(round(self.pitch_h_px))


# ----------------------------------------------------------------------------
# Yazı (Türkçe karakterler için PIL + matplotlib'in DejaVu fontu; yoksa cv2'ye düşer)
# ----------------------------------------------------------------------------
@lru_cache(maxsize=64)
def _get_font(size: int, bold: bool):
    try:
        from PIL import ImageFont
    except ImportError:
        return None
    candidates = []
    try:
        import matplotlib
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        candidates.append(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name))
    except Exception:
        pass
    candidates.append("arialbd.ttf" if bold else "arial.ttf")
    candidates.append("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
    for c in candidates:
        try:
            return ImageFont.truetype(c, max(6, int(size)))
        except Exception:
            continue
    return None


def _text_width(text: str, size: int, bold: bool = True) -> float:
    font = _get_font(size, bold)
    if font is not None:
        return float(font.getlength(text))
    return float(cv2.getTextSize(text.translate(_TR_TO_ASCII), cv2.FONT_HERSHEY_DUPLEX, size / 30.0, 2)[0][0])


def _draw_text(img: np.ndarray, text: str, center: Tuple[int, int], size: int,
               color: Color = (255, 255, 255), outline: Optional[Color] = (0, 0, 0),
               bold: bool = True) -> None:
    """Metni ``center`` etrafında ortalı yazar; yalnızca küçük bir bölgeyi (ROI) PIL'e çevirir."""
    if not text:
        return
    stroke = max(1, int(round(size / 14))) if outline is not None else 0
    font = _get_font(size, bold)
    if font is None:  # PIL yok: ASCII'ye çevirip cv2 ile yaz
        t = text.translate(_TR_TO_ASCII)
        scale = size / 30.0
        (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_DUPLEX, scale, 2)
        org = (int(center[0] - tw / 2), int(center[1] + th / 2))
        if outline is not None:
            cv2.putText(img, t, org, cv2.FONT_HERSHEY_DUPLEX, scale, outline, 2 + 2 * stroke, cv2.LINE_AA)
        cv2.putText(img, t, org, cv2.FONT_HERSHEY_DUPLEX, scale, color, 2, cv2.LINE_AA)
        return
    from PIL import Image, ImageDraw
    l, t, r, b = font.getbbox(text, anchor="mm", stroke_width=stroke)
    pad = 2
    x1 = max(0, int(center[0] + l) - pad)
    y1 = max(0, int(center[1] + t) - pad)
    x2 = min(img.shape[1], int(center[0] + r) + pad + 1)
    y2 = min(img.shape[0], int(center[1] + b) + pad + 1)
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    pil = Image.fromarray(np.ascontiguousarray(roi[:, :, ::-1]))
    ImageDraw.Draw(pil).text(
        (center[0] - x1, center[1] - y1), text, font=font, anchor="mm",
        fill=(color[2], color[1], color[0]),
        stroke_width=stroke, stroke_fill=None if outline is None else (outline[2], outline[1], outline[0]),
    )
    img[y1:y2, x1:x2] = np.asarray(pil)[:, :, ::-1]


# ----------------------------------------------------------------------------
# Küçük yardımcılar
# ----------------------------------------------------------------------------
def _team_color(team, team_colors: Optional[Dict[int, Color]]) -> Color:
    colors = team_colors or DEFAULT_TEAM_COLORS
    return tuple(int(c) for c in colors.get(team, NEUTRAL_COLOR))


def _arc_points(cx: float, cy: float, r: float, a0: float, a1: float, n: int = 48) -> List[Point]:
    """Metre uzayında (x, y) yay noktaları; açılar radyan, x ekseninden y eksenine doğru."""
    ang = np.linspace(a0, a1, n)
    return [(cx + r * math.cos(a), cy + r * math.sin(a)) for a in ang]


def _blend_overlay(img: np.ndarray, draw_fn, alpha: float) -> None:
    overlay = img.copy()
    draw_fn(overlay)
    cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0, dst=img)


def _dashed_line(img, p0, p1, color, thickness, dash=18, gap=12) -> None:
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    length = float(np.linalg.norm(p1 - p0))
    if length < 1e-6:
        return
    d = (p1 - p0) / length
    pos = 0.0
    while pos < length:
        a = p0 + d * pos
        b = p0 + d * min(pos + dash, length)
        cv2.line(img, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), color, thickness, cv2.LINE_AA)
        pos += dash + gap


# ----------------------------------------------------------------------------
# 1) Saha
# ----------------------------------------------------------------------------
def draw_board(width: int = 1080, height: int = 1920) -> np.ndarray:
    """Koyu yeşil zeminli, beyaz çizgili dikey saha (BGR uint8, (height, width, 3))."""
    geom = BoardGeometry(width, height)
    img = np.full((geom.height, geom.width, 3), BG_COLOR, np.uint8)

    # Biçilmiş çim şeritleri (10 şerit, dönüşümlü iki yeşil)
    n_stripes = 10
    for i in range(n_stripes):
        _, y_a = geom.to_px(PITCH_LENGTH * i / n_stripes, 0)
        _, y_b = geom.to_px(PITCH_LENGTH * (i + 1) / n_stripes, 0)
        x_a, _ = geom.to_px(0, 0)
        x_b, _ = geom.to_px(0, PITCH_WIDTH)
        cv2.rectangle(img, (x_a, min(y_a, y_b)), (x_b, max(y_a, y_b)), PITCH_STRIPES[i % 2], -1)

    lw = geom.line_px

    def poly(pts, closed=False):
        cv2.polylines(img, [geom.to_px_array(pts)], closed, LINE_COLOR, lw, cv2.LINE_AA)

    def rect(x0, y0, x1, y1):
        poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], closed=True)

    L, W = PITCH_LENGTH, PITCH_WIDTH
    cy = W / 2.0
    rect(0, 0, L, W)                                   # kenar çizgileri
    poly([(L / 2, 0), (L / 2, W)])                     # orta çizgi
    poly(_arc_points(L / 2, cy, CENTER_CIRCLE_R, 0, 2 * math.pi, 96), closed=True)   # orta yuvarlak
    cv2.circle(img, geom.to_px(L / 2, cy), lw + 2, LINE_COLOR, -1, cv2.LINE_AA)       # santra noktası

    pa_d, pa_w = PENALTY_AREA
    ga_d, ga_w = GOAL_AREA
    alpha = math.acos((pa_d - PENALTY_SPOT) / CENTER_CIRCLE_R)   # ceza yayının görünen yarı açısı
    for sign_end in (0, 1):
        # sign_end=0: x=0 tarafı, 1: x=L tarafı (ayna)
        def fx(d):
            return d if sign_end == 0 else L - d
        rect(fx(0), cy - pa_w / 2, fx(pa_d), cy + pa_w / 2)
        rect(fx(0), cy - ga_w / 2, fx(ga_d), cy + ga_w / 2)
        cv2.circle(img, geom.to_px(fx(PENALTY_SPOT), cy), lw + 1, LINE_COLOR, -1, cv2.LINE_AA)
        arc = _arc_points(PENALTY_SPOT, cy, CENTER_CIRCLE_R, -alpha, alpha)
        poly([(fx(ax), ay) for ax, ay in arc])
    return img


# ----------------------------------------------------------------------------
# 2) Oyuncular
# ----------------------------------------------------------------------------
def draw_players(img: np.ndarray, geom: BoardGeometry, players: Sequence[dict],
                 team_colors: Optional[Dict[int, Color]] = None) -> np.ndarray:
    """players = [{"x","y","team","label"}]; pul = dolu daire + beyaz çerçeve + ortalı etiket."""
    r = geom.player_radius_px
    for p in players:
        c = geom.to_px(p["x"], p["y"])
        cv2.circle(img, c, r, _team_color(p.get("team"), team_colors), -1, cv2.LINE_AA)
        cv2.circle(img, c, r, (255, 255, 255), max(2, r // 9), cv2.LINE_AA)
        label = str(p.get("label", ""))
        if label:
            k = 1.05 if len(label) <= 1 else 0.9 if len(label) == 2 else 0.72
            _draw_text(img, label, c, int(r * k), (255, 255, 255), (0, 0, 0))
    return img


# ----------------------------------------------------------------------------
# 3) Diziliş hatları
# ----------------------------------------------------------------------------
def cluster_lines(players: Sequence[dict], team=None, max_dx: float = DEFAULT_LINE_GAP_M) -> List[List[dict]]:
    """Aynı takımdan oyuncuları x'e göre hatlara ayırır (x'i hat ortalamasından ``max_dx`` m'den
    az farklı olanlar aynı hat). Hatlar x'e göre, hat içi oyuncular y'ye göre sıralı döner."""
    pool = [p for p in players if team is None or p.get("team") == team]
    lines: List[List[dict]] = []
    for p in sorted(pool, key=lambda q: q["x"]):
        if lines and abs(p["x"] - float(np.mean([q["x"] for q in lines[-1]]))) < max_dx:
            lines[-1].append(p)
        else:
            lines.append([p])
    return [sorted(line, key=lambda q: q["y"]) for line in lines]


def draw_formation_lines(img: np.ndarray, geom: BoardGeometry, players: Sequence[dict], team,
                         team_colors: Optional[Dict[int, Color]] = None,
                         max_dx: float = DEFAULT_LINE_GAP_M) -> np.ndarray:
    """Takımın her hattındaki oyuncuları y sırasıyla ince çizgiyle birleştirir."""
    base = _team_color(team, team_colors)
    color = tuple(int(c * 0.6 + 255 * 0.4) for c in base)   # takım renginin açığı
    for line in cluster_lines(players, team, max_dx):
        if len(line) < 2:
            continue
        pts = geom.to_px_array([(p["x"], p["y"]) for p in line])
        cv2.polylines(img, [pts], False, color, 2, cv2.LINE_AA)
    return img


# ----------------------------------------------------------------------------
# 4) Hareket okları
# ----------------------------------------------------------------------------
def draw_arrows(img: np.ndarray, geom: BoardGeometry, moves: Sequence[dict],
                team_colors: Optional[Dict[int, Color]] = None) -> np.ndarray:
    """moves = [{"from":(x,y), "to":(x,y), "team":..., "dashed":bool}]. Ok pulun kenarından başlar."""
    r = geom.player_radius_px
    for m in moves:
        p0 = np.array(geom.to_px(*m["from"]), float)
        p1 = np.array(geom.to_px(*m["to"]), float)
        length = float(np.linalg.norm(p1 - p0))
        if length < 1.0:
            continue
        d = (p1 - p0) / length
        if length > 2.5 * r:
            p0 = p0 + d * r * 1.1
            length = float(np.linalg.norm(p1 - p0))
        color = _team_color(m.get("team"), team_colors) if m.get("team") is not None else NEUTRAL_COLOR
        thick = max(3, geom.line_px + 1)
        tip = min(34.0, length)
        a = tuple(np.round(p1 - d * tip).astype(int))
        b = tuple(np.round(p1).astype(int))
        if m.get("dashed"):
            _dashed_line(img, p0, np.array(a, float), color, thick)
        else:
            cv2.line(img, tuple(np.round(p0).astype(int)), a, color, thick, cv2.LINE_AA)
        cv2.arrowedLine(img, a, b, color, thick, cv2.LINE_AA, tipLength=0.9)
    return img


# ----------------------------------------------------------------------------
# 5) Markaj halkaları
# ----------------------------------------------------------------------------
def draw_marking_rings(img: np.ndarray, geom: BoardGeometry, pairs: Sequence[Tuple[Point, Point]],
                       color: Color = RING_COLOR) -> np.ndarray:
    """Her çift için iki oyuncunun etrafına halka ve aralarına ince çizgi çizer."""
    r = int(geom.player_radius_px * 1.45)
    for a, b in pairs:
        pa, pb = geom.to_px(*a), geom.to_px(*b)
        cv2.line(img, pa, pb, color, 2, cv2.LINE_AA)
        cv2.circle(img, pa, r, color, 3, cv2.LINE_AA)
        cv2.circle(img, pb, r, color, 3, cv2.LINE_AA)
    return img


# ----------------------------------------------------------------------------
# 6) Pres bölgesi
# ----------------------------------------------------------------------------
def press_density(points: Sequence[Point], bandwidth: float = 6.0, step: float = 0.5) -> np.ndarray:
    """Top kazanılan noktaların Gauss yoğunluğu (max=1'e normalize), şekil (nx, ny); x, y metre ızgarası.
    ``bandwidth`` Gauss'un sigma'sıdır (metre)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    xs = (np.arange(int(round(PITCH_LENGTH / step))) + 0.5) * step
    ys = (np.arange(int(round(PITCH_WIDTH / step))) + 0.5) * step
    ex = np.exp(-((xs[:, None] - pts[:, 0][None, :]) ** 2) / (2 * bandwidth ** 2))
    ey = np.exp(-((ys[:, None] - pts[:, 1][None, :]) ** 2) / (2 * bandwidth ** 2))
    dens = ex @ ey.T   # Gauss ayrışabilir: toplam_i gx_i(x) * gy_i(y)
    m = dens.max()
    return dens / m if m > 0 else dens


def draw_press_zone(img: np.ndarray, geom: BoardGeometry, points: Sequence[Point], bandwidth: float = 6.0,
                    threshold: float = 0.35, color: Color = PRESS_COLOR) -> np.ndarray:
    """Yoğunluğu eşiği aşan bölgeyi yarı saydam sarıyla boyar, üstüne çizgili tarama ve kontur ekler."""
    if len(points) == 0:
        return img
    dens = press_density(points, bandwidth)                    # (nx, ny): satır = x, sütun = y
    left, top, pw, ph = geom.pitch_rect_px()
    big = cv2.resize(np.ascontiguousarray(dens[::-1, :], dtype=np.float32), (pw, ph), interpolation=cv2.INTER_LINEAR)
    mask = big >= threshold
    if not mask.any():
        return img

    ii, jj = np.indices((ph, pw))
    hatch = ((ii + jj) % 18) < 3
    a = mask * 0.22 + (mask & hatch) * 0.38
    roi = img[top:top + ph, left:left + pw].astype(np.float32)
    roi = roi * (1.0 - a[..., None]) + np.array(color, np.float32) * a[..., None]
    roi = np.ascontiguousarray(np.clip(roi, 0, 255).astype(np.uint8))
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(roi, contours, -1, color, 3, cv2.LINE_AA)
    img[top:top + ph, left:left + pw] = roi
    return img


# ----------------------------------------------------------------------------
# 7) Başlık
# ----------------------------------------------------------------------------
def draw_title(img: np.ndarray, title: str, subtitle: str = "") -> np.ndarray:
    """Üstteki boşluğa başlık ve (varsa) alt başlık yazar; metin genişliğe sığacak şekilde küçülür."""
    h, w = img.shape[:2]
    top_h = h * TOP_FRAC

    def fit(text, size, bold):
        size = int(size)
        while size > 12 and _text_width(text, size, bold) > w * 0.92:
            size = int(size * 0.92)
        return size

    if title:
        _draw_text(img, title, (w // 2, int(top_h * (0.36 if subtitle else 0.5))),
                   fit(title, top_h * 0.30, True), (255, 255, 255), (0, 0, 0), True)
    if subtitle:
        _draw_text(img, subtitle, (w // 2, int(top_h * 0.72)),
                   fit(subtitle, top_h * 0.17, False), (210, 225, 210), (0, 0, 0), False)
    return img


# ----------------------------------------------------------------------------
# 8) Video
# ----------------------------------------------------------------------------
def interpolate_players(p_from: Sequence[dict], p_to: Optional[Sequence[dict]], t: float) -> List[dict]:
    """Aynı sıradaki oyuncular arasında doğrusal ara değer (t: 0..1). Takım/etiket ``p_from``'dan alınır."""
    if p_to is None:
        return [dict(p) for p in p_from]
    if len(p_from) != len(p_to):
        raise ValueError("players_from ve players_to aynı uzunlukta olmalı")
    t = min(max(float(t), 0.0), 1.0)
    out = []
    for a, b in zip(p_from, p_to):
        q = dict(a)
        q["x"] = a["x"] + (b["x"] - a["x"]) * t
        q["y"] = a["y"] + (b["y"] - a["y"]) * t
        out.append(q)
    return out


def _scene_background(scene: dict, geom: BoardGeometry) -> np.ndarray:
    """Sahne boyunca değişmeyen katmanlar: saha, pres bölgesi, başlık."""
    img = draw_board(geom.width, geom.height)
    if scene.get("press_points") is not None and len(scene["press_points"]) > 0:
        draw_press_zone(img, geom, scene["press_points"], scene.get("press_bandwidth", 6.0))
    draw_title(img, scene.get("title", ""), scene.get("subtitle", ""))
    return img


def _draw_scene_frame(background: np.ndarray, geom: BoardGeometry, scene: dict, players: Sequence[dict],
                      team_colors) -> np.ndarray:
    img = background.copy()
    for team in scene.get("formation_teams", ()):
        draw_formation_lines(img, geom, players, team, team_colors)
    if scene.get("rings"):
        draw_marking_rings(img, geom, scene["rings"])
    if scene.get("arrows"):
        draw_arrows(img, geom, scene["arrows"], team_colors)
    draw_players(img, geom, players, team_colors)
    return img


def render_scene_image(scene: dict, width: int = 1080, height: int = 1920, t: float = 0.0,
                       team_colors: Optional[Dict[int, Color]] = None) -> np.ndarray:
    """Sahnenin tek karesi (t: 0..1, oyuncular o ana kadar ilerlemiş)."""
    geom = BoardGeometry(width, height)
    players = interpolate_players(scene["players_from"], scene.get("players_to"), t)
    return _draw_scene_frame(_scene_background(scene, geom), geom, scene, players, team_colors)


def render_video(frames_spec: Sequence[dict], out_path, fps: int = 30, width: int = 1080, height: int = 1920,
                 team_colors: Optional[Dict[int, Color]] = None) -> int:
    """Sahne listesini mp4'e (mp4v) yazar; oyuncular sahne içinde ``players_from`` -> ``players_to``
    arasında doğrusal hareket eder. Sahne anahtarları: players_from, players_to (ops.), seconds, title,
    subtitle, arrows, rings, press_points, formation_teams. Yazılan kare sayısını döndürür."""
    geom = BoardGeometry(width, height)
    out_path = str(out_path)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (geom.width, geom.height))
    if not writer.isOpened():
        raise RuntimeError(f"Video yazıcı açılamadı: {out_path}")
    total = 0
    try:
        for scene in frames_spec:
            n = max(1, int(round(float(scene.get("seconds", 1.0)) * fps)))
            background = _scene_background(scene, geom)
            for i in range(n):
                t = i / (n - 1) if n > 1 else 1.0
                players = interpolate_players(scene["players_from"], scene.get("players_to"), t)
                writer.write(_draw_scene_frame(background, geom, scene, players, team_colors))
                total += 1
    finally:
        writer.release()
    return total


# ----------------------------------------------------------------------------
# Demo: 4-1-4-1 (mavi, aşağıdan yukarı) - 3-1-4-2 (kırmızı, yukarıdan aşağı)
# ----------------------------------------------------------------------------
def _demo_players() -> Tuple[List[dict], List[dict]]:
    def team0(shift):
        rows = [(5, [34], ["1"]),
                (24 + shift, [10, 27, 41, 58], ["3", "4", "5", "2"]),
                (36 + shift, [34], ["6"]),
                (46 + shift, [10, 27, 41, 58], ["11", "8", "10", "7"]),
                (57 + shift, [34], ["9"])]
        return [{"x": x, "y": y, "team": 0, "label": lb} for x, ys, lbs in rows for y, lb in zip(ys, lbs)]

    def team1(shift):
        rows = [(100, [34], ["1"]),
                (82 - shift, [17, 34, 51], ["4", "5", "3"]),
                (71 - shift, [34], ["6"]),
                (62 - shift, [8, 26, 42, 60], ["11", "8", "10", "7"]),
                (52 - shift, [26, 42], ["9", "20"])]
        return [{"x": x, "y": y, "team": 1, "label": lb} for x, ys, lbs in rows for y, lb in zip(ys, lbs)]

    return team0(0) + team1(0), team0(4) + team1(4)


def demo_scene() -> dict:
    p_from, p_to = _demo_players()
    return {
        "players_from": p_from, "players_to": p_to, "seconds": 3.0,
        "title": "4-1-4-1  vs  3-1-4-2", "subtitle": "Orta blokta pres ve markaj",
        "formation_teams": [0, 1],
        "arrows": [
            {"from": (46, 41), "to": (58, 47), "team": 0, "dashed": False},
            {"from": (57, 34), "to": (68, 30), "team": 0, "dashed": True},
            {"from": (62, 26), "to": (50, 22), "team": 1, "dashed": False},
        ],
        "rings": [((57, 34), (71, 34)), ((46, 41), (52, 42))],
        "press_points": [(64, 30), (66, 36), (62, 42), (68, 26), (60, 34), (70, 40)],
    }


def run_demo(out_dir) -> Tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    scene = demo_scene()
    png = out / "tactics_board_demo.png"
    mp4 = out / "tactics_board_demo.mp4"
    ok, buf = cv2.imencode(".png", render_scene_image(scene))   # imwrite Türkçe/Unicode yollarda sorun çıkarabilir
    if not ok:
        raise RuntimeError("PNG kodlanamadı")
    buf.tofile(str(png))
    render_video([scene], mp4, fps=30)
    return png, mp4


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Taktik tahtası çizim modülü")
    ap.add_argument("--demo", metavar="CIKTI_KLASORU", help="Örnek PNG ve 3 sn'lik mp4 üretir")
    args = ap.parse_args(argv)
    if not args.demo:
        ap.print_help()
        return 1
    png, mp4 = run_demo(args.demo)
    print(f"PNG: {png}\nMP4: {mp4}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
