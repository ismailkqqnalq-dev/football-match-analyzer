"""
formation.py
------------
Takip verisinden (tracking_data.csv / DataFrame) takım dizilişlerini çıkaran ve
``modules.tactics_board`` üzerinde dikey taktik tahtası PNG'si üreten modül.

Girdi sütunları: frame_idx, timestamp_sec, track_id, class_name, team,
pitch_x (0..105 m), pitch_y (0..68 m), on_pitch.

CLI kullanımı:
    python -m modules.formation <csv_yolu> --out <png_yolu>
"""

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules import tactics_board as tb
from modules.analytics_common import _bool_mask

PLAYER_CLASS_NAMES = frozenset({"person", "player", "goalkeeper"})
EXCLUDED_TEAM_NAMES = frozenset({"referee", "ref", "goalkeeper", "nan", "none", "null", ""})
DEFAULT_MIN_SAMPLES = 10
GOALKEEPER_MAX_DEPTH_M = 20.0
AVG_COLUMNS = ["team", "track_id", "x", "y", "samples", "is_goalkeeper"]


def _is_missing(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, (float, np.floating)) and (math.isnan(float(val)) or math.isinf(float(val))):
        return True
    try:
        if bool(pd.isna(val)):
            return True
    except (TypeError, ValueError):
        pass
    return False


def _normalize_team_value(val: Any) -> Any:
    if _is_missing(val):
        return None
    if isinstance(val, str):
        s = val.strip()
        if s.lower() in EXCLUDED_TEAM_NAMES:
            return None
        return s
    s = str(val).strip()
    if s.lower() in EXCLUDED_TEAM_NAMES:
        return None
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, (np.floating, float)) and float(val).is_integer():
        return int(val)
    return val


def _normalize_track_id(val: Any) -> Any:
    if _is_missing(val):
        return None
    if isinstance(val, str):
        s = val.strip()
        if not s or s.lower() in {"nan", "none", "null", "ball"}:
            return None
        return s
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        return int(val) if float(val).is_integer() else float(val)
    s = str(val).strip()
    if not s or s.lower() in {"nan", "none", "null", "ball"}:
        return None
    return s


def _format_label(track_id: Any) -> str:
    if isinstance(track_id, (np.floating, float)) and float(track_id).is_integer():
        return str(int(track_id))
    return str(track_id)


def _to_player_dicts(players_or_df: Any, team: Any = None) -> List[dict]:
    """DataFrame veya sözlük listesini ``tactics_board`` uyumlu oyuncu sözlüklerine dönüştürür."""
    if isinstance(players_or_df, pd.DataFrame):
        if players_or_df.empty:
            return []
        rows = players_or_df.to_dict(orient="records")
    else:
        rows = list(players_or_df)

    out: List[dict] = []
    for row in rows:
        row_team = row.get("team")
        if team is not None and row_team != team:
            continue
        x_val = row.get("x", row.get("pitch_x"))
        y_val = row.get("y", row.get("pitch_y"))
        if _is_missing(x_val) or _is_missing(y_val):
            continue
        xf, yf = float(x_val), float(y_val)
        if not (math.isfinite(xf) and math.isfinite(yf)):
            continue
        tid = row.get("track_id", row.get("label", ""))
        samples_val = row.get("samples", 1)
        out.append({
            "team": row_team,
            "track_id": tid,
            "x": xf,
            "y": yf,
            "samples": int(samples_val) if not _is_missing(samples_val) else 1,
            "is_goalkeeper": bool(row.get("is_goalkeeper", False)),
            "label": str(row.get("label") if row.get("label") not in (None, "") else _format_label(tid)),
        })
    return out


def average_positions(df: pd.DataFrame, min_samples: int = DEFAULT_MIN_SAMPLES) -> pd.DataFrame:
    """Oyuncu satırlarından (top ve hakem hariç) takım ve ``track_id`` başına ortalama konumu hesaplar.

    Parametreler:
        df: ``track_id, class_name, team, pitch_x, pitch_y`` (ve opsiyonel ``on_pitch``) içeren DataFrame.
        min_samples: Bir izin tutulması için gereken en az geçerli gözlem sayısı.

    Döndürür:
        ``team, track_id, x, y, samples, is_goalkeeper`` sütunlarına sahip DataFrame.
    """
    required = {"track_id", "class_name", "team", "pitch_x", "pitch_y"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"Eksik sütun(lar): {sorted(missing_cols)}")

    if df.empty:
        return pd.DataFrame(columns=AVG_COLUMNS)

    threshold = max(1, int(min_samples))

    cls_norm = df["class_name"].astype("string").str.strip().str.lower()
    mask = cls_norm.isin(PLAYER_CLASS_NAMES).to_numpy(dtype=bool)

    if "on_pitch" in df.columns:
        mask &= _bool_mask(df["on_pitch"], na_value=True)

    px = pd.to_numeric(df["pitch_x"], errors="coerce").to_numpy(dtype=np.float64)
    py = pd.to_numeric(df["pitch_y"], errors="coerce").to_numpy(dtype=np.float64)
    mask &= np.isfinite(px) & np.isfinite(py)

    if not mask.any():
        return pd.DataFrame(columns=AVG_COLUMNS)

    filtered = pd.DataFrame({
        "team": [_normalize_team_value(v) for v in df.loc[mask, "team"]],
        "track_id": [_normalize_track_id(v) for v in df.loc[mask, "track_id"]],
        "x": px[mask],
        "y": py[mask],
        "is_goalkeeper": (cls_norm.loc[mask] == "goalkeeper").to_numpy(dtype=bool),
    })
    filtered = filtered[filtered["team"].notna() & filtered["track_id"].notna()]
    if filtered.empty:
        return pd.DataFrame(columns=AVG_COLUMNS)

    # Takım + track_id bazında gruplayıp örnek eşiğinin altındaki gürültülü izleri ele
    grouped = (
        filtered.groupby(["team", "track_id"], sort=False, as_index=False)
        .agg(
            x=("x", "mean"),
            y=("y", "mean"),
            samples=("x", "size"),
            is_goalkeeper=("is_goalkeeper", "any"),
        )
    )
    grouped = grouped[grouped["samples"] >= threshold].copy()
    if grouped.empty:
        return pd.DataFrame(columns=AVG_COLUMNS)

    grouped["_team_sort"] = grouped["team"].astype(str)
    grouped["_tid_sort"] = grouped["track_id"].astype(str)
    grouped = (
        grouped.sort_values(
            by=["_team_sort", "samples", "_tid_sort"],
            ascending=[True, False, True],
        )
        .drop(columns=["_team_sort", "_tid_sort"])
        .reset_index(drop=True)
    )
    return grouped[AVG_COLUMNS]


def pick_eleven(avg: Any, team: Any) -> List[dict]:
    """Bir takım için en fazla örneği olan en fazla 11 oyuncuyu döndürür."""
    pool = _to_player_dicts(avg, team=team)
    pool.sort(key=lambda p: (-p["samples"], str(p["track_id"])))
    return pool[:11]


def _goal_distance(player: dict, goal_x: float) -> float:
    return math.hypot(player["x"] - goal_x, player["y"] - (tb.PITCH_WIDTH / 2.0))


def attack_direction(avg: Any, team: Any = None) -> int:
    """Takımın kalecisini bularak hücum yönünü döndürür (``+1``: x=0 -> 105, ``-1``: x=105 -> 0)."""
    pool = _to_player_dicts(avg, team=team)
    if not pool:
        raise ValueError(f"Hücum yönü için oyuncu bulunamadı (team={team!r})")

    explicit_gks = [p for p in pool if p.get("is_goalkeeper")]
    if explicit_gks:
        gk = min(
            explicit_gks,
            key=lambda p: min(_goal_distance(p, 0.0), _goal_distance(p, tb.PITCH_LENGTH)),
        )
        return 1 if gk["x"] < (tb.PITCH_LENGTH / 2.0) else -1

    if len(pool) == 1:
        return 1 if pool[0]["x"] < (tb.PITCH_LENGTH / 2.0) else -1

    # Kaleci sınıf etiketi yoksa kendi kalesine en yakın (en gerideki) oyuncuyu aday al
    p_low = min(pool, key=lambda p: (_goal_distance(p, 0.0), p["x"]))
    p_high = min(pool, key=lambda p: (_goal_distance(p, tb.PITCH_LENGTH), -p["x"]))
    d_low = _goal_distance(p_low, 0.0)
    d_high = _goal_distance(p_high, tb.PITCH_LENGTH)

    if abs(d_low - d_high) > 1e-6:
        return 1 if d_low < d_high else -1

    mean_x = float(np.mean([p["x"] for p in pool]))
    return 1 if mean_x <= (tb.PITCH_LENGTH / 2.0) else -1


def _find_goalkeeper_index(
    team_players: Sequence[dict],
    direction: int,
    allow_missing_gk: bool = False,
    max_dx: float = tb.DEFAULT_LINE_GAP_M,
) -> Optional[int]:
    if not team_players:
        return None

    own_goal_x = 0.0 if direction == 1 else tb.PITCH_LENGTH
    explicit_idxs = [i for i, p in enumerate(team_players) if p.get("is_goalkeeper")]
    if explicit_idxs:
        return min(explicit_idxs, key=lambda i: _goal_distance(team_players[i], own_goal_x))

    # Kendi kalesine en yakın / en gerideki oyuncu
    gk_idx = min(
        range(len(team_players)),
        key=lambda i: (
            _goal_distance(team_players[i], own_goal_x),
            team_players[i]["x"] if direction == 1 else -team_players[i]["x"],
        ),
    )
    if not allow_missing_gk or len(team_players) >= 11:
        return gk_idx

    # Eksik kadroda kalecinin kendisi sahada olmayabilir: yalnızca tek başına veya kale yakınıysa kaleci say
    lines = tb.cluster_lines(team_players, team=None, max_dx=max_dx)
    if direction == -1:
        lines = list(reversed(lines))
    own_depth = (
        team_players[gk_idx]["x"]
        if direction == 1
        else (tb.PITCH_LENGTH - team_players[gk_idx]["x"])
    )
    if (lines and len(lines[0]) == 1) or own_depth <= GOALKEEPER_MAX_DEPTH_M:
        return gk_idx
    return None


def normalize_team_positions(
    players: Sequence[dict],
    target_dir: int,
    current_dir: Optional[int] = None,
) -> List[dict]:
    """Takımın oyuncularını tahtada ``target_dir`` (``+1`` yukarı, ``-1`` aşağı) yönüne çevirir."""
    if target_dir not in (1, -1):
        raise ValueError("target_dir +1 veya -1 olmalıdır")
    pool = _to_player_dicts(players)
    if not pool:
        return []
    cur = attack_direction(pool) if current_dir is None else int(current_dir)
    if cur == target_dir:
        return [dict(p) for p in pool]

    flipped: List[dict] = []
    for p in pool:
        q = dict(p)
        q["x"] = tb.PITCH_LENGTH - p["x"]
        q["y"] = tb.PITCH_WIDTH - p["y"]
        flipped.append(q)
    return flipped


def normalize_match_positions(
    team_players_map: Dict[Any, Sequence[dict]],
) -> Tuple[List[dict], Dict[Any, int]]:
    """İki takımı tahtada karşılıklı (ilki alttan yukarı +1, ikincisi yukarıdan aşağı -1) yerleştirir."""
    teams = list(team_players_map.keys())
    combined: List[dict] = []
    target_dirs: Dict[Any, int] = {}
    for idx, team in enumerate(teams):
        target = 1 if idx == 0 else -1
        target_dirs[team] = target
        team_list = _to_player_dicts(team_players_map[team], team=team)
        if not team_list:
            continue
        cur_dir = attack_direction(team_list, team=team)
        combined.extend(normalize_team_positions(team_list, target_dir=target, current_dir=cur_dir))
    return combined, target_dirs


def infer_formation(
    players: Any,
    team: Any = None,
    max_dx: float = tb.DEFAULT_LINE_GAP_M,
) -> str:
    """Kaleci hariç oyuncuları ``tactics_board.cluster_lines`` ile kümeleyerek dizilişi döndürür."""
    pool = _to_player_dicts(players, team=team)
    if not pool:
        return "(eksik: 11)"

    direction = attack_direction(pool)
    gk_idx = _find_goalkeeper_index(
        pool,
        direction=direction,
        allow_missing_gk=True,
        max_dx=max_dx,
    )
    outfield = [p for i, p in enumerate(pool) if i != gk_idx]

    lines = tb.cluster_lines(outfield, team=None, max_dx=max_dx)
    if direction == -1:
        # cluster_lines küçükten büyüğe x sıralar; -1 yönünde savunma yüksek x tarafındadır
        lines = list(reversed(lines))

    formation_text = "-".join(str(len(line)) for line in lines) if lines else ""
    missing = 11 - len(pool)
    if missing > 0:
        suffix = f"(eksik: {missing})"
        return f"{formation_text} {suffix}".strip()
    return formation_text


def _select_teams(avg: pd.DataFrame) -> List[Any]:
    if avg.empty:
        return []
    totals = (
        avg.groupby("team", sort=False)["samples"]
        .sum()
        .to_dict()
    )
    unique_teams = list(totals.keys())

    def _sort_key(t: Any) -> Tuple[int, int, str]:
        if t == "Team A":
            return (0, 0, "Team A")
        if t == "Team B":
            return (0, 1, "Team B")
        return (1, -int(totals[t]), str(t))

    return sorted(unique_teams, key=_sort_key)[:2]


def render_formation_png(
    df: pd.DataFrame,
    out_path: Any,
    title: Optional[str] = None,
    min_samples: int = DEFAULT_MIN_SAMPLES,
    max_dx: float = tb.DEFAULT_LINE_GAP_M,
) -> Dict[str, Any]:
    """Takip verisinden iki takımın dizilişini çıkarır ve taktik tahtası PNG'si yazar."""
    avg = average_positions(df, min_samples=min_samples)
    if avg.empty:
        raise ValueError(
            "Geçerli saha konumu (pitch_x, pitch_y) ve yeterli örnek içeren oyuncu verisi bulunamadı."
        )

    teams = _select_teams(avg)
    team_players: Dict[Any, List[dict]] = {}
    formations: Dict[Any, str] = {}
    counts: Dict[Any, int] = {}

    for t in teams:
        eleven = pick_eleven(avg, t)
        team_players[t] = eleven
        counts[t] = len(eleven)
        formations[t] = infer_formation(eleven, team=t, max_dx=max_dx)

    normalized_players, target_dirs = normalize_match_positions(team_players)
    team_colors = {
        t: tb.DEFAULT_TEAM_COLORS.get(idx, tb.NEUTRAL_COLOR)
        for idx, t in enumerate(teams)
    }

    final_title = title if title is not None else " vs ".join(formations[t] for t in teams)
    if len(teams) == 2:
        subtitle = f"{teams[0]} (Mavi)  |  {teams[1]} (Kırmızı)"
    else:
        subtitle = f"{teams[0]} (Mavi)"

    scene = {
        "players_from": normalized_players,
        "title": final_title,
        "subtitle": subtitle,
        "formation_teams": teams,
    }
    img = tb.render_scene_image(scene, team_colors=team_colors)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError(f"PNG kodlanamadı: {out}")
    buf.tofile(str(out))

    return {
        "out_path": out,
        "title": final_title,
        "formations": formations,
        "counts": counts,
        "directions": target_dirs,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Takip verisinden takım dizilişi ve taktik tahtası üretici")
    ap.add_argument("csv_path", help="Takip CSV dosyasının yolu (tracking_data.csv biçimi)")
    ap.add_argument("--out", required=True, metavar="PNG_YOLU", help="Çıktı PNG dosyasının yolu")
    ap.add_argument("--title", default=None, help="Özel başlık (varsayılan: iki takımın dizilişi)")
    ap.add_argument(
        "--min-samples",
        type=int,
        default=DEFAULT_MIN_SAMPLES,
        help=f"Oyuncu izi için en az örnek sayısı (varsayılan: {DEFAULT_MIN_SAMPLES})",
    )
    ap.add_argument(
        "--max-dx",
        type=float,
        default=tb.DEFAULT_LINE_GAP_M,
        help=f"Hat kümeleme x eşiği metre (varsayılan: {tb.DEFAULT_LINE_GAP_M})",
    )
    args = ap.parse_args(argv)

    csv_file = Path(args.csv_path)
    if not csv_file.exists():
        print(f"Hata: CSV dosyası bulunamadı: {csv_file}", file=sys.stderr)
        return 1

    df = pd.read_csv(csv_file)
    try:
        res = render_formation_png(
            df,
            args.out,
            title=args.title,
            min_samples=args.min_samples,
            max_dx=args.max_dx,
        )
    except ValueError as exc:
        print(f"Hata: {exc}", file=sys.stderr)
        return 1

    print(f"PNG: {res['out_path']}")
    print(f"Başlık: {res['title']}")
    for team, form in res["formations"].items():
        print(f"  {team} ({res['counts'][team]} oyuncu): {form}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
