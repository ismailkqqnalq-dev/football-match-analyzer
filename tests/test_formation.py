import subprocess
import sys

import cv2
import numpy as np
import pandas as pd
import pytest

from modules import formation as fm
from modules import tactics_board as tb


def _make_team_rows(
    team: str,
    layout: list,
    start_tid: int,
    n_frames: int = 20,
    noise_std: float = 1.2,
    seed: int = 42,
    class_names=None,
) -> list:
    """Sentetik çok kareli (gürültülü) takım takip satırları üretir."""
    rng = np.random.default_rng(seed)
    rows = []
    for offset, (x, y) in enumerate(layout):
        tid = start_tid + offset
        cls = class_names[offset] if class_names is not None else "person"
        xs = np.clip(x + rng.normal(0.0, noise_std, size=n_frames), 0.5, tb.PITCH_LENGTH - 0.5)
        ys = np.clip(y + rng.normal(0.0, noise_std, size=n_frames), 0.5, tb.PITCH_WIDTH - 0.5)
        # Ortalama tam merkeze yakın kalsın diye örneklerin ortalamasını hedefe çek
        xs = xs - xs.mean() + x
        ys = ys - ys.mean() + y
        for f in range(n_frames):
            rows.append({
                "frame_idx": f,
                "timestamp_sec": round(f * 0.04, 2),
                "track_id": str(tid),
                "class_name": cls,
                "team": team,
                "pitch_x": float(xs[f]),
                "pitch_y": float(ys[f]),
                "on_pitch": True,
            })
    return rows


def _layout_442_plus() -> list:
    return (
        [(6.0, 34.0)]
        + [(24.0, y) for y in (10.0, 26.0, 42.0, 58.0)]
        + [(44.0, y) for y in (10.0, 26.0, 42.0, 58.0)]
        + [(64.0, y) for y in (24.0, 44.0)]
    )


def _layout_433_minus() -> list:
    return (
        [(99.0, 34.0)]
        + [(81.0, y) for y in (10.0, 26.0, 42.0, 58.0)]
        + [(62.0, y) for y in (18.0, 34.0, 50.0)]
        + [(42.0, y) for y in (14.0, 34.0, 54.0)]
    )


def test_infer_formation_442_and_433_with_noisy_samples():
    rows = _make_team_rows("Team A", _layout_442_plus(), start_tid=1, n_frames=25, noise_std=1.5, seed=7)
    rows += _make_team_rows("Team B", _layout_433_minus(), start_tid=20, n_frames=25, noise_std=1.5, seed=11)
    df = pd.DataFrame(rows)

    avg = fm.average_positions(df, min_samples=10)
    a_players = fm.pick_eleven(avg, "Team A")
    b_players = fm.pick_eleven(avg, "Team B")

    assert len(a_players) == 11
    assert len(b_players) == 11
    assert fm.infer_formation(a_players, "Team A") == "4-4-2"
    assert fm.infer_formation(b_players, "Team B") == "4-3-3"


def test_attack_direction_identifies_goalkeeper_both_ends():
    df = pd.DataFrame(
        _make_team_rows("Team A", _layout_442_plus(), start_tid=1, n_frames=15, noise_std=0.4)
        + _make_team_rows("Team B", _layout_433_minus(), start_tid=20, n_frames=15, noise_std=0.4)
    )
    avg = fm.average_positions(df, min_samples=5)

    assert fm.attack_direction(avg, "Team A") == 1
    assert fm.attack_direction(avg, "Team B") == -1

    # Açık 'goalkeeper' sınıfı verildiğinde de doğru yön bulunur
    a_list = fm.pick_eleven(avg, "Team A")
    gk = min(a_list, key=lambda p: p["x"])
    assert abs(gk["x"] - 6.0) < 1.0


def test_normalize_match_positions_places_teams_in_opposite_halves():
    # Her iki takım da aynı (+1) yönde başlasa bile normalizasyon onları karşılıklı koyar
    same_dir_a = fm.pick_eleven(
        fm.average_positions(
            pd.DataFrame(_make_team_rows("Team A", _layout_442_plus(), start_tid=1, n_frames=12, noise_std=0.2)),
            min_samples=5,
        ),
        "Team A",
    )
    flipped_433 = [(tb.PITCH_LENGTH - x, tb.PITCH_WIDTH - y) for x, y in _layout_433_minus()]
    same_dir_b = fm.pick_eleven(
        fm.average_positions(
            pd.DataFrame(_make_team_rows("Team B", flipped_433, start_tid=20, n_frames=12, noise_std=0.2)),
            min_samples=5,
        ),
        "Team B",
    )

    assert fm.attack_direction(same_dir_a, "Team A") == 1
    assert fm.attack_direction(same_dir_b, "Team B") == 1

    norm_players, target_dirs = fm.normalize_match_positions({"Team A": same_dir_a, "Team B": same_dir_b})
    assert target_dirs == {"Team A": 1, "Team B": -1}
    assert fm.attack_direction(norm_players, "Team A") == 1
    assert fm.attack_direction(norm_players, "Team B") == -1

    a_gk = min([p for p in norm_players if p["team"] == "Team A"], key=lambda p: p["x"])
    b_gk = max([p for p in norm_players if p["team"] == "Team B"], key=lambda p: p["x"])
    assert a_gk["x"] < 15.0
    assert b_gk["x"] > 90.0


def test_infer_formation_reports_missing_players_honestly():
    # 1 kaleci + 8 saha oyuncusu (4-3-1) -> 2 eksik
    partial_with_gk = (
        [(6.0, 34.0)]
        + [(24.0, y) for y in (10.0, 26.0, 42.0, 58.0)]
        + [(44.0, y) for y in (18.0, 34.0, 50.0)]
        + [(64.0, 34.0)]
    )
    players = [{"x": x, "y": y, "team": "Team A", "track_id": i} for i, (x, y) in enumerate(partial_with_gk)]
    assert fm.infer_formation(players, "Team A") == "4-3-1 (eksik: 2)"

    # Kaleci sahada yok, sadece 10 saha oyuncusu var -> 4-4-2 (eksik: 1)
    outfield_only = _layout_442_plus()[1:]
    players_no_gk = [{"x": x, "y": y, "team": "Team A", "track_id": i} for i, (x, y) in enumerate(outfield_only)]
    assert fm.infer_formation(players_no_gk, "Team A") == "4-4-2 (eksik: 1)"

    assert fm.infer_formation([], "Team A") == "(eksik: 11)"


def test_average_positions_excludes_ball_referee_offpitch_and_low_samples():
    rows = _make_team_rows("Team A", _layout_442_plus(), start_tid=1, n_frames=12, noise_std=0.2)
    # Top satırları (hem class_name='ball' hem track_id='ball')
    for f in range(15):
        rows.append({
            "frame_idx": f, "timestamp_sec": f * 0.04, "track_id": "ball",
            "class_name": "ball", "team": None, "pitch_x": 50.0, "pitch_y": 34.0, "on_pitch": True,
        })
        # Hakem (team='Referee' veya class_name='referee')
        rows.append({
            "frame_idx": f, "timestamp_sec": f * 0.04, "track_id": "99",
            "class_name": "person", "team": "Referee", "pitch_x": 52.5, "pitch_y": 34.0, "on_pitch": True,
        })
        rows.append({
            "frame_idx": f, "timestamp_sec": f * 0.04, "track_id": "100",
            "class_name": "referee", "team": "Team A", "pitch_x": 40.0, "pitch_y": 34.0, "on_pitch": True,
        })
    # Saha dışı (on_pitch=False) ve NaN konumlu satırlar
    for f in range(15):
        rows.append({
            "frame_idx": f, "timestamp_sec": f * 0.04, "track_id": "101",
            "class_name": "player", "team": "Team A", "pitch_x": 110.0, "pitch_y": 20.0, "on_pitch": False,
        })
        rows.append({
            "frame_idx": f, "timestamp_sec": f * 0.04, "track_id": "102",
            "class_name": "player", "team": "Team A", "pitch_x": np.nan, "pitch_y": 20.0, "on_pitch": np.nan,
        })
    # Eşiğin altında kalan kısa gürültü izi (3 örnek < min_samples=10)
    for f in range(3):
        rows.append({
            "frame_idx": f, "timestamp_sec": f * 0.04, "track_id": "103",
            "class_name": "player", "team": "Team A", "pitch_x": 30.0, "pitch_y": 30.0, "on_pitch": True,
        })

    # Ekstra 2 geçerli yedek iz (12 örnek ama daha az örnekli, pick_eleven 11 ile sınırlamalı)
    rows += _make_team_rows("Team A", [(18.0, 20.0), (18.0, 48.0)], start_tid=50, n_frames=10, noise_std=0.1)

    df = pd.DataFrame(rows)
    avg = fm.average_positions(df, min_samples=10)

    assert set(avg["team"].unique()) == {"Team A"}
    tids = set(avg["track_id"].tolist())
    assert not {"ball", "99", "100", "101", "102", "103"} & tids
    assert len(avg) == 13
    assert len(fm.pick_eleven(avg, "Team A")) == 11


def test_render_formation_png_and_cli_create_valid_image(tmp_path):
    rows = _make_team_rows("Team A", _layout_442_plus(), start_tid=1, n_frames=15, noise_std=0.5, seed=3)
    rows += _make_team_rows("Team B", _layout_433_minus(), start_tid=20, n_frames=15, noise_std=0.5, seed=5)
    df = pd.DataFrame(rows)

    out_png = tmp_path / "formation.png"
    res = fm.render_formation_png(df, out_png, min_samples=10)
    assert res["title"] == "4-4-2 vs 4-3-3"
    assert out_png.exists() and out_png.stat().st_size > 0

    img = cv2.imdecode(np.fromfile(str(out_png), np.uint8), cv2.IMREAD_COLOR)
    assert img is not None and img.shape == (1920, 1080, 3)

    # CLI testi
    csv_path = tmp_path / "sample.csv"
    cli_png = tmp_path / "cli_out.png"
    df.to_csv(csv_path, index=False)
    proc = subprocess.run(
        [sys.executable, "-m", "modules.formation", str(csv_path), "--out", str(cli_png)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert cli_png.exists() and cli_png.stat().st_size > 0
    assert "4-4-2 vs 4-3-3" in proc.stdout


def test_render_formation_png_rejects_empty_pitch_coords(tmp_path):
    df = pd.DataFrame([
        {
            "frame_idx": 0, "timestamp_sec": 0.0, "track_id": "1",
            "class_name": "person", "team": "Team A",
            "pitch_x": np.nan, "pitch_y": np.nan, "on_pitch": np.nan,
        }
    ])
    out_png = tmp_path / "should_not_exist.png"
    with pytest.raises(ValueError):
        fm.render_formation_png(df, out_png)
    assert not out_png.exists()
