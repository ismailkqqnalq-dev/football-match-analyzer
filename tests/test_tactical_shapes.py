"""Hat, diziliş, markaj, pas üçgeni ve paketler: sentetik maç; çıktı yalnız tmp_path'te."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.report import tactical_shapes as shapes  # noqa: E402
from modules.report.tactical_overlay import DRAW_ITEMS, TacticalOverlay, parse_draw_items  # noqa: E402
from tests.test_tactical_overlay import (  # noqa: E402
    FPS, H, W, _changed, _cli, _row, _video, _write_csv,
)

FRAMES = 120  # 4 sn


def _team(prefix, sizes, depths, defends_right):
    """Diziliş kalıbından oyuncular: derinlik takımın kendi kale çizgisinden ölçülür."""
    out = {}
    for line, (size, depth) in enumerate(zip(sizes, depths)):
        for k in range(size):
            x = 105 - depth if defends_right else depth
            y = 68 * (k + 1) / (size + 1) + line      # hatlar ekranda üst üste binmesin
            out[f"{prefix}{line}{k}"] = (x, y)
    return out


def _rows(a, b, holder=None, jitter=0.0):
    rng = np.random.default_rng(1)
    people = [(t, "Team A", xy) for t, xy in a.items()] + [(t, "Team B", xy) for t, xy in b.items()]
    holder = holder or next(iter(b))
    rows = []
    for f in range(FRAMES // 2):
        for tid, team, (x, y) in people:
            dx, dy = rng.uniform(-jitter, jitter, 2)
            rows.append(_row(f, tid, "player", team, x + dx, y + dy))
            if tid == holder:
                rows.append(_row(f, "ball", "ball", None, x + 0.8, y, box_w=4, box_h=4))
    return rows


def _prepare(tmp_path, rows, items, **kwargs):
    overlay = TacticalOverlay(_write_csv(tmp_path, rows), parse_draw_items(items), **kwargs)
    return overlay.prepare(0, FRAMES - 1, FPS, W, H)


def _lines(scene, i=60):
    return [sorted(line) for line in scene.state(i)["shape"]]


def _expected(team, numbers):
    return [sorted(t for t in team if int(t[1]) == n) for n in numbers]


def _formation_match(mirror, a_sizes=(4, 4, 2), a_depths=(22, 33, 44), b_sizes=(3, 2, 5), b_depths=(46, 56, 68)):
    a = _team("a", a_sizes, a_depths, defends_right=not mirror)
    b = _team("b", b_sizes, b_depths, defends_right=mirror)
    return a, b


@pytest.mark.parametrize("mirror", [False, True])
def test_442_lines_and_both_formations_in_both_directions(tmp_path, mirror):
    a, b = _formation_match(mirror)
    scene = _prepare(tmp_path, _rows(a, b), "shape,formation")
    assert scene.warnings == []
    assert scene.defending_team == "Team A"
    assert [text for _, text in scene.formation] == ["Savunma 4-4-2", "Hücum 3-2-5"]
    assert _lines(scene) == _expected(a, (0, 1, 2))
    assert _changed(scene, 60).sum() > 100


def test_4231_draws_three_lines_and_not_the_lone_striker(tmp_path):
    a, b = _formation_match(False, (4, 2, 3, 1), (20, 29, 38, 48), (4, 4, 2), (44, 55, 66))
    scene = _prepare(tmp_path, _rows(a, b), "shape,formation")
    assert ("Team A", "Savunma 4-2-3-1") in scene.formation
    assert _lines(scene) == _expected(a, (0, 1, 2))


def test_shape_of_the_team_with_the_ball(tmp_path):
    a, b = _formation_match(False)
    scene = _prepare(tmp_path, _rows(a, b), "shape", shape_team="attacking")
    assert _lines(scene) == _expected(b, (0, 1, 2))
    with pytest.raises(ValueError):
        TacticalOverlay(_write_csv(tmp_path, _rows(a, b)), parse_draw_items("shape"), shape_team="x")


def test_shape_and_formation_are_steady_under_position_noise(tmp_path):
    a, b = _formation_match(False)
    scene = _prepare(tmp_path, _rows(a, b, jitter=1.0), "shape,formation")
    configurations = {str(_lines(scene, i)) for i in range(FRAMES)}
    assert configurations == {str(_expected(a, (0, 1, 2)))}
    assert [text for _, text in scene.formation] == ["Savunma 4-4-2", "Hücum 3-2-5"]


def test_missing_players_write_no_formation_and_warn(tmp_path):
    a, b = _formation_match(False)
    for tid in ("a00", "a01", "a10"):          # kadraj dışında: 7 oyuncu görünüyor
        del a[tid]
    scene = _prepare(tmp_path, _rows(a, b), "formation")
    assert [text for _, text in scene.formation] == ["Hücum 3-2-5"]
    assert any("Savunma dizilişi yazılmadı" in w and "en fazla 7" in w for w in scene.warnings)


def test_no_formation_when_more_than_ten_are_counted(tmp_path):
    a, b = _formation_match(False)
    a["a99"] = (75.0, 60.0)
    scene = _prepare(tmp_path, _rows(a, b), "formation", defending_team="Team A")
    assert all(team != "Team A" for team, _ in scene.formation)
    assert any("10'dan fazla" in w for w in scene.warnings)


def test_scattered_team_gets_neither_lines_nor_formation(tmp_path):
    a, b = _formation_match(False)
    a = {tid: (100 - 4.0 * k, 4 + 6.0 * k) for k, tid in enumerate(a)}    # merdiven: hat yok
    scene = _prepare(tmp_path, _rows(a, b), "shape,formation", defending_team="Team A")
    assert all(_lines(scene, i) == [] for i in range(FRAMES))
    assert all(team != "Team A" for team, _ in scene.formation)
    assert any("Takım hatları çizilmedi" in w for w in scene.warnings)


def test_one_team_only_does_not_crash(tmp_path):
    a, _ = _formation_match(False)
    scene = _prepare(tmp_path, _rows(a, {}, holder="a00"), "all", defending_team="Team A")
    assert scene.state(60)["marking"] == [] and len(_lines(scene)) == 3


# ---------------------------------------------------------------- markaj

def _walk(seconds, start, speed=(1.0, 0.0)):
    """(kare, 5): pitch_x, pitch_y, ayak_x, ayak_y, boy."""
    t = np.arange(int(seconds * FPS)) / FPS
    x, y = start[0] + speed[0] * t, start[1] + speed[1] * t
    return np.column_stack([x, y, 10 * x, 10 * y, np.full(len(t), 40.0)])


def test_marking_bonds_only_the_pair_that_travels_together():
    defenders = np.stack([_walk(4, (50, 30)), _walk(4, (50, 27.4))])
    attackers = np.stack([_walk(4, (51.5, 30)), _walk(4, (80, 30))])
    pairs = shapes.marking_pairs(defenders, attackers, FPS)
    assert all(frame == [(0, 0)] for frame in pairs[30:90])     # rakip tek bağda, yakın olanda


def test_passing_by_is_not_marking():
    defenders = _walk(4, (50, 30), (0.0, 0.0))[None]
    attackers = _walk(4, (50, 18), (0.0, 6.0))[None]            # koşarak yanından geçer
    assert not any(shapes.marking_pairs(defenders, attackers, FPS))


# ---------------------------------------------------------------- pas üçgeni

def _passing(mates, rivals=(), holder_known=True, seconds=2.0):
    points = [(0.0, 0.0), *mates, *rivals]
    n = int(seconds * FPS)
    xy = np.repeat(np.array(points, dtype=float)[:, None], n, axis=1)
    sides = ["Team A"] * (len(mates) + 1) + ["Team B"] * len(rivals)
    holders = [0 if holder_known else None] * n
    return shapes.passing_shapes(xy, sides, np.ones(len(points), dtype=bool), holders, FPS)


def test_triangle_and_diamond():
    assert sorted(_passing([(10, 8), (10, -8)])[30]) == [0, 1, 2]
    diamond = _passing([(10, 9), (17, 0), (10, -9)])[30]
    assert diamond[0] == 0 and diamond[1:] in ([1, 2, 3], [3, 2, 1])     # açı sırasında


def test_blocked_or_distant_teammate_is_not_offered():
    mates = [(10, 8), (10, -8), (12, 0)]
    assert sorted(_passing(mates, rivals=[(6.0, 0.0)])[30]) == [0, 1, 2]        # ortadaki kapalı
    assert not any(_passing([(10, 8), (10, -8)], rivals=[(5.0, 4.0)]))          # tek yol kaldı
    assert not any(_passing([(10, 8), (40, -8)]))                               # çok uzak
    assert not any(_passing([(10, 0.5), (20, 1.0)]))                            # aynı doğrultu


def test_no_triangle_without_a_known_holder():
    assert not any(_passing([(10, 8), (10, -8)], holder_known=False))


def test_triangle_does_not_blink_when_a_rival_briefly_crosses_the_lane():
    n = 60
    xy = np.repeat(np.array([(0, 0), (10, 8), (10, -8), (30, 30)], dtype=float)[:, None], n, axis=1)
    xy[3, 30:33] = (5.0, 4.0)
    out = shapes.passing_shapes(xy, ["Team A"] * 3 + ["Team B"], np.ones(4, dtype=bool), [0] * n, FPS)
    assert {tuple(shape) for shape in out} == {tuple(out[0])} and len(out[0]) == 3


def test_overlay_draws_triangle_and_bond(tmp_path):
    a = {"a1": (70.0, 34.0), "a2": (80.0, 10.0), "a3": (80.0, 58.0), "a4": (85.0, 34.0)}
    b = {"b1": (60.0, 34.0), "b2": (68.0, 24.0), "b3": (68.0, 46.0), "b4": (71.5, 34.0)}
    scene = _prepare(tmp_path, _rows(a, b, holder="b1"), "marking,triangles", defending_team="Team A")
    state = scene.state(60)
    assert state["marking"] == [("a1", "b4")]
    assert state["triangle"][0] == "b1" and set(state["triangle"][1:]) <= {"b2", "b3", "b4"}
    assert _changed(scene, 60).sum() > 500


# ---------------------------------------------------------------- paketler ve CLI

def test_package_names():
    assert parse_draw_items("defense") == {"line", "shape", "marking", "formation", "rings"}
    assert parse_draw_items("attack") == {"ball", "triangles", "formation", "rings"}
    assert parse_draw_items("all") == set(DRAW_ITEMS)
    assert parse_draw_items("attack, marking") == {"ball", "triangles", "formation", "rings", "marking"}
    with pytest.raises(ValueError, match="defense, attack, all"):
        parse_draw_items("defence")


def test_cli_accepts_package_and_shape_team(tmp_path):
    a, b = _formation_match(False)
    csv = _write_csv(tmp_path, _rows(a, b))
    video = _video(tmp_path)
    _, result = _cli(tmp_path, video, "--draw", "defense", "--shape-team", "attacking", "--tracking", csv)
    assert result["playlist"]["clip_count"] == 1
