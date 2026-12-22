"""formation_phases: sentetik veriyle kimlikten bağımsız diziliş tahmini testleri."""
import json

import numpy as np
import pandas as pd

from modules.formation_phases import write_formation_phases

HZ = 2.0
FPS = 50.0

DEF = [(30, 10), (30, 26), (30, 42), (30, 58)]
SHAPES = {
    "4-4-2": DEF + [(52, 10), (52, 26), (52, 42), (52, 58), (75, 26), (75, 42)],
    "4-3-3": DEF + [(52, 17), (52, 34), (52, 51), (75, 12), (75, 34), (75, 56)],
    "3-5-2": [(28, 14), (28, 34), (28, 54)] + [(50, 6), (50, 20), (50, 34), (50, 48), (50, 62), (76, 26), (76, 42)],
}


def _make_run(tmp_path, shapes, seconds=300, flip_at=None, drop=1, seed=3, gk_class=True, phase_fn=None,
              sec_start=0.0):
    """shapes: {takım: diziliş adı | fonksiyon(t)->ad}. Takım A +x, B -x yönünde hücum eder."""
    rng = np.random.default_rng(seed)
    rows, poss = [], []
    n = int(seconds * HZ)
    tid = 1
    for i in range(n):
        t = sec_start + i / HZ
        fr = int(round(t * FPS))
        flipped = flip_at is not None and t >= flip_at
        owner = None
        if phase_fn is not None:
            owner = phase_fn(t)
        poss.append({"frame_idx": fr, "timestamp_sec": t, "smoothed_team": owner})
        for team, sgn in (("Team A", 1), ("Team B", -1)):
            spec = shapes[team]
            name = spec(t, owner == team) if callable(spec) else spec
            pts = np.array(SHAPES[name], dtype=float)
            pts[:, 0] += 6 * np.sin(t / 20.0)                      # blok kayması
            pts += rng.normal(0, 2.0, pts.shape)                   # gürültü
            keep = rng.permutation(10)[: 10 - rng.integers(0, drop + 1)]   # eksik oyuncu
            pts = pts[keep]
            gk = np.array([[6.0, 34.0]]) + rng.normal(0, 0.5, (1, 2))
            allp = np.vstack([pts, gk])
            cls = ["player"] * len(pts) + [("goalkeeper" if gk_class and i % 2 == 0 else "player")]
            if sgn < 0:
                allp = np.column_stack([105 - allp[:, 0], 68 - allp[:, 1]])
            if flipped:
                allp = np.column_stack([105 - allp[:, 0], 68 - allp[:, 1]])
            for (x, y), c in zip(allp, cls):
                rows.append({"frame_idx": fr, "timestamp_sec": t, "track_id": tid, "class_name": c, "team": team,
                             "pitch_x": float(x), "pitch_y": float(y), "on_pitch": True})
                tid += 1                                           # her karede yeni kimlik: kimlik kullanılmamalı
        rows.append({"frame_idx": fr, "timestamp_sec": t, "track_id": 0, "class_name": "referee", "team": "Referee",
                     "pitch_x": 50.0, "pitch_y": 30.0, "on_pitch": True})
    pd.DataFrame(rows).to_csv(tmp_path / "tracking_data.csv", index=False)
    pd.DataFrame(poss).to_csv(tmp_path / "possession_timeline.csv", index=False)
    last = int(round((sec_start + seconds) * FPS))
    halves = [{"period": 1, "start_frame": 0, "end_frame": last, "attack_directions": {"Team A": "+x", "Team B": "-x"}}]
    if flip_at is not None:
        cut = int(flip_at * FPS)
        halves = [dict(halves[0], end_frame=cut - 1),
                  {"period": 2, "start_frame": cut, "end_frame": last,
                   "attack_directions": {"Team A": "+x", "Team B": "-x"}}]
    (tmp_path / "match_analytics_summary.json").write_text(
        json.dumps({"team_shape": {"by_half": halves, "attack_directions": halves[0]["attack_directions"]}}),
        encoding="utf-8")
    return tmp_path


def _load(path):
    def _bad(c):
        raise AssertionError(f"NaN/inf yazılmış: {c}")
    return json.loads(open(path, encoding="utf-8").read(), parse_constant=_bad)


def test_known_formations_recovered_with_noise_gaps_and_new_ids(tmp_path):
    run = _make_run(tmp_path, {"Team A": "4-4-2", "Team B": "4-3-3"})
    out = _load(write_formation_phases(run, hz=HZ))
    assert out["status"] == "ok" and out["version"] == 1
    a, b = out["teams"]["Team A"]["overall"], out["teams"]["Team B"]["overall"]
    assert a["status"] == "ok" and a["formation"] == "4-4-2"
    assert b["formation"] == "4-3-3"
    assert a["confidence"] > 0.5 and len(a["slots"]) == 10
    # normalize konum: kendi kalesi x küçük; kaleci kalede
    assert a["goalkeeper"] is not None and a["goalkeeper"]["x"] < 15
    assert b["goalkeeper"] is not None and b["goalkeeper"]["x"] < 15
    assert min(s["x"] for s in b["slots"]) > 15


def test_side_change_keeps_formation(tmp_path):
    run = _make_run(tmp_path, {"Team A": "3-5-2", "Team B": "4-4-2"}, seconds=400, flip_at=200.0)
    out = _load(write_formation_phases(run, hz=HZ))
    assert out["teams"]["Team A"]["overall"]["formation"] == "3-5-2"
    assert out["teams"]["Team B"]["overall"]["formation"] == "4-4-2"


def test_halves_are_stable(tmp_path):
    forms = []
    for k, start in enumerate((0.0, 300.0)):
        d = tmp_path / f"h{k}"
        d.mkdir()
        run = _make_run(d, {"Team A": "4-3-3", "Team B": "4-4-2"}, seconds=300, seed=10 + k, sec_start=start)
        forms.append(_load(write_formation_phases(run, hz=HZ))["teams"]["Team A"]["overall"]["formation"])
    assert forms == ["4-3-3", "4-3-3"]


def test_phases_and_timeline(tmp_path):
    def owner(t):
        return "Team A" if int(t // 15) % 2 == 0 else "Team B"

    a_shape = lambda t, has_ball: "4-3-3" if has_ball else "4-4-2"          # noqa: E731
    b_shape = lambda t, has_ball: "3-5-2" if has_ball else "4-4-2"          # noqa: E731
    run = _make_run(tmp_path, {"Team A": a_shape, "Team B": b_shape}, seconds=600, phase_fn=owner)
    out = _load(write_formation_phases(run, hz=HZ))
    ta = out["teams"]["Team A"]
    assert ta["in_possession"]["formation"] == "4-3-3"
    assert ta["out_of_possession"]["formation"] == "4-4-2"
    assert out["teams"]["Team B"]["in_possession"]["formation"] == "3-5-2"
    assert out["timeline"], "zaman çizelgesi boş"
    for e in out["timeline"]:
        assert e["end_sec"] - e["start_sec"] >= 90 and e["team"] in ("Team A", "Team B")
        assert e["phase"] in ("in_possession", "out_of_possession") and 0 <= e["confidence"] <= 1
    ent = [e for e in out["timeline"] if e["team"] == "Team A" and e["phase"] == "in_possession"]
    assert ent and all(e["formation"] == "4-3-3" for e in ent)


def test_insufficient_when_too_little_data(tmp_path):
    run = _make_run(tmp_path, {"Team A": "4-4-2", "Team B": "4-4-2"}, seconds=15)
    out = _load(write_formation_phases(run, hz=HZ))
    f = out["teams"]["Team A"]["overall"]
    assert f["status"] == "insufficient" and f["formation"] is None and f["reason"]
    assert out["status"] == "insufficient"
    assert f["slots"] == [] and f["goalkeeper"] is None


def test_frames_with_too_few_players_are_ignored(tmp_path):
    run = _make_run(tmp_path, {"Team A": "4-4-2", "Team B": "4-4-2"}, seconds=200, drop=4)
    out = _load(write_formation_phases(run, hz=HZ))
    f = out["teams"]["Team A"]["overall"]
    # her karede 6-10 oyuncu: yalnız 9-10 olanlar sayılır, süre toplamdan küçük
    assert f["status"] == "insufficient" or f["seconds"] < 200 * 0.6


def test_no_goalkeeper_class_still_works(tmp_path):
    run = _make_run(tmp_path, {"Team A": "4-4-2", "Team B": "4-3-3"}, gk_class=False)
    out = _load(write_formation_phases(run, hz=HZ))
    assert out["teams"]["Team A"]["overall"]["formation"] == "4-4-2"
    assert out["teams"]["Team A"]["overall"]["goalkeeper"] is not None


def test_empty_and_missing_csv(tmp_path):
    assert write_formation_phases(tmp_path) is None            # dosya yok
    cols = "frame_idx,timestamp_sec,track_id,class_name,team,pitch_x,pitch_y,on_pitch\n"
    (tmp_path / "tracking_data.csv").write_text(cols, encoding="utf-8")
    out = _load(write_formation_phases(tmp_path))
    assert out["status"] == "insufficient" and out["reason"]
    assert out["teams"]["Team B"]["in_possession"]["status"] == "insufficient"


def test_no_possession_file_gives_overall_only(tmp_path):
    run = _make_run(tmp_path, {"Team A": "4-4-2", "Team B": "4-3-3"}, seconds=200)
    (run / "possession_timeline.csv").unlink()
    out = _load(write_formation_phases(run, hz=HZ))
    assert out["teams"]["Team A"]["overall"]["formation"] == "4-4-2"
    assert out["teams"]["Team A"]["in_possession"]["status"] == "insufficient"
    assert out["timeline"] == []
