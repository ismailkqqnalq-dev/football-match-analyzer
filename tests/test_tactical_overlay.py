"""Klip üstü taktik çizim (rings / line / ball): küçük sentetik maç, çıktı yalnız tmp_path'te."""

import os
import sys

import cv2
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.report import clip_exporter  # noqa: E402
from modules.report.tactical_overlay import TacticalOverlay, TrackingSource, parse_draw_items  # noqa: E402
from utils import export_clips  # noqa: E402

W, H = 640, 360
FPS = 30.0
N_FRAMES = 60
STEP = 2  # analiz her 2 karede bir: CSV 15 Hz, video 30 fps

# Team A sağ kaleyi savunur: a1-a4 savunma, a5-a6 orta saha
A_PLAYERS = {"a1": (78, 12), "a2": (80, 26), "a3": (79, 42), "a4": (78, 56), "a5": (62, 20), "a6": (60, 48)}
B_PLAYERS = {"b1": (70, 16), "b2": (72, 34), "b3": (65, 50), "b4": (60, 30), "b5": (55, 60)}
DEFENDERS = ["a1", "a2", "a3", "a4"]


def _pixel(x, y):
    return 40 + x * 5.5, 80 + y * 3.8


def _row(frame_idx, tid, cls, team, x, y, box_w=12, box_h=30):
    px, py = _pixel(x, y)
    return {
        "frame_idx": frame_idx, "timestamp_sec": round(frame_idx * STEP / FPS, 3), "track_id": tid,
        "class_name": cls, "team": team, "confidence": 0.9, "is_predicted": False,
        "bbox_x1": px - box_w / 2, "bbox_y1": py - box_h, "bbox_x2": px + box_w / 2, "bbox_y2": py,
        "pitch_x": x, "pitch_y": y, "on_pitch": True,
    }


def _match_rows(mirror=False, ball_on="b2", ball_until=None, a_players=None, b_players=None):
    """Kaleci `gk` renk yüzünden rakibe (Team B) yazılmış "player"; hakem `ref`."""
    people = [(t, "Team A", "player", xy) for t, xy in (a_players or A_PLAYERS).items()]
    people += [(t, "Team B", "player", xy) for t, xy in (b_players or B_PLAYERS).items()]
    people += [("gk", "Team B", "player", (102, 34)), ("ref", "Referee", "referee", (68, 40))]
    rows = []
    for f in range(N_FRAMES // STEP):
        for tid, team, cls, (x, y) in people:
            x = 105 - x if mirror else x
            rows.append(_row(f, tid, cls, team, x, y))
            if tid == ball_on and (ball_until is None or f < ball_until):
                rows.append(_row(f, "ball", "ball", None, x + 0.8, y, box_w=4, box_h=4))
    return rows


def _write_csv(tmp_path, rows, name="tracking_data.csv"):
    path = str(tmp_path / name)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _video(tmp_path):
    path = str(tmp_path / "match.mp4")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    assert writer.isOpened()
    for _ in range(N_FRAMES):
        writer.write(np.full((H, W, 3), (40, 110, 50), dtype=np.uint8))
    writer.release()
    return path


def _scene(csv, items="all", team=None):
    overlay = TacticalOverlay(csv, parse_draw_items(items), team)
    return overlay.prepare(0, N_FRAMES - 1, FPS, W, H)


def _grass():
    return np.full((H, W, 3), (40, 110, 50), dtype=np.uint8)


def _changed(scene, i=30):
    frame = _grass()
    scene.draw(frame, i)
    return np.abs(frame.astype(int) - _grass().astype(int)).max(axis=2) > 20


def _near(mask, tracks, tid, dx=0, dy=0, r=2):
    x, y = _pixel(*tracks[tid])
    return mask[int(y + dy) - r: int(y + dy) + r + 1, int(x + dx) - r: int(x + dx) + r + 1].any()


def _frames(path):
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out.append(frame)
    cap.release()
    return out


def _playlist(tmp_path):
    path = tmp_path / "pl.json"
    path.write_text('{"events": [{"start_time_sec": 0.5, "end_time_sec": 1.0, "label": "Olay"}]}', encoding="utf-8")
    return str(path)


def _cli(tmp_path, video, *extra, name="out.mp4"):
    out = str(tmp_path / name)
    result = export_clips.main([
        "--video", video, "--playlist", _playlist(tmp_path),
        "--pre-sec", "0.5", "--post-sec", "0.5", "--output", out, *extra,
    ])
    return out, result


def test_without_draw_output_is_frame_for_frame_the_plain_cut(tmp_path):
    video = _video(tmp_path)
    out, result = _cli(tmp_path, video)

    # Referans: kaynak kareler + yalnız olay bandı (çizimden önceki davranış)
    reference = str(tmp_path / "reference.mp4")
    writer = cv2.VideoWriter(reference, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    banner = result["playlist"]["clips"][0]["banner"]
    for frame in _frames(video)[0:46]:
        clip_exporter._draw_banner(frame, banner)
        writer.write(frame)
    writer.release()

    got, expected = _frames(out), _frames(reference)
    assert len(got) == len(expected) == 46
    assert all(np.array_equal(a, b) for a, b in zip(got, expected))
    assert result["playlist"]["warnings"] == []


def test_rings_only_skips_goalkeeper_and_referee(tmp_path):
    scene = _scene(_write_csv(tmp_path, _match_rows()), "rings")
    state = scene.state(30)
    assert sorted(state["rings"]) == sorted(list(A_PLAYERS) + list(B_PLAYERS))
    assert state["line"] == [] and state["holder"] is None
    mask = _changed(scene)
    people = {**A_PLAYERS, **B_PLAYERS, "gk": (102, 34), "ref": (68, 40)}
    assert _near(mask, people, "a1", dx=12, r=2)
    assert not _near(mask, people, "gk", dx=12)
    assert not _near(mask, people, "ref", dx=12)


@pytest.mark.parametrize("mirror", [False, True])
def test_line_follows_the_back_four_in_both_directions(tmp_path, mirror):
    scene = _scene(_write_csv(tmp_path, _match_rows(mirror=mirror)), "line")
    assert scene.warnings == []
    assert scene.defending_team == "Team A"
    assert scene.keepers == {"gk"}
    for i in (0, 30, N_FRAMES - 1):
        assert scene.state(i)["line"] == DEFENDERS
    assert scene.state(30)["rings"] == [] and scene.state(30)["holder"] is None
    assert _changed(scene).sum() > 100


def test_ball_light_only_on_holder(tmp_path):
    scene = _scene(_write_csv(tmp_path, _match_rows()), "ball")
    state = scene.state(30)
    assert state["holder"] == "b2" and state["rings"] == [] and state["line"] == []
    mask = _changed(scene)
    x, _ = _pixel(*B_PLAYERS["b2"])
    assert mask[5, int(x)]                      # ışık karenin tepesinden iner
    assert not mask[:, : int(x) - 60].any()


def test_all_items_together_and_cli_draws(tmp_path):
    csv = _write_csv(tmp_path, _match_rows())
    state = _scene(csv, "rings,line,ball").state(30)
    assert len(state["rings"]) == 11 and state["line"] == DEFENDERS and state["holder"] == "b2"

    video = _video(tmp_path)
    plain, _ = _cli(tmp_path, video, "--no-banner", name="plain.mp4")
    drawn, _ = _cli(tmp_path, video, "--no-banner", "--draw", "all", "--tracking", csv, name="drawn.mp4")
    diff = np.abs(_frames(drawn)[20].astype(int) - _frames(plain)[20].astype(int)).max(axis=2)
    assert (diff > 40).sum() > 500


def test_no_ball_means_no_light(tmp_path):
    scene = _scene(_write_csv(tmp_path, _match_rows(ball_on=None)), "ball")
    assert all(scene.state(i)["holder"] is None for i in range(N_FRAMES))
    assert not _changed(scene).any()


def test_light_goes_out_when_ball_is_lost(tmp_path):
    scene = _scene(_write_csv(tmp_path, _match_rows(ball_until=10)), "ball")
    assert scene.state(10)["holder"] == "b2"
    assert all(scene.state(i)["holder"] is None for i in range(25, N_FRAMES))


def test_frame_step_samples_map_to_video_frames_by_time(tmp_path):
    rows = _match_rows()
    for row in rows:
        if row["track_id"] == "b5":            # sabit hızla sağa: saniyede 60 px
            row["bbox_x1"] = 100 + 60 * row["timestamp_sec"]
            row["bbox_x2"] = row["bbox_x1"] + 12
    scene = _scene(_write_csv(tmp_path, rows), "rings")
    for frame in (20, 21, 40):                  # 21: iki analiz örneğinin arası
        x1 = scene.tracks["b5"][frame - scene.first_frame, 0]
        assert x1 == pytest.approx(100 + 60 * frame / FPS, abs=0.6)


def test_undetermined_team_draws_no_line_and_warns(tmp_path, capsys):
    level = {t: (x - 20, y) for t, (x, y) in A_PLAYERS.items()}
    csv = _write_csv(tmp_path, _match_rows(a_players=level, b_players={f"b{t[1]}": p for t, p in level.items()}))
    scene = _scene(csv, "line")
    assert all(scene.state(i)["line"] == [] for i in range(N_FRAMES))
    assert any("Savunma çizgisi çizilmedi" in w for w in scene.warnings)

    _cli(tmp_path, _video(tmp_path), "--draw", "line", "--tracking", csv)
    assert "Savunma çizgisi çizilmedi" in capsys.readouterr().out


def test_ball_against_position_draws_no_line_unless_team_is_given(tmp_path):
    csv = _write_csv(tmp_path, _match_rows(ball_on="a2"))   # oyun A yarısında ama top A'da
    scene = _scene(csv, "line")
    assert scene.state(30)["line"] == [] and "çelişiyor" in scene.warnings[0]

    given = _scene(csv, "line", team="Team A")
    assert given.state(30)["line"] == DEFENDERS and given.warnings == []


def test_too_few_defenders_draws_no_line_and_says_why(tmp_path):
    two = {t: A_PLAYERS[t] for t in ("a1", "a2")}
    scene = _scene(_write_csv(tmp_path, _match_rows(a_players=two)), "line", team="Team A")
    assert all(scene.state(i)["line"] == [] for i in range(N_FRAMES))
    assert "en az 3 oyuncu" in scene.warnings[0]


def test_clip_without_tracking_rows_warns(tmp_path):
    rows = _match_rows()
    for row in rows:
        row["timestamp_sec"] += 500
    scene = _scene(_write_csv(tmp_path, rows))
    assert scene.state(30)["rings"] == [] and "takip verisi yok" in scene.warnings[0]


def test_source_reads_only_the_window_even_if_rows_are_unsorted(tmp_path):
    rows = _match_rows()
    csv = _write_csv(tmp_path, rows[::-1])
    got = TrackingSource(csv).read(0.5, 1.0)
    expected = [r for r in rows if 0.5 <= r["timestamp_sec"] <= 1.0]
    assert len(got) == len(expected)


@pytest.mark.parametrize("extra, message", [
    (["--draw", "rings"], "--tracking"),
    (["--draw", "rings,oklar", "--tracking", "TRACKING"], "Bilinmeyen çizim öğesi: oklar"),
    (["--draw", "rings", "--tracking", "yok.csv"], "bulunamadı"),
])
def test_cli_rejects_bad_draw_arguments_before_writing(tmp_path, extra, message):
    csv = _write_csv(tmp_path, _match_rows())
    extra = [csv if a == "TRACKING" else a for a in extra]
    with pytest.raises(SystemExit) as exc:
        _cli(tmp_path, _video(tmp_path), *extra)
    assert message in str(exc.value)
    assert not (tmp_path / "out.mp4").exists()


def test_spectators_and_seated_substitutes_get_no_ring():
    """Kenardaki seyirciler sahanın birkaç metre içinde hesaplanabilir; takım 11 kişiyi aşamaz."""
    from modules.report.tactical_overlay import _split_humans

    rows = []
    for frame in range(10):
        def add(track, x, y):
            rows.append({"frame_idx": frame, "track_id": track, "class_name": "player", "team": "Team A",
                         "pitch_x": x, "pitch_y": y})
        for k in range(10):
            add(f"oyuncu{k}", 40.0 + 3 * k, 15.0 + 4 * k)
        for k in range(8):
            add(f"seyirci{k}", 45.0 + 4 * k, 1.0 + 0.4 * k)
        add("yedek", 60.0, 69.0)
    kept = set(_split_humans(pd.DataFrame(rows))["track_id"])
    assert {f"oyuncu{k}" for k in range(10)} <= kept
    assert "yedek" not in kept
    assert len(kept) <= 11


def test_player_without_pitch_position_is_kept():
    from modules.report.tactical_overlay import _split_humans

    rows = [{"frame_idx": f, "track_id": "7", "class_name": "player", "team": "Team A",
             "pitch_x": float("nan"), "pitch_y": float("nan")} for f in range(5)]
    assert set(_split_humans(pd.DataFrame(rows))["track_id"]) == {"7"}
