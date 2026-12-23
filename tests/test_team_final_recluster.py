"""Video sonu takım kümelemesi (TEAM_CLASSIFIER_FINAL_RECLUSTER): farklı renkli tek kişi takım sanılmamalı."""
import json
import sqlite3

import cv2
import numpy as np
import pandas as pd
import pytest

import main as main_module
from config import config
from modules.data_exporter import DataExporter
from modules.team_classifier import TeamClassifier
from modules.video_processor import VideoProcessor

BLACK, WHITE, ORANGE = (30, 30, 30), (235, 235, 235), (0, 110, 250)
# İz 5: YOLO'nun "oyuncu" sandığı turuncu formalı hakem
KITS = {1: BLACK, 2: BLACK, 3: BLACK, 4: BLACK, 5: ORANGE, 6: WHITE, 7: WHITE, 8: WHITE, 9: WHITE, 10: WHITE}
N_FRAMES = 30


def _scene(kits=KITS, cls="player"):
    frame = np.full((360, 640, 3), (60, 130, 70), np.uint8)
    dets = []
    for i, (tid, bgr) in enumerate(kits.items()):
        x, y = 20 + 60 * i, 120
        cv2.rectangle(frame, (x + 13, y + 25), (x + 27, y + 70), bgr, -1)
        dets.append({"bbox": [x, y, x + 40, y + 100], "track_id": tid, "class_name": cls, "confidence": 0.9})
    return frame, dets


def _run(kits=KITS, frames=N_FRAMES):
    clf = TeamClassifier(n_clusters=2)
    frame, dets = _scene(kits)
    for _ in range(frames):
        clf.assign_teams([dict(d) for d in dets], frame)
    return clf


@pytest.fixture
def recluster_on(monkeypatch):
    monkeypatch.setattr(config, "TEAM_CLASSIFIER_FINAL_RECLUSTER", True)


def test_live_model_merges_teams_but_final_recluster_separates_them(recluster_on):
    clf = _run()
    live = clf.get_team_map()
    assert len({live[t] for t in KITS if t != 5}) == 1, "hata yeniden üretilmeli: iki takım tek kümede"

    final = clf.recluster_teams()
    assert _split(final) == ({"1", "2", "3", "4"}, {"6", "7", "8", "9", "10"})
    assert clf.team_separation["status"] == "ok"
    assert clf.get_team_map() == live  # canlı durum değişmez


def _split(final):
    """Turuncu iz hariç iki takım kümesi; adlardan bağımsız, siyah izi içeren önce."""
    black = final["1"]
    rest = {t: team for t, team in final.items() if t != "5"}
    return {t for t, x in rest.items() if x == black}, {t for t, x in rest.items() if x != black}


def _clf_with_tones(tones, frames, ghosts=()):
    """`tones`: iz -> ton özelliği; `ghosts`: her karede takibin yalnız tahmin ettiği izler."""
    clf = TeamClassifier(n_clusters=2, min_unique_tracks=999)
    clf.extract_jersey_color = lambda _frame, bbox, tone=None: np.array(tones[bbox[0]], np.float32)
    for f in range(frames):
        clf.assign_teams([{"track_id": t, "class_name": "player", "bbox": [t], "is_predicted": t in ghosts}
                          for t in tones], None)
    return clf


def test_ghost_boxes_do_not_outweigh_a_team_split_into_two_tones(recluster_on):
    # Kırmızı takım tek küme; siyah takım güneş/gölge diye ikiye bölünüyor (ölçülen merkezler).
    rng = np.random.default_rng(0)
    centers = {"red": (32.4, 22.2, 15.6), "sun": (28.1, -11.6, 14.2), "shade": (30.6, -3.0, 6.2)}
    kit = {t: "red" if t < 5 else "sun" if t < 8 else "shade" for t in range(10)}
    kit |= {t: "sun" if t % 2 else "shade" for t in range(100, 108)}  # tahmin kutuları: arka plan rengi
    tones = {t: np.add(centers[k], rng.normal(0, 0.5, 3)) for t, k in kit.items()}
    clf = _clf_with_tones(tones, 40, ghosts=range(100, 108))
    final = clf.recluster_teams()
    red = {final[str(t)] for t in range(5)}
    assert len(red) == 1 and red.isdisjoint(final[str(t)] for t in range(5, 10))
    assert not {str(t) for t in range(100, 108)} & set(final)


def test_final_names_follow_live_names_when_order_is_reversed(recluster_on):
    tones = {t: (10.0 + 0.1 * t, 0.0, 0.0) if t < 5 else (40.0 + 0.1 * t, 0.0, 0.0) for t in range(10)}
    clf = _clf_with_tones(tones, 5)
    assert {t for t, x in clf.recluster_teams().items() if x == "Team A"} == set("01234")  # canlı ad yok: koyu = A
    clf.team_assignment = {t: "Team B" if t < 5 else "Team A" for t in range(9)} | {9: "Team B"}
    clf._locked_gk_tracks.add(77)
    clf.team_assignment[77] = "Team B"
    assert {t for t, x in clf.recluster_teams().items() if x == "Team B"} == set("01234")
    assert clf.team_assignment[77] == "Team B"


def test_two_clean_teams_without_outlier_stay_separated(recluster_on):
    final = _run({t: c for t, c in KITS.items() if t != 5} | {11: BLACK}).recluster_teams()
    assert {t for t, team in final.items() if team == "Team A"} == {"1", "2", "3", "4", "11"}


def test_warning_when_only_one_team_is_found(recluster_on, capsys):
    clf = _run({t: ORANGE if t == 1 else WHITE for t in range(1, 11)})
    clf.recluster_teams()
    assert clf.team_separation["status"] == "failed"
    assert clf.team_separation["smaller_team_share"] == pytest.approx(0.1)
    assert "Takımlar ayrılamadı" in capsys.readouterr().out


def test_no_samples_keeps_live_labels_and_warns(recluster_on):
    clf = TeamClassifier(n_clusters=2)
    assert clf.recluster_teams() == {}
    assert clf.team_separation["status"] == "failed"


def test_goalkeeper_and_referee_locks_are_left_out(recluster_on):
    clf = _run()
    clf._locked_gk_tracks.add(1)
    clf.team_assignment[2] = "Referee"
    assert not {"1", "2"} & set(clf.recluster_teams())


def test_samples_per_track_are_bounded_and_span_the_match(recluster_on, monkeypatch):
    monkeypatch.setattr(config, "TEAM_CLASSIFIER_FINAL_SAMPLE_STRIDE", 1)
    clf = TeamClassifier(n_clusters=2)
    seen = iter(range(10_000))
    monkeypatch.setattr(clf, "extract_jersey_color", lambda *a, **k: np.full(3, next(seen), np.float32))
    for _ in range(5000):
        clf._collect_final_sample(1, None, None)
    n_seen, _, samples = clf._final_samples[1]
    assert n_seen == 5000 and len(samples) <= config.TEAM_CLASSIFIER_FINAL_MAX_SAMPLES
    assert len(samples) >= config.TEAM_CLASSIFIER_FINAL_MAX_SAMPLES // 2 and samples[0][0] == 0


@pytest.mark.parametrize("flush_interval", [0, 2])
def test_exporter_relabels_only_player_rows(tmp_path, flush_interval):
    ex = DataExporter(fps=25.0, output_dir=str(tmp_path), flush_interval=flush_interval,
                      enable_csv=True, enable_sql=True)
    rows = [(1, "player", "Team B"), (2, "player", None), (3, "goalkeeper", "Team B"),
            (4, "referee", "Referee"), (5, "player", "Referee"), ("ball", "ball", None)]
    for f in range(8):
        ex.append_frame_data(f, [{"track_id": t, "class_name": c, "team": team, "bbox": [0, 0, 9, 9],
                                  "confidence": 0.9} for t, c, team in rows])
    ex.postprocess(team_map={})
    ex.relabel_teams({t: "Team A" for t in "12345"})
    csv_df = pd.read_csv(ex.export_to_csv())
    with sqlite3.connect(ex.export_to_sql()) as conn:
        sql_df = pd.read_sql_query(f'SELECT * FROM "{config.EXPORT_SQL_TABLE_NAME}"', conn)
    expected = {"1": "Team A", "2": "Team A", "3": "Team B", "4": "Referee", "5": "Referee"}
    for df in (csv_df, sql_df):
        assert len(df) == 8 * len(rows)
        people = df[df.class_name != "ball"]
        assert people.groupby(people.track_id.astype(str)).team.agg(lambda s: "/".join(sorted(set(s)))).to_dict() == expected
        assert df[df.class_name == "ball"].team.isna().all()


# ---------------------------------------------------------------- main.py uçtan uca
def _run_main(tmp_path, monkeypatch, flush_interval, extra=()):
    frame, dets = _scene()
    video = tmp_path / "in.mp4"
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (640, 360))
    for _ in range(N_FRAMES):
        vw.write(frame)
    vw.release()

    class Detector:
        device, model_path = "cpu", "yok.pt"

        def detect_frame(self, _frame):
            return [dict(d) for d in dets]

    class Tracker:
        def __init__(self, *a, **k):
            pass

        def update(self, raw, _frame):
            return [dict(d) for d in raw]

    class Ball:
        def update(self, raw, frame_shape=None):
            return None

    drawn = []
    real_draw = VideoProcessor.draw_detections

    def draw(self, img, detections, inplace=False):
        drawn.append({d["track_id"]: d["team"] for d in detections})
        return real_draw(self, img, detections, inplace=inplace)

    monkeypatch.setattr(main_module, "ObjectDetector", Detector)
    monkeypatch.setattr(main_module, "PlayerTracker", Tracker)
    monkeypatch.setattr(main_module, "BallTracker", Ball)
    monkeypatch.setattr(VideoProcessor, "draw_detections", draw)
    out = tmp_path / "out"
    monkeypatch.setattr("sys.argv", [
        "main.py", "--input", str(video), "--output", str(tmp_path / "out.mp4"), "--export-dir", str(out),
        "--flush-interval", str(flush_interval), "--no-auto-calibrate", "--no-ml", *extra])
    main_module.main()
    summary = json.loads((out / config.EXPORT_ANALYTICS_SUMMARY_FILENAME).read_text(encoding="utf-8"))
    return pd.read_csv(out / config.EXPORT_CSV_FILENAME), summary, drawn


@pytest.mark.parametrize("flush_interval", [0, 5])
def test_main_final_teams_reach_csv_summary_and_video(tmp_path, monkeypatch, recluster_on, flush_interval):
    df, summary, drawn = _run_main(tmp_path, monkeypatch, flush_interval)
    teams = df.groupby("track_id").team.agg(lambda s: "/".join(sorted(set(s))))
    assert _split({str(t): x for t, x in teams.items()}) == ({"1", "2", "3", "4"}, {"6", "7", "8", "9", "10"})
    assert summary["team_separation"]["status"] == "ok"
    assert len(drawn) == N_FRAMES
    assert all(d[1] == teams[1] and d[10] == teams[10] for d in drawn)


def test_setting_is_off_by_default_and_off_path_is_untouched(tmp_path, monkeypatch):
    assert config.TEAM_CLASSIFIER_FINAL_RECLUSTER is False

    def boom(*a, **k):
        raise AssertionError("ayar kapalıyken yeni kod çalışmamalı")

    for cls, name in ((TeamClassifier, "_collect_final_sample"), (TeamClassifier, "recluster_teams"),
                      (DataExporter, "relabel_teams")):
        monkeypatch.setattr(cls, name, boom)
    df, summary, _ = _run_main(tmp_path, monkeypatch, 5)
    assert "team_separation" not in summary
    assert df[df.track_id != 5].team.nunique() == 1  # eski davranış (hatasıyla birlikte) aynen durur
