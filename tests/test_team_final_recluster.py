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
    """Yalnız video sonu kümelemesi; iz bölme ayrıca `split_on` ile açılır."""
    monkeypatch.setattr(config, "TEAM_CLASSIFIER_FINAL_RECLUSTER", True)
    monkeypatch.setattr(config, "TEAM_CLASSIFIER_SPLIT_TRACKS", False)


def test_recluster_and_split_are_on_by_default():
    assert config.TEAM_CLASSIFIER_FINAL_RECLUSTER is True
    assert config.TEAM_CLASSIFIER_SPLIT_TRACKS is True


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


def _fixed_light(clf, tones=((30.0, 0.0, 0.0),)):
    """Kare görüntüsü olmayan denemeler: `tones` kare başına ışık tonu (son değer sürer)."""
    log = iter(tones)

    def note(_dets, _frame):
        clf._light_log.extend(np.array(t, np.float32) for t in [next(log, None)] if t is not None)
    return note


def _clf_with_tones(tones, frames, ghosts=()):
    """`tones`: iz -> ton özelliği; `ghosts`: her karede takibin yalnız tahmin ettiği izler."""
    clf = TeamClassifier(n_clusters=2, min_unique_tracks=999)
    clf.extract_jersey_color = lambda _frame, bbox, tone=None: np.array(tones[bbox[0]], np.float32)
    clf._note_light_and_classes = _fixed_light(clf)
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


def test_one_wrong_referee_detection_does_not_remove_the_player(recluster_on):
    """Tespit bir karede hakem derse canlı etiket kalıcı "Referee" olabiliyor; çoğunlukla hakem denen iz ise hakemdir."""
    clf = TeamClassifier(n_clusters=2)
    frame, dets = _scene()
    for f in range(N_FRAMES):
        clf.assign_teams([d | {"class_name": "referee"} if (d["track_id"] == 6 and f == N_FRAMES - 1)
                          or (d["track_id"] == 5 and f % 3) else dict(d) for d in dets], frame)
    assert clf.team_assignment[6] == "Referee"
    final = clf.recluster_teams()
    assert final["6"] == final["7"] != final["1"]
    assert "5" not in final


DAY_RED, DAY_BLACK, NIGHT_RED, NIGHT_BLACK = (29.0, 47.0, 37.0), (25.0, -6.0, 29.0), (25.0, 14.0, 4.0), (25.0, -19.0, 24.0)


@pytest.mark.parametrize("n_day", [100, 60])
def test_teams_survive_a_light_change(recluster_on, n_day):
    """Ölçülen maç (p4PBghOqYi0): karanlıktaki kırmızı, aydınlıktaki kırmızıdan çok siyaha yakın."""
    rng = np.random.default_rng(1)
    tones = {t: np.add([DAY_RED, DAY_BLACK, NIGHT_RED, NIGHT_BLACK][t // 10], rng.normal(0, 1, 3)) for t in range(40)}
    clf = TeamClassifier(n_clusters=2, min_unique_tracks=999)
    clf.extract_jersey_color = lambda _frame, bbox, tone=None: np.array(tones[bbox[0]], np.float32)
    clf._note_light_and_classes = _fixed_light(clf, [(28.0, -6.0, 18.0)] * n_day + [(15.0, -14.0, 2.0)] * (200 - n_day))
    for f in range(200):
        ids = range(20) if f < n_day else range(20, 40)
        clf.assign_teams([{"track_id": t, "class_name": "player", "bbox": [t]} for t in ids], None)
    final = clf.recluster_teams()
    red = {final[str(t)] for t in (*range(10), *range(20, 30))}
    assert len(red) == 1 and red.isdisjoint(final[str(t)] for t in (*range(10, 20), *range(30, 40)))


def test_short_light_change_is_not_clustered_alone(recluster_on):
    clf = _clf_with_tones({t: (33.0 + 0.1 * t, 18.0, 11.0) if t < 5 else (29.0 + 0.1 * t, -8.0, 9.0) for t in range(10)}, 10)
    clf._light_log += [np.array((5.0, 0.0, 0.0), np.float32)]
    clf._final_samples[0][2].append((len(clf._light_log) - 1, np.array(BLACK_TONE, np.float32)))  # tek kare, tek iz
    final = clf.recluster_teams()
    assert {t for t, x in final.items() if x == final["0"]} == set("01234")


def test_two_shades_of_one_kit_are_one_team(recluster_on):
    """Ölçülen maç (RHz5BwVCTyU): az görünen mavi takım, beyazın iki tonundan sonra üçüncü küme kalıyordu."""
    centers = [(35.8, 0.1, -4.8)] * 8 + [(32.6, 1.5, -2.2)] * 3 + [(30.1, 2.5, -9.7)] * 2
    tones = {t: np.add(c, 0.05 * (t % 3)) for t, c in enumerate(centers)}
    final = _clf_with_tones(tones, 10).recluster_teams()
    assert {t for t, x in final.items() if x == final["12"]} == {"11", "12"}


def test_light_is_measured_on_real_frames(recluster_on, monkeypatch):
    monkeypatch.setattr(config, "TEAM_CLASSIFIER_LIGHT_STRIDE", 1)
    clf = TeamClassifier(n_clusters=2)
    for level in (200, 200, 30, 30):
        clf.assign_teams([], np.full((108, 192, 3), level, np.uint8))
    groups = clf._light_groups()
    assert groups[0] == groups[1] != groups[2] == groups[3]


def test_samples_per_track_are_bounded_and_span_the_match(recluster_on, monkeypatch):
    monkeypatch.setattr(config, "TEAM_CLASSIFIER_FINAL_SAMPLE_STRIDE", 1)
    clf = TeamClassifier(n_clusters=2)
    seen = iter(range(10_000))
    monkeypatch.setattr(clf, "extract_jersey_color", lambda *a, **k: np.full(3, next(seen), np.float32))
    for _ in range(5000):
        clf._collect_final_sample(1, None, None)
    n_seen, _, samples = clf._final_samples[1]
    assert n_seen == 5000 and len(samples) <= config.TEAM_CLASSIFIER_FINAL_MAX_SAMPLES
    assert len(samples) >= config.TEAM_CLASSIFIER_FINAL_MAX_SAMPLES // 2 and samples[0][1][0] == 0


@pytest.mark.parametrize("flush_interval", [0, 2])
def test_exporter_relabels_only_player_rows(tmp_path, flush_interval):
    ex = DataExporter(fps=25.0, output_dir=str(tmp_path), flush_interval=flush_interval,
                      enable_csv=True, enable_sql=True)
    rows = [(1, "player", "Team B"), (2, "player", None), (3, "goalkeeper", "Team B"),
            (4, "referee", "Referee"), (5, "player", "Referee"), (6, "player", "Referee"), ("ball", "ball", None)]
    for f in range(8):
        ex.append_frame_data(f, [{"track_id": t, "class_name": c, "team": team, "bbox": [0, 0, 9, 9],
                                  "confidence": 0.9} for t, c, team in rows])
    ex.postprocess(team_map={})
    ex.relabel_teams({t: "Team A" for t in "12345"})
    csv_df = pd.read_csv(ex.export_to_csv())
    with sqlite3.connect(ex.export_to_sql()) as conn:
        sql_df = pd.read_sql_query(f'SELECT * FROM "{config.EXPORT_SQL_TABLE_NAME}"', conn)
    expected = {"1": "Team A", "2": "Team A", "3": "Team B", "4": "Referee", "5": "Team A", "6": "Referee"}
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
    monkeypatch.setattr(config, "TRACKER_CAMERA_COMPENSATION", False)  # taklit takipçide apply_camera_motion yok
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


def test_off_path_is_untouched(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TEAM_CLASSIFIER_FINAL_RECLUSTER", False)

    def boom(*a, **k):
        raise AssertionError("ayar kapalıyken yeni kod çalışmamalı")

    for cls, name in ((TeamClassifier, "_note_light_and_classes"), (TeamClassifier, "_collect_final_sample"), (TeamClassifier, "recluster_teams"),
                      (DataExporter, "relabel_teams")):
        monkeypatch.setattr(cls, name, boom)
    df, summary, _ = _run_main(tmp_path, monkeypatch, 5)
    assert "team_separation" not in summary
    assert df[df.track_id != 5].team.nunique() == 1  # eski davranış (hatasıyla birlikte) aynen durur


# ---------------------------------------------------------------- iz bölme (TEAM_CLASSIFIER_SPLIT_TRACKS)
RED_TONE, BLACK_TONE = (33.0, 18.0, 11.0), (29.0, -8.0, 9.0)


@pytest.fixture
def split_on(monkeypatch, recluster_on):
    monkeypatch.setattr(config, "TEAM_CLASSIFIER_SPLIT_TRACKS", True)
    monkeypatch.setattr(config, "TEAM_CLASSIFIER_SPLIT_SAMPLE_STRIDE", 5)
    monkeypatch.setattr(config, "TEAM_CLASSIFIER_SPLIT_PENALTY", 3.0)


def _swap_clf(tone_1, tone_6, touch=(), lost=(), frames=200, light=((30.0, 0.0, 0.0),), kit=None):
    """
    1-5 kırmızı, 6-10 siyah; `tone_1`/`tone_6`: kare -> 1 ve 6 numaralı izin rengi; `touch` karelerinde kutuları
    örtüşür. `kit(f)`: (varsa) o karede iki takımın rengi.
    """
    clf = TeamClassifier(n_clusters=2, min_unique_tracks=999)
    clf.extract_jersey_color = lambda tones, bbox, tone=None: np.array(tones[int(bbox[1])], np.float32)
    clf._note_light_and_classes = _fixed_light(clf, light)
    for f in range(frames):
        red, black = kit(f) if kit else (RED_TONE, BLACK_TONE)
        tones = {t: red if t <= 5 else black for t in range(1, 11)} | {1: tone_1(f), 6: tone_6(f)}
        clf.frame_idx = f
        clf.assign_teams([{"track_id": t, "class_name": "player",
                           "bbox": [0 if t == 6 and f in touch else 100 * t if t != 1 else 0, t, 40, 90 + t]
                           if t in (1, 6) and f in touch else [100 * t, t, 100 * t + 40, 90 + t]}
                          for t in tones if not (t == 1 and f in lost)], tones)
    return clf


def test_swapped_tracks_are_split_at_the_contact(split_on):
    clf = _swap_clf(lambda f: RED_TONE if f < 100 else BLACK_TONE, lambda f: BLACK_TONE if f < 100 else RED_TONE,
                    touch=range(95, 103))
    final = clf.recluster_teams()
    assert set(clf.track_splits) == {"1", "6"}
    (start_1, new_1), (start_6, new_6) = clf.track_splits["1"][0], clf.track_splits["6"][0]
    assert abs(start_1 - 100) <= 5 and abs(start_6 - 100) <= 5
    assert len({new_1, new_6} | set(range(1, 11))) == 12, "yeni kimlikler çakışmamalı"
    assert final["1"] == final["2"] == final[str(new_6)]
    assert final["6"] == final["7"] == final[str(new_1)] != final["1"]


def test_split_uses_the_colours_of_the_current_light(split_on):
    """Işık değişince herkesin rengi kayar: temas olsa da bölünmemeli; karanlıktaki gerçek el değiştirme bölünmeli."""
    day, night = (DAY_RED, DAY_BLACK), (NIGHT_RED, NIGHT_BLACK)
    clf = _swap_clf(lambda f: day[0] if f < 100 else night[0], lambda f: day[1] if f < 100 else night[1 if f < 150 else 0],
                    touch=(*range(95, 105), *range(145, 153)), kit=lambda f: day if f < 100 else night,
                    light=[(28.0, -6.0, 18.0)] * 100 + [(15.0, -14.0, 2.0)] * 100)
    final = clf.recluster_teams()
    assert set(clf.track_splits) == {"6"}
    (start, new_id), = clf.track_splits["6"]
    assert abs(start - 150) <= 5 and final[str(new_id)] == final["1"] == final["2"] != final["6"]


def test_colour_change_without_contact_is_not_split(split_on):
    clf = _swap_clf(lambda f: RED_TONE if f < 100 else BLACK_TONE, lambda f: BLACK_TONE)  # güneşten gölgeye geçiş
    clf.recluster_teams()
    assert clf.track_splits == {}


def test_colour_change_after_the_track_was_lost_is_split(split_on):
    clf = _swap_clf(lambda f: RED_TONE if f < 100 else BLACK_TONE, lambda f: BLACK_TONE, lost=range(85, 100))
    clf.recluster_teams()
    assert [s for s, _ in clf.track_splits["1"]] == [100]


@pytest.mark.parametrize("tone", [
    lambda f: BLACK_TONE if 100 <= f < 120 else RED_TONE,   # önünden rakip geçti, renk geri döndü
    lambda f: BLACK_TONE if f // 5 % 2 else RED_TONE,       # örnekten örneğe titreşim
])
def test_brief_or_flickering_colour_does_not_split(split_on, tone):
    clf = _swap_clf(tone, lambda f: BLACK_TONE, touch=range(200))
    clf.recluster_teams()
    assert "1" not in clf.track_splits


def test_split_off_leaves_recluster_untouched(recluster_on, monkeypatch):
    for name in ("_note_unsure_tracks", "_collect_split_sample", "_split_tracks"):
        monkeypatch.setattr(TeamClassifier, name, lambda *a, **k: pytest.fail("ayar kapalıyken yeni kod çalışmamalı"))
    clf = _swap_clf(lambda f: RED_TONE if f < 100 else BLACK_TONE, lambda f: BLACK_TONE, touch=range(95, 103))
    assert set(clf.recluster_teams()) == {str(t) for t in range(1, 11)}
    assert clf.track_splits == {}


@pytest.mark.parametrize("flush_interval", [0, 2])
def test_exporter_writes_new_ids_for_split_parts(tmp_path, flush_interval):
    ex = DataExporter(fps=25.0, output_dir=str(tmp_path), flush_interval=flush_interval,
                      enable_csv=True, enable_sql=True)
    for f in range(9):
        ex.append_frame_data(f, [{"track_id": t, "class_name": "player", "team": "Team A", "bbox": [0, 0, 9, 9],
                                  "confidence": 0.9} for t in (1, 2)])
    ex.postprocess(team_map={})
    ex.relabel_teams({"1": "Team A", "11": "Team B", "12": "Team A"}, {"1": [(3, 11), (6, 12)]})
    csv_df = pd.read_csv(ex.export_to_csv())
    with sqlite3.connect(ex.export_to_sql()) as conn:
        sql_df = pd.read_sql_query(f'SELECT * FROM "{config.EXPORT_SQL_TABLE_NAME}"', conn)
    for df in (csv_df, sql_df):
        got = df.assign(track_id=df.track_id.astype(int)).sort_values(["frame_idx", "track_id"])
        got = got[got.track_id != 2]
        assert got.track_id.tolist() == [1] * 3 + [11] * 3 + [12] * 3
        assert got.team.tolist() == ["Team A"] * 3 + ["Team B"] * 3 + ["Team A"] * 3
        assert (df.track_id.astype(int) == 2).sum() == 9


def test_split_ids_reach_csv_and_video(tmp_path, monkeypatch, split_on):
    monkeypatch.setattr(TeamClassifier, "_split_tracks", lambda self, tids, centers, names: (
        self.track_splits.update({"1": [(N_FRAMES // 2, 77)]}) or {"77": "Team B", "1": "Team A"}))
    df, _, drawn = _run_main(tmp_path, monkeypatch, 5, extra=("--no-track-stitch",))
    assert df[df.track_id == 77].frame_idx.min() == N_FRAMES // 2
    assert df[df.track_id == 1].frame_idx.max() == N_FRAMES // 2 - 1
    assert 1 in drawn[0] and 77 not in drawn[0] and drawn[-1][77] == "Team B" and 1 not in drawn[-1]


# ---------------------------------------------------------------- TEAM_CLASSIFIER_FINAL_LUMA_GAIN / REFEREE_BY_KIT
def test_new_kit_settings_are_off_by_default():
    assert config.TEAM_CLASSIFIER_FINAL_LUMA_GAIN == 1.0
    assert config.TEAM_CLASSIFIER_REFEREE_BY_KIT is False


@pytest.mark.parametrize("gain", [1.0, 2.0])
def test_luma_gain_scales_only_brightness_of_final_samples(recluster_on, monkeypatch, gain):
    monkeypatch.setattr(config, "TEAM_CLASSIFIER_SPLIT_TRACKS", True)
    monkeypatch.setattr(config, "TEAM_CLASSIFIER_FINAL_LUMA_GAIN", gain)
    clf = _run(frames=1)
    frame, dets = _scene()
    tone = clf.extract_jersey_color(frame, dets[0]["bbox"], tone=True)
    for sample in (clf._final_samples[1][2][0][1], clf._split_samples[1][1][0][3]):
        assert sample == pytest.approx(tone * [gain, 1.0, 1.0])


def test_luma_gain_keeps_grass_tinted_dark_kit_in_its_team(recluster_on, monkeypatch):
    """Ölçülen maç (mac6): uzaktaki lacivertin rengi çimden sarıya kayıyor, parlaklığı koyu kalıyor."""
    monkeypatch.setattr(config, "TEAM_CLASSIFIER_FINAL_LUMA_GAIN", 2.0)
    kits = [(22.1, 5.0, 5.0)] * 5 + [(31.5, -7.4, 28.9)] * 5 + [(22.2, -4.1, 19.2)]
    clf = TeamClassifier(n_clusters=2, min_unique_tracks=999)
    clf.extract_jersey_color = lambda _f, bbox, tone=None: np.add(kits[bbox[0]], 0.05 * bbox[0]).astype(np.float32)
    clf._note_light_and_classes = _fixed_light(clf)
    for _ in range(10):
        clf.assign_teams([{"track_id": t, "class_name": "player", "bbox": [t]} for t in range(len(kits))], None)
    final = clf.recluster_teams()
    assert {t for t, x in final.items() if x == final["0"]} == {"0", "1", "2", "3", "4", "10"}


def _run_with_referee_boxes(shares):
    """`shares`: iz -> 10 karenin kaçında tespit "hakem" diyor."""
    clf = TeamClassifier(n_clusters=2)
    frame, dets = _scene()
    for f in range(N_FRAMES):
        clf.assign_teams([d | {"class_name": "referee" if f % 10 >= 10 - shares.get(d["track_id"], 0) else "player"}
                          for d in dets], frame)
    return clf


def test_referee_by_kit_needs_both_an_odd_kit_and_detector_votes(recluster_on, monkeypatch):
    shares = {5: 3, 6: 7}  # turuncu hakem çoğu karede oyuncu, beyaz oyuncu çoğu karede hakem sanılıyor
    off = _run_with_referee_boxes(shares).recluster_teams()
    assert off["5"] in ("Team A", "Team B") and "6" not in off, "hata yeniden üretilmeli"
    monkeypatch.setattr(config, "TEAM_CLASSIFIER_REFEREE_BY_KIT", True)
    on = _run_with_referee_boxes(shares).recluster_teams()
    assert on["5"] == "Referee" and on["6"] == on["7"] != on["1"]
    assert _run_with_referee_boxes({6: 7}).recluster_teams()["5"] != "Referee"  # yalnız aykırı forma yetmez (kaleci olabilir)


@pytest.mark.parametrize("flush_interval", [0, 2])
@pytest.mark.parametrize("by_kit", [False, True])
def test_exporter_referee_rows_follow_the_track_only_when_on(tmp_path, monkeypatch, flush_interval, by_kit):
    monkeypatch.setattr(config, "TEAM_CLASSIFIER_REFEREE_BY_KIT", by_kit)
    ex = DataExporter(fps=25.0, output_dir=str(tmp_path), flush_interval=flush_interval, enable_csv=True, enable_sql=True)
    for f in range(8):
        ex.append_frame_data(f, [{"track_id": t, "class_name": c, "team": "Referee", "bbox": [0, 0, 9, 9], "confidence": 0.9}
                                 for t, c in ((1, "referee"), (2, "referee"), (3, "player"))])
    ex.postprocess(team_map={})
    ex.relabel_teams({"1": "Team A", "2": "Referee", "3": "Referee"})
    csv_df = pd.read_csv(ex.export_to_csv())
    with sqlite3.connect(ex.export_to_sql()) as conn:
        sql_df = pd.read_sql_query(f'SELECT * FROM "{config.EXPORT_SQL_TABLE_NAME}"', conn)
    first = ("player", "Team A") if by_kit else ("referee", "Referee")
    for df in (csv_df, sql_df):
        got = {(int(t), c, x) for t, c, x in zip(df.track_id, df.class_name, df.team)}
        assert got == {(1, *first), (2, "referee", "Referee"), (3, "player", "Referee")}
