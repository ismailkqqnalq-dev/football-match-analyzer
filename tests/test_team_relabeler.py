"""Maç sonu takım/diğer düzeltici (config.TEAM_RELABEL_ENABLED)."""
import sqlite3

import numpy as np
import pandas as pd
import pytest

from config import config
from modules import team_relabeler as tr
from modules.data_exporter import DataExporter
from tests.test_team_final_recluster import N_FRAMES, _run_main

RED, BLUE, YELLOW, GRASS = (40, 40, 200), (90, 40, 30), (30, 220, 230), (60, 130, 70)
FRAMES = 150
REF_TID = 100
# 22 oyuncu (0-10 kırmızı, 11-21 koyu mavi) + 100 numaralı gerçek hakem (sarı).
FAKE_REFS = range(11, 19)  # dedektörün hakem sandığı koyu mavi oyuncular


@pytest.fixture(autouse=True)
def fake_embedding(monkeypatch):
    """ResNet18 yerine küçültülmüş görüntü (test ağırlık indirmesin, hızlı olsun)."""
    monkeypatch.setattr(tr, "_embed", lambda crops: crops[:, ::6, ::6].reshape(len(crops), -1).astype(np.float32) / 255.0)


def _crop(color, rng):
    img = np.full((48, 24, 3), GRASS, np.float32)
    img[8:34, 5:19] = color
    return np.clip(img + rng.normal(0, 8, img.shape) + rng.normal(0, 6, 3), 0, 255).astype(np.uint8)


def _match(fake_refs=FAKE_REFS):
    """Her oyuncu maçın yarısında bir iz, öteki yarısında başka iz numarasıyla; karede 22 oyuncu + 1 hakem."""
    rng = np.random.default_rng(0)
    crops, frames, tids, rows = [], [], [], []
    for f in range(FRAMES):
        half = 0 if f < FRAMES // 2 else 1
        for p in list(range(22)) + [REF_TID]:
            tid = p if p == REF_TID else p + 22 * half
            color = YELLOW if p == REF_TID else (RED if p < 11 else BLUE)
            cls = "referee" if p == REF_TID or p in fake_refs else "player"
            team = "Referee" if cls == "referee" else ("Team A" if color == BLUE else "Team B")
            crops.append(_crop(color, rng))
            frames.append(f)
            tids.append(tid)
            rows.append((f, str(tid), cls, team, 100.0, 180.0, True, 50.0, 30.0))
        rows.append((f, "ball", "ball", None, 0.0, 5.0, True, 50.0, 30.0))
    table = pd.DataFrame(rows, columns=tr._EXPORT_COLUMNS)
    return np.stack(crops), np.array(frames), np.array(tids), table


def _kit(tid):
    return "ref" if tid == REF_TID else ("red" if tid % 22 < 11 else "blue")


def test_fake_referees_return_to_their_team_and_real_one_stays_out():
    crops, frames, tids, table = _match()
    out = tr.relabel(crops, frames, tids, table)
    people = out[out.class_name != "ball"]
    teams = people.groupby(people.track_id.astype(int).map(_kit)).team.agg(set).to_dict()
    assert teams["ref"] == {"Other"}
    assert len(teams["red"]) == 1 and len(teams["blue"]) == 1 and teams["red"] != teams["blue"]
    assert set(people[people.track_id.astype(int) != REF_TID].class_name) == {"player"}
    pd.testing.assert_frame_equal(out[out.class_name == "ball"], table[table.class_name == "ball"])


def test_product_labels_keep_team_names_and_goalkeepers():
    crops, frames, tids, table = _match()
    table.loc[table.track_id == "0", ["class_name", "team"]] = ["goalkeeper", "Goalkeeper"]
    labels = tr._product_labels(table, tr.relabel(crops, frames, tids, table))
    assert (0, str(REF_TID)) not in labels and not any(tid == "0" for _, tid in labels)
    assert labels[0, "11"] == ("Team A", "player")  # koyu mavi eskiden de "Team A" idi: adlar korunur
    assert (0, "1") not in labels  # doğru yazılmış satır değişmez


def test_referee_rows_stay_when_the_detector_finds_a_single_referee():
    crops, frames, tids, table = _match(fake_refs=())
    fixed = tr.relabel(crops, frames, tids, table)
    fixed.loc[fixed.track_id == str(REF_TID), "team"] = "Team A"  # yöntem gerçek hakemi takıma yazsa bile
    fixed.loc[fixed.track_id == "3", "team"] = "Other"            # kaleci gibi: iki takıma da uymuyor
    table.loc[table.track_id == "1", "team"] = "Team A"           # yanlış takım yine düzelir
    labels = tr._product_labels(table, fixed)
    assert {tid for _, tid in labels} == {"1"} and set(labels.values()) == {("Team B", "player")}


def test_referee_rows_stay_without_pitch_positions():
    crops, frames, tids, table = _match()
    table[["pitch_x", "pitch_y"]] = None  # kalibrasyonsuz maç: sahte hakem kanıtlanamaz
    assert tr._product_labels(table, tr.relabel(crops, frames, tids, table)) == {}


class _Collector:
    def __init__(self, crops, frames, tids):
        self.data = crops, frames, tids

    def arrays(self):
        return tuple(a.copy() for a in self.data)


def _export(tmp_path, table, flush_interval):
    ex = DataExporter(fps=25.0, output_dir=str(tmp_path), flush_interval=flush_interval,
                      enable_csv=True, enable_sql=True)
    for f, group in table.groupby("frame_idx"):
        ex.append_frame_data(f, [{"track_id": r.track_id, "class_name": r.class_name, "team": r.team,
                                  "bbox": [0, 100, 40, 180], "confidence": 0.9, "on_pitch": True,
                                  "pitch_x": r.pitch_x, "pitch_y": r.pitch_y}
                                 for r in group.itertuples()])
    ex.postprocess(team_map={})
    return ex, ex.export_to_csv(), ex.export_to_sql()


def _read_sql(path):
    with sqlite3.connect(path) as conn:
        return pd.read_sql_query(f'SELECT * FROM "{config.EXPORT_SQL_TABLE_NAME}"', conn)


@pytest.mark.parametrize("flush_interval", [0, 20])
def test_export_files_and_memory_are_patched(tmp_path, monkeypatch, flush_interval):
    monkeypatch.setattr(tr, "MIN_CROPS", 100)
    crops, frames, tids, table = _match()
    ex, csv_path, sql_path = _export(tmp_path, table, flush_interval)
    labels = tr.relabel_export(_Collector(crops, frames, tids), ex, csv_path, sql_path)
    assert labels
    for df in (pd.read_csv(csv_path), _read_sql(sql_path)):
        people = df[df.class_name != "ball"]
        assert set(people[people.track_id.astype(int) == REF_TID].team) == {"Referee"}
        rest = people[people.track_id.astype(int) != REF_TID]
        assert set(rest.team) == {"Team A", "Team B"} and set(rest.class_name) == {"player"}
    assert all(r["class_name"] == "player" for r in ex.records if r["track_id"] not in ("ball", str(REF_TID)))


def test_too_few_crops_keeps_old_labels_and_warns(tmp_path, capsys):
    crops, frames, tids, table = _match()
    ex, csv_path, sql_path = _export(tmp_path, table, 0)
    before = open(csv_path, "rb").read(), _read_sql(sql_path)
    assert tr.relabel_export(_Collector(crops[:50], frames[:50], tids[:50]), ex, csv_path, sql_path) == {}
    assert open(csv_path, "rb").read() == before[0]
    pd.testing.assert_frame_equal(_read_sql(sql_path), before[1])
    assert "UYARI" in capsys.readouterr().out


def test_collector_skips_predicted_and_ball_and_stays_bounded():
    frame = np.zeros((200, 200, 3), np.uint8)
    box = [10, 10, 40, 90]
    dets = [{"track_id": 1, "class_name": "referee", "bbox": box},
            {"track_id": 2, "class_name": "goalkeeper", "bbox": box},
            {"track_id": 3, "class_name": "player", "bbox": box, "is_predicted": True},
            {"track_id": "ball", "class_name": "ball", "bbox": box},
            {"track_id": 4, "class_name": "player", "bbox": [-30, 10, -5, 90]}]  # kare dışı
    c = tr.CropCollector(stride=5, max_crops=40)
    for f in range(1000):
        c.add(f, dets, frame)
        assert c.count <= 40
    crops, frames, tids = c.arrays()
    assert crops.shape == (len(tids), 48, 24, 3) and set(tids) == {1, 2}
    assert frames[0] == 0 and frames[-1] >= 500 and len(set(np.diff(np.unique(frames)))) == 1


def test_default_off_and_main_never_touches_the_relabeler(tmp_path, monkeypatch):
    assert config.TEAM_RELABEL_ENABLED is False

    def boom(*a, **k):
        raise AssertionError("ayar kapalıyken yeni kod çalışmamalı")

    for owner, name in ((tr, "CropCollector"), (tr, "relabel_export"), (tr, "apply_labels"), (DataExporter, "relabel_rows")):
        monkeypatch.setattr(owner, name, boom)
    _run_main(tmp_path, monkeypatch, 5)


@pytest.mark.parametrize("flush_interval", [0, 5])
def test_main_writes_corrected_labels_to_csv_and_video(tmp_path, monkeypatch, flush_interval):
    """Bağlantı sınaması: sayısal çekirdek taklit; 1-4 ile 6-10 iki takım, turuncu iz (5) "Other" (eski etiketi kalır)."""
    def fake(crops, frames, tid, table):
        out = table.copy()
        ids = pd.to_numeric(out.track_id, errors="coerce")
        out.loc[ids < 5, "team"], out.loc[ids == 5, "team"], out.loc[ids > 5, "team"] = "Team A", "Other", "Team B"
        return out

    monkeypatch.setattr(config, "TEAM_RELABEL_ENABLED", True)
    monkeypatch.setattr(config, "TEAM_RELABEL_SAMPLE_STRIDE", 1)
    monkeypatch.setattr(tr, "MIN_CROPS", 1)
    monkeypatch.setattr(tr, "MIN_TRACKS", 1)
    monkeypatch.setattr(tr, "relabel", fake)
    df, _, drawn = _run_main(tmp_path, monkeypatch, flush_interval)
    teams = df.groupby("track_id").team.agg(lambda s: "/".join(sorted(set(s)))).to_dict()
    left, right = {teams[t] for t in range(1, 5)}, {teams[t] for t in range(6, 11)}
    assert len(left) == len(right) == 1 and left | right == {"Team A", "Team B"}
    assert set(df[df.track_id == 5].class_name) == {"player"}
    assert len(drawn) == N_FRAMES and all(d[t] == teams[t] for d in drawn for t in (1, 10))
