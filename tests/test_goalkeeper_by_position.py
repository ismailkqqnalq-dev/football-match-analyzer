"""Konumdan kaleci (TEAM_CLASSIFIER_GK_BY_POSITION): farklı formalı kaleci, savunduğu kalenin takımına yazılmalı."""
import cv2
import numpy as np
import pytest

from config import config
from modules.team_classifier import TeamClassifier

BLACK, WHITE, PINK = (30, 30, 30), (235, 235, 235), (170, 90, 240)
KEEPER = 11


@pytest.fixture(autouse=True)
def gk_on(monkeypatch):
    monkeypatch.setattr(config, "TEAM_CLASSIFIER_FINAL_RECLUSTER", True)
    monkeypatch.setattr(config, "TEAM_CLASSIFIER_GK_BY_POSITION", True)


def _play(keeper_kit=PINK, keeper_x=5.0, keeper_y=34.0, on_pitch=True, mirror_after=None, frames=100):
    """Siyahlar (1-5) sol kaleyi, beyazlar (6-10) sağ kaleyi savunur; pembe kaleci (11) solda. Kaleci takımını döndürür."""
    clf = TeamClassifier(n_clusters=2)
    kits = {t: BLACK if t <= 5 else WHITE for t in range(1, 11)} | {KEEPER: keeper_kit}
    frame = np.full((360, 720, 3), (60, 130, 70), np.uint8)
    dets = []
    for i, (tid, bgr) in enumerate(kits.items()):
        x = 20 + 60 * i
        cv2.rectangle(frame, (x + 13, 145), (x + 27, 190), bgr, -1)
        pitch_x = keeper_x if tid == KEEPER else (25.0 if tid <= 5 else 45.0) + 2 * (tid % 5)
        dets.append({"bbox": [x, 120, x + 40, 220], "track_id": tid, "class_name": "player", "confidence": 0.9,
                     "pitch_x": pitch_x, "pitch_y": keeper_y if tid == KEEPER else 10.0 + 4 * tid, "on_pitch": on_pitch})
    for f in range(frames):
        clf.frame_idx = f
        second_half = mirror_after is not None and f >= mirror_after
        now = [dict(d, pitch_x=105.0 - d["pitch_x"]) if second_half and d["track_id"] != KEEPER else dict(d) for d in dets]
        if second_half:  # ikinci yarıda sol kalede rakibin kalecisi durur (yeni iz)
            now[-1]["track_id"] = KEEPER + 1
        clf.assign_teams(now, frame)
    final = clf.recluster_teams()
    assert len({final[str(t)] for t in range(1, 6)}) == 1 and final["1"] != final["6"]
    names = {final["1"]: "siyah", final["6"]: "beyaz"}
    return {t: names[x] for t, x in final.items()}


def test_is_off_by_default():
    import importlib.util
    spec = importlib.util.spec_from_file_location("fresh_config", config.__file__)
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)
    assert fresh.TEAM_CLASSIFIER_GK_BY_POSITION is False


def test_keeper_goes_to_the_team_defending_that_goal(monkeypatch):
    assert _play()["11"] == "siyah"
    monkeypatch.setattr(config, "TEAM_CLASSIFIER_GK_BY_POSITION", False)
    assert _play()["11"] == "beyaz", "hata yeniden üretilmeli: pembe, renge göre beyaza yakın"


def test_attacker_in_team_kit_in_front_of_goal_keeps_the_team():
    assert _play(keeper_kit=WHITE)["11"] == "beyaz"


@pytest.mark.parametrize("kw", [{"on_pitch": False}, {"keeper_x": 30.0, "keeper_y": 34.0}, {"keeper_y": 4.0}])
def test_no_decision_without_reliable_position_near_the_goal(kw):
    assert _play(**kw)["11"] == "beyaz"


def test_sides_change_at_half_time(monkeypatch):
    monkeypatch.setattr(config, "TEAM_CLASSIFIER_GK_SIDE_WINDOW", 20)
    final = _play(mirror_after=100, frames=200)
    assert (final["11"], final["12"]) == ("siyah", "beyaz")
