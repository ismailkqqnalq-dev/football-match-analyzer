"""Ton özelliği (TEAM_CLASSIFIER_TONE_FEATURE): boş kutu eleme, gölge ve forma ayrımı."""
import numpy as np
import pytest

from config import config
from modules.team_classifier import TeamClassifier
from tests import test_phase_a1_team_classifier as a1


@pytest.fixture
def tone_on(monkeypatch):
    monkeypatch.setattr(config, "USES_FINE_TUNED_FOOTBALL_MODEL", True)
    monkeypatch.setattr(config, "TEAM_CLASSIFIER_TONE_FEATURE", True)


def test_tone_feature_is_off_by_default():
    assert config.TEAM_CLASSIFIER_TONE_FEATURE is False


def test_empty_grass_box_gives_no_colour_sample(tone_on):
    noise = np.random.default_rng(0).integers(-3, 4, (200, 200, 3))
    frame = (np.array([60, 130, 70]) + noise).astype(np.uint8)
    clf = TeamClassifier(n_clusters=2)
    assert clf.extract_jersey_color(frame, [40, 40, 90, 160]) is None
    frame[60:120, 55:75] = (240, 240, 240)
    assert clf.extract_jersey_color(frame, [40, 40, 90, 160]) is not None


def test_tone_is_stable_under_shadow_and_luma_orders_teams():
    f = TeamClassifier._tone_feature
    # Aynı kırmızı formanın güneş ve gölge LAB ortalaması
    sun, shade = f(np.array([115.0, 198.0, 170.0])), f(np.array([55.0, 170.0, 153.0]))
    blue = f(np.array([110.0, 140.0, 75.0]))
    assert np.linalg.norm(sun - shade) < 0.5 * np.linalg.norm(sun - blue)
    assert f(np.array([25.0, 128.0, 128.0]))[0] < f(np.array([245.0, 128.0, 128.0]))[0]


@pytest.mark.parametrize("scale", [0.45, 0.35])
def test_existing_kit_and_shadow_guards_hold_with_tone_feature(tone_on, monkeypatch, scale):
    a1.test_r4_stadium_shadow_invariance(monkeypatch)
    a1.test_r4_white_vs_black_under_035_shadow(monkeypatch)
    a1.test_r4_red_white_stripes_vs_solid_red_and_achromatic_under_deep_shadow(monkeypatch, scale)
    a1.test_r4_striped_and_split_kits_classification(monkeypatch)
