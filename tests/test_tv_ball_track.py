import numpy as np
import pytest

from modules import tv_ball_track as tv


def _cands(rows):
    return [np.array(r, dtype=float).reshape(-1, 3) for r in rows]


def test_track_takes_weak_candidate_on_path_and_rejects_far_strong_one():
    rows = []
    for t in range(12):
        r = [[100 + 10 * t, 500, 0.9 if t != 5 else 0.05]]
        if t == 3:
            r.append([1500, 200, 0.75])  # uzakta tek karelik güçlü sahte aday
        rows.append(r)
    out = tv.track_ball(_cands(rows))
    assert out[5][:2] == (150.0, 500.0)
    assert out[3][:2] == (130.0, 500.0)


def test_track_interpolates_short_gap():
    rows = [[[100 + 10 * t, 500, 0.9]] if t != 6 else [] for t in range(12)]
    out = tv.track_ball(_cands(rows))
    assert out[6][2] == "interp"
    assert out[6][0] == pytest.approx(160.0)


def test_track_empty_input():
    assert tv.track_ball(_cands([[], [], []])) == {}


def test_compensate_removes_camera_pan():
    # top sahada duruyor, kamera her adımda içeriği 5 px sola kaydırıyor
    T = 10
    track = {t: (500.0 - 5 * t, 300.0, "det") for t in range(T)}
    shifts = np.array([[0.0, 0.0]] + [[-5.0, 0.0]] * (T - 1))
    P = tv.compensate(track, shifts, T)
    assert np.allclose(P[:, 0], 500.0)


def test_detect_pass_moment_on_direction_change_and_ignores_steady_roll():
    T = 60
    P = np.full((T, 2), np.nan)
    for t in range(T):
        P[t] = (1000 - 2 * t, 400) if t < 30 else (940 + 20 * (t - 30), 400)  # yavaş geri, sonra hızlı ileri
    moments = tv.detect_pass_moments(P)
    assert len(moments) == 1
    assert abs(moments[0] - 30) <= tv.PASS_WINDOW_STEPS

    steady = np.array([[100 + 20 * t, 400] for t in range(T)], dtype=float)
    assert tv.detect_pass_moments(steady) == []


def test_estimate_camera_shift_recovers_translation():
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(0)
    base = (rng.random((540, 960)) * 255).astype(np.uint8)
    base = cv2.GaussianBlur(base, (9, 9), 3)
    moved = np.roll(base, 24, axis=1)  # içerik 24 px sağa
    dx, dy = tv.estimate_camera_shift(base, moved)
    assert dx == pytest.approx(24, abs=4)
    assert dy == pytest.approx(0, abs=4)


def test_coverage():
    assert tv.coverage({0: (0, 0, "det"), 2: (0, 0, "det")}, 4) == 0.5
    assert tv.coverage({}, 0) is None
