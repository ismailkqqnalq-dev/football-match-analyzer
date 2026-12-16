import cv2
import numpy as np

from modules import tv_team_passes as tp


def _lab_of(bgr):
    return cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float)


def test_box_distance_zero_inside_and_scaled_by_height():
    box = (100, 100, 140, 200)  # boy 100
    assert tp.box_distance((120, 110), box) == 0.0          # top kutunun içinde (taç atışı)
    assert tp.box_distance((120, 250), box) == 0.5          # ayaktan 50 px aşağıda


def test_torso_color_ignores_local_sunlit_grass():
    grass = (60, 170, 190)    # güneşli çim (sarımsı)
    shirt = (160, 60, 20)     # mavi forma
    img = np.full((300, 300, 3), grass, np.uint8)
    img[100:200, 130:150] = shirt   # dar gövde; kutunun geri kalanı çim
    box = (100, 80, 180, 260)
    c = tp.torso_color(cv2.cvtColor(img, cv2.COLOR_BGR2LAB), box)
    blue = _lab_of(shirt)
    assert np.linalg.norm(c[1:] - blue[1:]) < 3


def test_fit_and_assign_two_teams():
    rng = np.random.default_rng(0)
    a = rng.normal([20, 135, 100], 2, (40, 3))
    b = rng.normal([40, 132, 150], 2, (40, 3))
    C = tp.fit_team_colors(np.vstack([a, b]))
    ka, kb = tp.assign_team(a[0], C), tp.assign_team(b[0], C)
    assert ka != kb
    assert all(tp.assign_team(x, C) == ka for x in a)


def test_classify_moments_team_vote_and_scramble():
    ball = {t: (100.0, 300.0) for t in range(40)}
    alone = [((90, 200, 110, 300), 1)]                          # tek oyuncu topun dibinde
    crowd = [((90, 200, 110, 300), 0), ((95, 210, 115, 305), 1)]  # iki takım dipte
    players = {t: (alone if t < 20 else crowd) for t in range(40)}
    out = tp.classify_moments([15, 35], ball, players, steps_per_sec=10)
    assert out[0] == (1, False)
    assert out[1][1] is True


def test_pass_outcomes_and_summary():
    cl = [(0, False), (0, False), (1, False), (1, True), (0, False), (None, False)]
    oc = tp.pass_outcomes(cl)
    assert oc == [True, False, None, None, None, None]
    s = tp.team_summary(cl, oc)
    assert s["normal_passes"] == 4 and s["scramble_moments"] == 1 and s["unknown_team"] == 1
    assert s["teams"][0] == {"passes": 3, "accurate": 1, "inaccurate": 1}
    assert s["teams"][1] == {"passes": 1, "accurate": 0, "inaccurate": 0}
