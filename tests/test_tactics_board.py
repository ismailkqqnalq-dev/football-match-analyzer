import cv2
import numpy as np

from modules import tactics_board as tb


def test_to_px_corners_center_and_vertical_direction():
    g = tb.BoardGeometry(1080, 1920)
    x0, y0 = g.to_px(0, 0)            # sol alt köşe
    x1, y1 = g.to_px(105, 68)         # sağ üst köşe
    assert x1 > x0                    # y arttıkça sağa
    assert y1 < y0                    # x arttıkça YUKARI (satır azalır)
    assert (y0 - y1) > (x1 - x0)      # saha dikey: uzunluk > genişlik
    cx, cy = g.to_px(52.5, 34)
    assert abs(cx - (x0 + x1) / 2) <= 1 and abs(cy - (y0 + y1) / 2) <= 1
    # saha üst %10 ve alt %8 boşluğu bırakır, yatayda ortalıdır
    assert y1 >= 0.10 * 1920 - 1 and y0 <= (1 - 0.08) * 1920 + 1
    assert abs(cx - 540) <= 1


def test_draw_board_shape_dtype_and_white_at_center():
    img = tb.draw_board(1080, 1920)
    assert img.shape == (1920, 1080, 3) and img.dtype == np.uint8
    g = tb.BoardGeometry(1080, 1920)
    cx, cy = g.to_px(52.5, 34)
    assert (img[cy - 3:cy + 4, cx - 3:cx + 4] > 200).all(axis=2).any()   # santra noktası / orta çizgi
    ox, oy = g.to_px(52.5, 34 + tb.CENTER_CIRCLE_R)                      # orta yuvarlak üzerinde
    assert (img[oy - 3:oy + 4, ox - 3:ox + 4] > 200).all(axis=2).any()
    assert img[5, 5].tolist() == list(tb.BG_COLOR)                       # üst boşluk sade zemin


def test_draw_board_penalty_arc_is_outside_box_only():
    img = tb.draw_board()
    g = tb.BoardGeometry()
    ax, ay = g.to_px(11 + tb.CENTER_CIRCLE_R, 34)    # yayın en uç noktası (kutunun dışında)
    assert (img[ay - 3:ay + 4, ax - 3:ax + 4] > 200).all(axis=2).any()
    ix, iy = g.to_px(11 - tb.CENTER_CIRCLE_R + 3, 34)  # yayın kutu içinde kalan yarısı çizilmez
    assert not (img[iy - 2:iy + 3, ix - 2:ix + 3] > 200).all(axis=2).any()


def test_draw_players_center_has_team_color():
    img = tb.draw_board()
    g = tb.BoardGeometry()
    players = [
        {"x": 30, "y": 20, "team": 0, "label": ""},
        {"x": 70, "y": 50, "team": 1, "label": ""},
        {"x": 50, "y": 34, "team": 0, "label": "LB"},
    ]
    tb.draw_players(img, g, players)
    for p in players[:2]:
        px, py = g.to_px(p["x"], p["y"])
        assert img[py, px].tolist() == list(tb.DEFAULT_TEAM_COLORS[p["team"]])
    # etiketli pulda merkez yazıyla kaplı olabilir; kenara yakın iç nokta takım rengidir
    px, py = g.to_px(50, 34)
    assert img[py + int(g.player_radius_px * 0.8), px].tolist() == list(tb.DEFAULT_TEAM_COLORS[0])
    custom = {0: (1, 2, 3)}
    img2 = tb.draw_board()
    tb.draw_players(img2, g, [{"x": 30, "y": 20, "team": 0, "label": ""}], team_colors=custom)
    px, py = g.to_px(30, 20)
    assert img2[py, px].tolist() == [1, 2, 3]


def test_cluster_lines_finds_4141_lines():
    players = (
        [{"x": 5, "y": 34, "team": 0}]
        + [{"x": 24 + d, "y": y, "team": 0} for d, y in zip((0, 1, -1, 0), (58, 10, 41, 27))]
        + [{"x": 36, "y": 34, "team": 0}]
        + [{"x": 46, "y": y, "team": 0} for y in (10, 27, 41, 58)]
        + [{"x": 57, "y": 34, "team": 0}]
        + [{"x": 80, "y": y, "team": 1} for y in (17, 34, 51)]
    )
    lines = tb.cluster_lines(players, team=0)
    assert [len(l) for l in lines] == [1, 4, 1, 4, 1]
    assert [p["y"] for p in lines[1]] == [10, 27, 41, 58]                 # y sırası
    assert [len(l) for l in tb.cluster_lines(players, team=1)] == [3]     # takımlar karışmaz
    assert len(tb.cluster_lines(players)) == 6                            # takım verilmezse hepsi (x=80 ayrı hat)


def test_formation_lines_arrows_rings_title_press_draw_something():
    g = tb.BoardGeometry()
    base = tb.draw_board()
    players = [{"x": 24, "y": 10, "team": 0}, {"x": 24, "y": 58, "team": 0}]
    img = base.copy()
    tb.draw_formation_lines(img, g, players, 0)
    mx, my = g.to_px(24, 34)
    assert not np.array_equal(img[my - 2:my + 3, mx], base[my - 2:my + 3, mx])   # iki oyuncu arasına çizgi

    for fn, args in [
        (tb.draw_arrows, ([{"from": (30, 20), "to": (50, 20), "team": 0, "dashed": True},
                           {"from": (30, 40), "to": (50, 40), "team": 1, "dashed": False}],)),
        (tb.draw_marking_rings, ([((30, 20), (35, 22))],)),
        (tb.draw_press_zone, ([(60, 34), (62, 36), (58, 30)],)),
    ]:
        out = base.copy()
        assert fn(out, g, *args) is out
        assert not np.array_equal(out, base)

    out = base.copy()
    tb.draw_title(out, "Çıkış Pası: Şampiyon İçin", "Ğ-Ü-Ö alt başlık")
    assert not np.array_equal(out[:int(1920 * 0.10)], base[:int(1920 * 0.10)])
    assert np.array_equal(out[int(1920 * 0.10):], base[int(1920 * 0.10):])       # yalnızca üst boşluk değişir


def test_press_zone_is_yellowish_near_points_and_absent_far_away():
    g = tb.BoardGeometry()
    base = tb.draw_board()
    img = base.copy()
    tb.draw_press_zone(img, g, [(70, 34)] * 3, bandwidth=4.0)
    nx, ny = g.to_px(70, 34)
    fx, fy = g.to_px(10, 34)
    assert img[ny, nx, 2] > base[ny, nx, 2]                        # kırmızı kanal arttı (sarıya doğru)
    assert np.array_equal(img[fy - 2:fy + 3, fx - 2:fx + 3], base[fy - 2:fy + 3, fx - 2:fx + 3])
    assert np.array_equal(tb.draw_press_zone(base.copy(), g, []), base)


def test_interpolate_players_linear_and_length_check():
    a = [{"x": 0, "y": 0, "team": 0, "label": "1"}]
    b = [{"x": 10, "y": 20, "team": 1, "label": "x"}]
    mid = tb.interpolate_players(a, b, 0.5)[0]
    assert (mid["x"], mid["y"], mid["team"], mid["label"]) == (5, 10, 0, "1")
    assert tb.interpolate_players(a, None, 1.0)[0]["x"] == 0
    try:
        tb.interpolate_players(a, b + b, 0.5)
        raise AssertionError("ValueError bekleniyordu")
    except ValueError:
        pass


def test_render_video_writes_file_with_expected_frame_count(tmp_path):
    p_from = [{"x": 30, "y": 20, "team": 0, "label": "7"}, {"x": 60, "y": 40, "team": 1, "label": "LB"}]
    p_to = [{"x": 40, "y": 25, "team": 0, "label": "7"}, {"x": 55, "y": 35, "team": 1, "label": "LB"}]
    scenes = [
        {"players_from": p_from, "players_to": p_to, "seconds": 1.0, "title": "Sahne 1",
         "arrows": [{"from": (30, 20), "to": (40, 25), "team": 0, "dashed": True}],
         "formation_teams": [0, 1], "rings": [((30, 20), (60, 40))], "press_points": [(50, 30)]},
        {"players_from": p_to, "seconds": 0.5, "title": "Sahne 2", "subtitle": "ikinci"},
    ]
    out = tmp_path / "board.mp4"
    n = tb.render_video(scenes, out, fps=10, width=270, height=480)
    assert n == 15
    assert out.exists() and out.stat().st_size > 0
    cap = cv2.VideoCapture(str(out))
    try:
        got = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        assert abs(got - 15) <= 1
        assert (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) == (270, 480)
        ok, frame = cap.read()
        assert ok and frame.shape == (480, 270, 3)
    finally:
        cap.release()


def test_demo_produces_png_and_mp4(tmp_path):
    png, mp4 = tb.run_demo(tmp_path / "demo")
    img = cv2.imdecode(np.fromfile(str(png), np.uint8), cv2.IMREAD_COLOR)
    assert img.shape == (1920, 1080, 3)
    cap = cv2.VideoCapture(str(mp4))
    try:
        assert abs(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 90) <= 1     # 3 sn x 30 fps
    finally:
        cap.release()
