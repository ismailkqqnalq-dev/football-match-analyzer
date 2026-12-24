"""Yalnız orta çizgi + orta yuvarlağın göründüğü karelerde saha oturtma testleri (sentetik kamera)."""

import cv2
import numpy as np
import pytest

from config import config
from modules.pitch_line_refiner import pitch_line_samples
from modules.rfdetr_pitch_calibrator import RFDETRPitchCalibrator, template_world_meters

W, H = 1280, 720
CENTER = np.array([52.5, 34.0])


def camera(x=0.0, y=38.0, height=4.0, focal=1.2, target=(0.0, 0.0)):
    """Yakın taç çizgisi tarafında duran kamera: saha metresi -> piksel tablosu (konumlar saha merkezine göre)."""
    pos = np.array([x, y, -height])
    z = np.array([target[0], target[1], 0.0]) - pos
    z /= np.linalg.norm(z)
    right = np.cross([0.0, 0.0, 1.0], z)
    right /= np.linalg.norm(right)
    R = np.array([right, np.cross(z, right), z])
    f = focal * W
    G = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]]) @ np.c_[R[:, 0], R[:, 1], -R @ pos]
    return G @ np.array([[1, 0, -CENTER[0]], [0, 1, -CENTER[1]], [0, 0, 1.0]])


def project(G, pts):
    q = np.c_[pts, np.ones(len(pts))] @ G.T
    return np.where(q[:, 2:] > 1e-6, q[:, :2] / np.maximum(q[:, 2:], 1e-6), -1e6)


def render(G, lines=True):
    """Yeşil zemin + ufuk + beyaz saha çizgileri."""
    img = np.full((H, W, 3), 150, np.uint8)
    ys, xs = np.mgrid[0:H, 0:W]
    far = np.linalg.inv(G) @ np.c_[xs.ravel(), ys.ravel(), np.ones(W * H)].T
    ground = (far[2] > 0) & (far[1] / np.where(far[2] == 0, 1, far[2]) > -8)
    img[ground.reshape(H, W)] = (50, 130, 60)
    if lines:
        p = project(G, pitch_line_samples(0.05))
        ok = (p[:, 0] >= 0) & (p[:, 0] < W) & (p[:, 1] >= 0) & (p[:, 1] < H)
        for u, v in p[ok]:
            cv2.circle(img, (int(round(u)), int(round(v))), 1, (235, 235, 235), -1)
    return img


def midfield_keypoints(G, side, noise_px=0.0, seed=0):
    px = project(G, template_world_meters(side)) + np.random.default_rng(seed).normal(0, noise_px, (19, 2))
    seen = (px[:, 0] >= 0) & (px[:, 0] < W) & (px[:, 1] >= 0) & (px[:, 1] < H) & (np.arange(19) >= 13)
    return np.c_[px, np.where(seen, 0.95, 0.0)]


def calibrator(midfield):
    return RFDETRPitchCalibrator(predictions={}, midfield=midfield, line_refine=False)


def median_error_m(H_px_to_m, G):
    gx, gy = np.meshgrid(np.linspace(0.1, 0.9, 7) * W, np.linspace(0.1, 0.9, 7) * H)
    grid = np.c_[gx.ravel(), gy.ravel()]
    q = np.c_[grid, np.ones(len(grid))] @ np.linalg.inv(G).T
    m = q[:, :2] / q[:, 2:]
    keep = (q[:, 2] > 0) & (m >= 0).all(axis=1) & (m <= 2 * CENTER).all(axis=1)
    got = cv2.perspectiveTransform(grid[None], H_px_to_m)[0]
    return float(np.median(np.linalg.norm(got - m, axis=1)[keep]))


CAMERAS = [dict(height=2.5, y=45.0), dict(height=4.0, x=12.0), dict(height=6.0, x=-10.0, y=45.0), dict(height=10.0, focal=1.0)]


@pytest.mark.parametrize("cam", CAMERAS)
def test_perfect_midfield_points_are_rejected_by_normal_path(cam):
    G = camera(**cam)
    res = calibrator(False).estimate_homography_from_19_keypoints(midfield_keypoints(G, "L"), (H, W, 3), render(G))
    assert not res.success
    assert res.reason == "collinear_keypoints"


@pytest.mark.parametrize("side", ["L", "R"])
@pytest.mark.parametrize("cam", CAMERAS)
def test_midfield_path_recovers_known_camera(cam, side):
    G = camera(**cam)
    cal = calibrator(True)
    res = cal.estimate_homography_from_19_keypoints(midfield_keypoints(G, side, 1.5), (H, W, 3), render(G))
    assert res.success, res.reason
    assert (res.reason, res.side, cal.last_side) == ("ok_midfield", side, side)
    assert median_error_m(res.homography_matrix, G) < 1.0


def test_default_is_off():
    assert config.PITCH_RFDETR_MIDFIELD_ENABLED is False
    assert RFDETRPitchCalibrator(predictions={}).midfield is None


def test_rejected_without_image_confirmation():
    G = camera()
    kps = midfield_keypoints(G, "L")
    cal = calibrator(True)
    assert not cal.estimate_homography_from_19_keypoints(kps, (H, W, 3)).success
    assert not cal.estimate_homography_from_19_keypoints(kps, (H, W, 3), render(G, lines=False)).success
    # Çizgiler başka bir kameranın gördüğü yerde: noktalar kendi içinde tutarlı ama görüntü doğrulamıyor
    other = render(camera(target=(14.0, -12.0), focal=0.9))
    assert not cal.estimate_homography_from_19_keypoints(kps, (H, W, 3), other).success


def test_very_low_camera_without_near_line_end_is_rejected_as_uncertain():
    """2,5 m yükseklikte, orta çizginin yakın ucu görünmezken birkaç piksel metrelere döner."""
    G = camera(height=2.5, y=38.0)
    kps = midfield_keypoints(G, "L")
    cal = calibrator(True)
    assert not cal.estimate_homography_from_19_keypoints(kps, (H, W, 3), render(G)).success
    seen = kps[:, 2] > 0
    _, _, reason = cal.midfield.calibrate(render(G), kps[seen, :2], np.where(seen)[0], cal._world_templates)
    assert reason == "midfield_uncertain"


def test_contradictory_half_labels_are_rejected():
    """circle_near yuvarlağın öbür ucunda: orta çizgi etiketleri "L", yuvarlak ucu "R" diyor."""
    G = camera(x=8.0)
    kps = midfield_keypoints(G, "L")
    kps[13] = midfield_keypoints(G, "R")[13]
    assert not calibrator(True).estimate_homography_from_19_keypoints(kps, (H, W, 3), render(G)).success


def test_too_few_points_are_rejected():
    G = camera()
    for drop in ([13], [14, 15, 18]):
        kps = midfield_keypoints(G, "L")
        kps[drop, 2] = 0.0
        assert not calibrator(True).estimate_homography_from_19_keypoints(kps, (H, W, 3), render(G)).success


def test_frames_accepted_by_normal_path_are_unchanged():
    G = camera(height=8.0, target=(-20.0, 0.0), focal=0.7)
    px = project(G, template_world_meters("L"))
    seen = (px[:, 0] >= 0) & (px[:, 0] < W) & (px[:, 1] >= 0) & (px[:, 1] < H)
    kps, img = np.c_[px, seen * 0.95], render(G)
    off = calibrator(False).estimate_homography_from_19_keypoints(kps, (H, W, 3), img)
    on = calibrator(True).estimate_homography_from_19_keypoints(kps, (H, W, 3), img)
    assert off.success and on.success
    assert on.reason == off.reason
    np.testing.assert_array_equal(on.homography_matrix, off.homography_matrix)
