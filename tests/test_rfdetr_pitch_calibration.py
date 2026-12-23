"""
test_rfdetr_pitch_calibration.py
--------------------------------
RF-DETR 19-nokta (yarı saha şablonu) saha kalibrasyonu, yarı saha (L/R)
seçimi, belirsizlik reddi, JSON video çıkarıcı (SHA-256 kontrolü),
HybridPitchCalibrator uyumluluğu ve varsayılan yolo_pose geri uyumluluğu
için deterministik birim ve entegrasyon testleri.
"""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main as main_module
from config import config
from modules.camera_motion_tracker import CameraMotionTracker
from modules.perspective_transformer import PerspectiveTransformer
from modules.pitch_calibrator import CalibrationResult, HybridPitchCalibrator
from modules.pitch_line_refiner import pitch_line_samples
from modules.rfdetr_pitch_calibrator import (
    RFDETRPitchCalibrator,
    half_pitch_to_world,
    template_world_meters,
)
from utils import pitch_keypoints_rfdetr as kp_extractor


# ----------------------------------------------------------------------
# Sentetik kamera yardımcıları
# ----------------------------------------------------------------------
def _make_half_pitch_homography_m_to_px(
    side: str,
    frame_size: tuple = (1280, 720),
    rotate_90: bool = False,
) -> np.ndarray:
    """
    Standart yakın taç çizgisi yayın kamerasından sol ('L') veya sağ ('R')
    yarı sahayı gösteren gerçekçi metre -> piksel homografisi üretir.
    `rotate_90=True` kale arkası (90° dönük, L/R belirsiz) kamera simüle eder.
    """
    w, h = float(frame_size[0]), float(frame_size[1])
    if side == "L":
        src_m = np.array(
            [[0.0, 0.0], [52.5, 0.0], [52.5, 68.0], [0.0, 68.0]],
            dtype=np.float64,
        )
    else:
        src_m = np.array(
            [[52.5, 0.0], [105.0, 0.0], [105.0, 68.0], [52.5, 68.0]],
            dtype=np.float64,
        )

    if rotate_90:
        # 90° saat yönünde dönük: (0,0) sağ-üst, (52.5,0) sağ-alt, (52.5,68) sol-alt, (0,68) sol-üst
        dst_px = np.array(
            [
                [w * 0.85, h * 0.18],
                [w * 0.92, h * 0.86],
                [w * 0.08, h * 0.86],
                [w * 0.15, h * 0.18],
            ],
            dtype=np.float64,
        )
    else:
        dst_px = np.array(
            [
                [w * 0.14, h * 0.22],
                [w * 0.86, h * 0.22],
                [w * 0.95, h * 0.88],
                [w * 0.05, h * 0.88],
            ],
            dtype=np.float64,
        )

    H, _ = cv2.findHomography(src_m, dst_px, method=0)
    return np.asarray(H, dtype=np.float64)


def _project_19_keypoints(
    H_m_to_px: np.ndarray,
    side: str,
    noise_sigma_px: float = 0.0,
    seed: int = 0,
    visible_ids=None,
    conf_value: float = 0.95,
) -> np.ndarray:
    """Bilinen homografiyle 19 yarı-saha noktasını piksele izdüşürür -> (19, 3)."""
    world = template_world_meters(side)
    px = cv2.perspectiveTransform(world.reshape(1, -1, 2), H_m_to_px)[0]
    rng = np.random.default_rng(seed)
    if noise_sigma_px > 0.0:
        px = px + rng.normal(0.0, noise_sigma_px, size=px.shape)
    out = np.zeros((19, 3), dtype=np.float64)
    vis_set = set(range(19)) if visible_ids is None else set(visible_ids)
    for i in range(19):
        if i in vis_set:
            out[i] = [px[i, 0], px[i, 1], conf_value]
        else:
            out[i] = [0.0, 0.0, 0.1]
    return out


def _render_pitch_frame(H_m_to_px: np.ndarray, frame_size: tuple = (1280, 720)) -> np.ndarray:
    w, h = frame_size
    rng = np.random.default_rng(7)
    img = np.full((h, w, 3), (40, 140, 40), dtype=np.uint8)
    img = cv2.add(img, rng.integers(0, 14, img.shape, dtype=np.uint8))
    img[:45] = (80, 55, 50)
    samples = pitch_line_samples(0.1)
    hom = np.c_[samples, np.ones(len(samples))] @ H_m_to_px.T
    ok = hom[:, 2] > 1e-6
    pts = hom[ok, :2] / hom[ok, 2:3]
    for x, y in pts:
        if 0 <= x < w and 45 <= y < h:
            cv2.circle(img, (int(round(x)), int(round(y))), 2, (240, 240, 240), -1)
    return img


# ----------------------------------------------------------------------
# 1. Koordinat şablonu ve yarı saha dönüşümü doğrulaması
# ----------------------------------------------------------------------
def test_19_keypoint_half_pitch_to_world_matches_repo_template():
    assert len(config.PITCH_KEYPOINT_NAMES_19) == 19
    assert len(config.PITCH_KEYPOINTS_19_HALF_METERS) == 19

    # 32-noktalı repo şablonu ve PITCH_LANDMARKS_METERS ile birebir tutarlılık
    expected_left = {
        0: config.PITCH_LANDMARKS_METERS["bottom_left_corner"],         # (0, 68)
        1: config.PITCH_LANDMARKS_METERS["left_penalty_box_bottom_left"],
        5: config.PITCH_LANDMARKS_METERS["top_left_corner"],            # (0, 0)
        8: config.PITCH_LANDMARKS_METERS["left_penalty_spot"],          # (11, 34)
        9: config.PITCH_LANDMARKS_METERS["left_penalty_box_bottom_right"],
        10: config.PITCH_KEYPOINTS_32_METERS[11],                        # left_penalty_arc_bottom
        11: config.PITCH_KEYPOINTS_32_METERS[10],                        # left_penalty_arc_top
        12: config.PITCH_LANDMARKS_METERS["left_penalty_box_top_right"],
        13: config.PITCH_LANDMARKS_METERS["center_circle_left"],         # (43.35, 34)
        14: config.PITCH_LANDMARKS_METERS["halfway_bottom"],             # (52.5, 68)
        15: config.PITCH_LANDMARKS_METERS["center_circle_bottom"],       # (52.5, 43.15)
        16: config.PITCH_LANDMARKS_METERS["center_spot"],                # (52.5, 34)
        17: config.PITCH_LANDMARKS_METERS["center_circle_top"],          # (52.5, 24.85)
        18: config.PITCH_LANDMARKS_METERS["halfway_top"],                # (52.5, 0)
    }
    expected_right = {
        0: config.PITCH_LANDMARKS_METERS["top_right_corner"],           # (105, 0)
        5: config.PITCH_LANDMARKS_METERS["bottom_right_corner"],        # (105, 68)
        8: config.PITCH_LANDMARKS_METERS["right_penalty_spot"],         # (94, 34)
        10: config.PITCH_KEYPOINTS_32_METERS[18],                        # right_penalty_arc_top
        11: config.PITCH_KEYPOINTS_32_METERS[19],                        # right_penalty_arc_bottom
        13: config.PITCH_LANDMARKS_METERS["center_circle_right"],        # (61.65, 34)
        14: config.PITCH_LANDMARKS_METERS["halfway_top"],                # (52.5, 0)
        16: config.PITCH_LANDMARKS_METERS["center_spot"],                # (52.5, 34)
        18: config.PITCH_LANDMARKS_METERS["halfway_bottom"],             # (52.5, 68)
    }
    for pid, (ex, ey) in expected_left.items():
        gx, gy = half_pitch_to_world(pid, "L")
        assert gx == pytest.approx(ex, abs=1e-6)
        assert gy == pytest.approx(ey, abs=1e-6)
    for pid, (ex, ey) in expected_right.items():
        gx, gy = half_pitch_to_world(pid, "R")
        assert gx == pytest.approx(ex, abs=1e-6)
        assert gy == pytest.approx(ey, abs=1e-6)

    with pytest.raises(ValueError):
        half_pitch_to_world(19, "L")
    with pytest.raises(ValueError):
        half_pitch_to_world(0, "M")


# ----------------------------------------------------------------------
# 2. Sentetik 19-nokta gürültülü izdüşüm -> doğru H ve doğru yarı (L / R)
# ----------------------------------------------------------------------
@pytest.mark.parametrize("true_side", ["L", "R"])
def test_rfdetr_calibrator_recovers_homography_and_correct_side_with_noise(true_side):
    frame_size = (1280, 720)
    H_m_to_px = _make_half_pitch_homography_m_to_px(true_side, frame_size=frame_size)
    kps = _project_19_keypoints(H_m_to_px, true_side, noise_sigma_px=2.5, seed=42)
    # 1 aykırı nokta + 2 düşük güvenli (<= 0.50) nokta ekle
    kps[0, :2] += np.array([140.0, -110.0])  # aykırı nokta (RANSAC elemeli)
    kps[2, 2] = 0.50  # tam eşik -> conf > 0.5 kuralı ile dışlanmalı
    kps[3, 2] = 0.20

    cal = RFDETRPitchCalibrator(predictions={10: kps}, line_refine=False)
    frame = np.zeros((frame_size[1], frame_size[0], 3), dtype=np.uint8)
    res = cal.calibrate_frame(frame, frame_idx=10)

    assert res.success is True, res.reason
    assert res.side == true_side
    assert cal.last_side == true_side
    assert res.homography_matrix is not None
    assert res.num_keypoints == 17  # 19 - 2 düşük güvenli
    assert res.num_inliers >= 14

    # Bilinen saha noktalarında metre hatası < 0.5 m olmalı
    test_m = template_world_meters(true_side)[[1, 4, 8, 9, 12, 13, 16]]
    test_px = cv2.perspectiveTransform(test_m.reshape(1, -1, 2), H_m_to_px)[0]
    est_m = cv2.perspectiveTransform(test_px.reshape(1, -1, 2), res.homography_matrix)[0]
    err_m = np.linalg.norm(est_m - test_m, axis=1)
    assert float(np.median(err_m)) < 0.35
    assert float(np.max(err_m)) < 0.75


# ----------------------------------------------------------------------
# 3. Belirsiz durumlar (side_ratio < 2.0 ve 90° dönük açı) reddedilmeli
# ----------------------------------------------------------------------
def test_rfdetr_calibrator_rejects_ambiguous_half_pitch():
    frame_size = (1280, 720)
    frame = np.zeros((frame_size[1], frame_size[0], 3), dtype=np.uint8)

    # A) Yayın yönelimi kapalıyken L ve R 180° simetrik -> aynı hata -> side_ratio=2.0 reddetmeli
    H_m_to_px = _make_half_pitch_homography_m_to_px("L", frame_size=frame_size)
    kps = _project_19_keypoints(H_m_to_px, "L", noise_sigma_px=1.0, seed=5)
    cal_no_orient = RFDETRPitchCalibrator(
        predictions={0: kps},
        line_refine=False,
        require_broadcast_orientation=False,
        side_ratio=2.0,
    )
    res_sym = cal_no_orient.calibrate_frame(frame, frame_idx=0)
    assert res_sym.success is False
    assert res_sym.reason == "ambiguous_half_pitch"
    assert res_sym.homography_matrix is None

    # B) Kale arkası (90° dönük) kamera -> yayın yönelimi her iki yarıyı da reddeder -> belirsiz
    H_rot90 = _make_half_pitch_homography_m_to_px("L", frame_size=frame_size, rotate_90=True)
    kps_90 = _project_19_keypoints(H_rot90, "L", noise_sigma_px=0.5, seed=9)
    cal_orient = RFDETRPitchCalibrator(predictions={0: kps_90}, line_refine=False)
    res_90 = cal_orient.calibrate_frame(frame, frame_idx=0)
    assert res_90.success is False
    assert res_90.reason == "ambiguous_half_pitch"

    # C) MODEL_SIDE_RATIO=2.0 eşiği: ikinci en iyi < 2x en iyi -> ret; >= 2x -> kabul
    cal_ratio = RFDETRPitchCalibrator(predictions={0: kps}, line_refine=False, side_ratio=2.0)
    H_dummy = np.linalg.inv(H_m_to_px)
    m_dummy = template_world_meters("L")

    def _mock_close(pixel_pts, kp_indices, side, frame_shape):
        err = 2.0 if side == "L" else 3.5  # 3.5 < 2.0 * 2.0 -> belirsiz
        return (
            CalibrationResult(
                success=True,
                homography_matrix=H_dummy,
                num_keypoints=len(pixel_pts),
                num_inliers=len(pixel_pts),
                reproj_error_px=err,
                reproj_error_m=0.3,
                reason="ok",
                side=side,
            ),
            m_dummy[kp_indices],
        )

    cal_ratio._estimate_for_side = _mock_close
    res_close = cal_ratio.calibrate_frame(frame, frame_idx=0)
    assert res_close.success is False
    assert res_close.reason == "ambiguous_half_pitch"

    def _mock_clear(pixel_pts, kp_indices, side, frame_shape):
        err = 2.0 if side == "R" else 5.0  # 5.0 >= 2.0 * 2.0 -> R kesin kazanır
        return (
            CalibrationResult(
                success=True,
                homography_matrix=H_dummy,
                num_keypoints=len(pixel_pts),
                num_inliers=len(pixel_pts),
                reproj_error_px=err,
                reproj_error_m=0.3,
                reason="ok",
                side=side,
            ),
            m_dummy[kp_indices],
        )

    cal_ratio._estimate_for_side = _mock_clear
    res_clear = cal_ratio.calibrate_frame(frame, frame_idx=0)
    assert res_clear.success is True
    assert res_clear.side == "R"


# ----------------------------------------------------------------------
# 4. Doğrudaş ve yetersiz noktalar reddedilmeli
# ----------------------------------------------------------------------
def test_rfdetr_calibrator_rejects_collinear_and_insufficient_keypoints():
    frame_size = (1280, 720)
    frame = np.zeros((frame_size[1], frame_size[0], 3), dtype=np.uint8)
    H_m_to_px = _make_half_pitch_homography_m_to_px("L", frame_size=frame_size)

    # Sadece orta çizgi (14..18) + 1 orta yuvarlak noktası (13): genel konumda değil
    kps_col = _project_19_keypoints(H_m_to_px, "L", visible_ids=[13, 14, 15, 16, 17, 18])
    cal = RFDETRPitchCalibrator(predictions={0: kps_col}, line_refine=False)
    res_col = cal.calibrate_frame(frame, frame_idx=0)
    assert res_col.success is False
    assert res_col.reason == "collinear_keypoints"

    # Yalnız 3 nokta conf > 0.5 -> yetersiz
    kps_few = _project_19_keypoints(H_m_to_px, "L", visible_ids=[0, 5, 9])
    cal_few = RFDETRPitchCalibrator(predictions={0: kps_few}, line_refine=False)
    res_few = cal_few.calibrate_frame(frame, frame_idx=0)
    assert res_few.success is False
    assert res_few.reason == "insufficient_keypoints"


# ----------------------------------------------------------------------
# 5. JSON biçimleri, kare eşleme (tam / en yakın), çözünürlük ölçekleme ve eksik dosya
# ----------------------------------------------------------------------
def test_rfdetr_json_formats_frame_lookup_rescaling_and_missing(tmp_path):
    H_1080 = _make_half_pitch_homography_m_to_px("R", frame_size=(1920, 1080))
    kps_0 = _project_19_keypoints(H_1080, "R", noise_sigma_px=1.0, seed=1).tolist()
    kps_5 = _project_19_keypoints(H_1080, "R", noise_sigma_px=1.0, seed=2).tolist()

    # Zarf JSON (1920x1080 kaydedilmiş, 960x540 kare ile okunacak -> otomatik ölçekleme)
    env_path = tmp_path / "env_kps.json"
    env_path.write_text(
        json.dumps({
            "format": "rfdetr_pitch_keypoints_v1",
            "frame_width": 1920,
            "frame_height": 1080,
            "frames": {"0": kps_0, "5": kps_5},
        }),
        encoding="utf-8",
    )
    cal = RFDETRPitchCalibrator(json_path=env_path, max_frame_gap=0, line_refine=False)
    assert cal.is_available is True
    frame_half = np.zeros((540, 960, 3), dtype=np.uint8)

    # Kare 0 -> tam eşleşme ve 960x540'a doğru ölçekleme
    r0 = cal.calibrate_frame(frame_half, frame_idx=0)
    assert r0.success is True and r0.side == "R"
    # Sağ penaltı noktası (94, 34) 960x540 görüntüsünde H_1080 piksellerinin yarısında olmalı
    pen_1080 = cv2.perspectiveTransform(np.array([[[94.0, 34.0]]]), H_1080)[0, 0]
    pen_half = pen_1080 * 0.5
    est_pen = cv2.perspectiveTransform(np.array([[pen_half]]), r0.homography_matrix)[0, 0]
    assert np.linalg.norm(est_pen - np.array([94.0, 34.0])) < 0.4

    # max_frame_gap=0 -> ara kare (2) None / no_keypoints_for_frame döndürmeli
    assert cal.lookup_keypoints(2) is None
    r2 = cal.calibrate_frame(frame_half, frame_idx=2)
    assert r2.success is False and r2.reason == "no_keypoints_for_frame"

    # max_frame_gap=2 -> kare 2 -> 0, kare 3 -> 5, kare 9 -> None
    cal_near = RFDETRPitchCalibrator(json_path=env_path, max_frame_gap=2, line_refine=False)
    assert cal_near.lookup_keypoints(2) is not None
    assert cal_near.lookup_keypoints(3) is not None
    assert cal_near.lookup_keypoints(9) is None

    # Düz JSON + frame_step=5: işlenen kare 1 -> kaynak kare 5
    flat_path = tmp_path / "flat_kps.json"
    flat_path.write_text(json.dumps({"0": kps_0, "5": kps_5}), encoding="utf-8")
    cal_step = RFDETRPitchCalibrator(json_path=flat_path, frame_step=5, line_refine=False)
    assert cal_step.is_available is True
    assert cal_step.lookup_keypoints(1) is not None
    assert cal_step.lookup_keypoints(2) is None

    # Eksik JSON dosyası -> temiz T2 fallback
    cal_missing = RFDETRPitchCalibrator(json_path=tmp_path / "nonexistent.json")
    assert cal_missing.is_available is False
    assert cal_missing.calibrate_frame(frame_half, frame_idx=0).success is False


# ----------------------------------------------------------------------
# 6. Çizgi iyileştirme + HybridPitchCalibrator uyumluluğu
# ----------------------------------------------------------------------
def test_rfdetr_calibrator_line_refinement_and_hybrid_compatibility():
    frame_size = (1280, 720)
    H_m_to_px = _make_half_pitch_homography_m_to_px("L", frame_size=frame_size)
    pitch_frame = _render_pitch_frame(H_m_to_px, frame_size=frame_size)

    # Kaba gürültülü 19 nokta + çizgi iyileştirme
    kps = _project_19_keypoints(H_m_to_px, "L", noise_sigma_px=6.0, seed=12)
    cal = RFDETRPitchCalibrator(
        predictions={0: kps, 5: kps, 10: kps},
        line_refine=True,
    )
    res_ref = cal.calibrate_frame(pitch_frame, frame_idx=0)
    assert res_ref.success is True
    assert res_ref.side == "L"
    assert res_ref.reason in ("ok", "ok_line_refined")

    # HybridPitchCalibrator mevcut arayüzle doğrudan kullanabilmeli
    pt = PerspectiveTransformer(source_points={}, quiet=True)
    mt = CameraMotionTracker()
    hybrid = HybridPitchCalibrator(
        calibrator=cal,
        transformer=pt,
        motion_tracker=mt,
        refresh_interval=5,
        smooth_frames=3,
        profile="broadcast",
    )

    m0 = hybrid.process_frame(0, pitch_frame)
    assert m0 is not None
    assert pt.is_calibrated is True
    assert hybrid.frame_info["source"] == "keypoint_lock"

    # Ara karelerde (1..4) JSON'da kayıt olmasa da flow devam etmeli
    for f_idx in range(1, 5):
        m_f = hybrid.process_frame(f_idx, pitch_frame)
        assert m_f is not None
        assert hybrid.frame_info["source"] == "flow"

    # Kare 5 -> JSON'daki kare 5 ile yenileme
    m5 = hybrid.process_frame(5, pitch_frame)
    assert m5 is not None
    assert hybrid.last_calibration_frame == 5

    # Oyuncu ayak noktası doğru saha koordinatına (sol yarı) düşmeli
    pen_px = cv2.perspectiveTransform(np.array([[[11.0, 34.0]]]), H_m_to_px)[0, 0]
    dets = [{"bbox": [pen_px[0] - 10, pen_px[1] - 40, pen_px[0] + 10, pen_px[1]], "class_name": "player"}]
    pt.add_pitch_coordinates(dets, camera_motion_matrix=m5)
    assert dets[0]["pitch_x"] == pytest.approx(11.0, abs=0.8)
    assert dets[0]["pitch_y"] == pytest.approx(34.0, abs=0.8)
    assert dets[0]["on_pitch"] is True


# ----------------------------------------------------------------------
# 7. Varsayılan yolo_pose davranışı korunur; CLI rfdetr_json kaynağı çalışır
# ----------------------------------------------------------------------
def test_main_cli_default_yolo_pose_unchanged_and_rfdetr_json_works(tmp_path, monkeypatch):
    assert config.PITCH_KEYPOINT_SOURCE == "yolo_pose"

    args_default = main_module.parse_args([])
    assert args_default.pitch_keypoint_source is None
    assert args_default.pitch_keypoints_json is None

    args_rf = main_module.parse_args([
        "--pitch-keypoint-source", "rfdetr_json",
        "--pitch-keypoints-json", "kps.json",
    ])
    assert args_rf.pitch_keypoint_source == "rfdetr_json"
    assert args_rf.pitch_keypoints_json == "kps.json"

    frame_size = (640, 360)
    H_m_to_px = _make_half_pitch_homography_m_to_px("R", frame_size=frame_size)
    frame_img = _render_pitch_frame(H_m_to_px, frame_size=frame_size)
    kps_0 = _project_19_keypoints(H_m_to_px, "R", noise_sigma_px=1.0, seed=3).tolist()

    kps_json = tmp_path / "rfdetr_kps.json"
    kps_json.write_text(
        json.dumps({"frame_width": 640, "frame_height": 360, "frames": {"0": kps_0}}),
        encoding="utf-8",
    )
    dummy_video = tmp_path / "dummy.mp4"
    dummy_video.write_bytes(b"")

    pen_px = cv2.perspectiveTransform(np.array([[[94.0, 34.0]]]), H_m_to_px)[0, 0]
    player_bbox = [float(pen_px[0] - 10), float(pen_px[1] - 40), float(pen_px[0] + 10), float(pen_px[1])]

    class DummyVP:
        def __init__(self, inp, out=None, **kwargs):
            self.fps = 25.0
            self.source_fps = 25.0
            self.has_writer = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read_frames(self):
            for idx in range(3):
                yield idx, frame_img.copy()

    class DummyDetector:
        device = "cpu"
        model_path = str(tmp_path / "det.pt")

        def detect_frame(self, frame):
            return [{"bbox": player_bbox, "class_name": "player", "confidence": 0.9}]

    class DummyPlayerTracker:
        def __init__(self, *a, **k):
            pass

        def update(self, raw, frame):
            return [{"track_id": 1, "bbox": player_bbox, "class_name": "player", "confidence": 0.9}]

    class DummyBallTracker:
        def update(self, raw, frame_shape=None):
            return None

    class DummyTeamClassifier:
        def assign_teams(self, players, frame):
            for p in players:
                p["team"] = "Team A"
            return players

        def get_team_map(self):
            return {1: "Team A"}

    exported = []

    class DummyExporter:
        def __init__(self, *a, **k):
            pass

        def append_frame_data(self, idx, dets):
            exported.append((idx, [dict(d) for d in dets]))

        def postprocess(self, team_map=None):
            return {}

        def export_to_csv(self):
            return None

        def export_to_sql(self):
            return None

        def export_distance_summary(self):
            return None

        def close(self):
            pass

    yolo_calls = []

    class SpyAutoCal:
        is_available = False

        def __init__(self, *a, **k):
            yolo_calls.append("init")

    monkeypatch.setattr(main_module, "VideoProcessor", DummyVP)
    monkeypatch.setattr(main_module, "ObjectDetector", DummyDetector)
    monkeypatch.setattr(config, "TRACKER_CAMERA_COMPENSATION", False)  # taklit takipçide apply_camera_motion yok
    monkeypatch.setattr(config, "TEAM_CLASSIFIER_FINAL_RECLUSTER", False)  # taklit sınıflandırıcıda recluster_teams yok
    monkeypatch.setattr(main_module, "PlayerTracker", DummyPlayerTracker)
    monkeypatch.setattr(main_module, "BallTracker", DummyBallTracker)
    monkeypatch.setattr(main_module, "TeamClassifier", DummyTeamClassifier)
    monkeypatch.setattr(main_module, "DataExporter", DummyExporter)
    monkeypatch.setattr(main_module, "AutoPitchCalibrator", SpyAutoCal)
    monkeypatch.setattr(config, "SOURCE_CALIBRATION_POINTS", {})
    monkeypatch.setattr(config, "PITCH_KEYPOINT_SOURCE", "yolo_pose")

    # A) Varsayılan (yolo_pose): AutoPitchCalibrator çağrılmalı, davranış değişmemeli
    exported.clear()
    yolo_calls.clear()
    monkeypatch.setattr(
        sys, "argv",
        ["main.py", "--input", str(dummy_video), "--no-video", "--no-analytics", "--no-ml",
         "--export-dir", str(tmp_path / "out_yolo")],
    )
    main_module.main()
    assert yolo_calls == ["init"]
    assert exported[0][1][0]["pitch_x"] is None

    # B) rfdetr_json: AutoPitchCalibrator çağrılmamalı, pitch_x/pitch_y otomatik dolmalı
    exported.clear()
    yolo_calls.clear()
    out_rf = tmp_path / "out_rf"
    monkeypatch.setattr(
        sys, "argv",
        ["main.py", "--input", str(dummy_video), "--no-video", "--no-analytics", "--no-ml",
         "--pitch-keypoint-source", "rfdetr_json",
         "--pitch-keypoints-json", str(kps_json),
         "--export-dir", str(out_rf)],
    )
    main_module.main()
    assert yolo_calls == []
    assert exported[0][1][0]["pitch_x"] == pytest.approx(94.0, abs=1.0)
    assert exported[0][1][0]["pitch_y"] == pytest.approx(34.0, abs=1.0)
    manifest = json.loads((out_rf / config.EXPORT_MODEL_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert manifest["extra"]["pitch_keypoint_source"] == "rfdetr_json"


# ----------------------------------------------------------------------
# 8. ultralytics olmadan içe aktarılabilirlik testi
# ----------------------------------------------------------------------
def test_rfdetr_calibrator_importable_without_ultralytics():
    repo_root = str(Path(__file__).resolve().parent.parent)
    code = (
        "import sys; "
        "sys.modules['ultralytics'] = None; "
        "sys.modules['torch'] = None; "
        "sys.modules['jwt'] = None; "
        f"sys.path.insert(0, {repo_root!r}); "
        "from modules.rfdetr_pitch_calibrator import RFDETRPitchCalibrator, half_pitch_to_world; "
        "from modules.pitch_calibrator import HybridPitchCalibrator, CalibrationResult; "
        "assert half_pitch_to_world(8, 'L') == (11.0, 34.0); "
        "assert half_pitch_to_world(8, 'R') == (94.0, 34.0); "
        "print('IMPORT_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    assert "IMPORT_OK" in proc.stdout


# ----------------------------------------------------------------------
# 9. utils/pitch_keypoints_rfdetr.py: SHA-256 doğrulama + video -> JSON döngüsü
# ----------------------------------------------------------------------
def test_pitch_keypoints_rfdetr_weights_validation_and_extraction(tmp_path, monkeypatch):
    # Ağırlık ve SHA-256 kontrolleri
    weight_file = tmp_path / "checkpoint_best_total.pth"
    weight_bytes = b"synthetic-rfdetr-checkpoint-bytes"
    weight_file.write_bytes(weight_bytes)
    good_sha = hashlib.sha256(weight_bytes).hexdigest()

    monkeypatch.delenv("FOOTBALL_RFDETR_PITCH_MODEL_SHA256", raising=False)
    monkeypatch.setattr(config, "SECURITY_RFDETR_PITCH_MODEL_SHA256", None)

    resolved, sha = kp_extractor.validate_rfdetr_weights(weight_file)
    assert resolved == weight_file.resolve()
    assert sha == good_sha

    resolved2, _ = kp_extractor.validate_rfdetr_weights(weight_file, expected_sha256=good_sha)
    assert resolved2 == weight_file.resolve()

    with pytest.raises(ValueError, match="SHA-256"):
        kp_extractor.validate_rfdetr_weights(weight_file, expected_sha256="0" * 64)
    with pytest.raises(ValueError):
        kp_extractor.validate_rfdetr_weights("")
    with pytest.raises(ValueError):
        kp_extractor.validate_rfdetr_weights(tmp_path / ".." / "checkpoint_best_total.pth")
    with pytest.raises(ValueError):
        kp_extractor.validate_rfdetr_weights(tmp_path / "bad.pkl")
    with pytest.raises(FileNotFoundError):
        kp_extractor.validate_rfdetr_weights(tmp_path / "missing.pth")

    # Küçük sentetik MP4 oluştur ve step=5 ile JSON çıkar -> RFDETRPitchCalibrator okusun
    video_path = tmp_path / "sample.mp4"
    w, h = 640, 360
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, 25.0, (w, h))
    H_m_to_px = _make_half_pitch_homography_m_to_px("L", frame_size=(w, h))
    frame_img = _render_pitch_frame(H_m_to_px, frame_size=(w, h))
    for _ in range(12):
        writer.write(frame_img)
    writer.release()

    kps_true = _project_19_keypoints(H_m_to_px, "L", noise_sigma_px=0.8, seed=11)

    class FakeRFDETR:
        def predict(self, pil_img, threshold=0.0):
            return SimpleNamespace(
                xy=np.asarray([kps_true[:, :2]], dtype=np.float64),
                keypoint_confidence=np.asarray([kps_true[:, 2]], dtype=np.float64),
                detection_confidence=np.asarray([0.92], dtype=np.float64),
            )

    out_json = tmp_path / "extracted_kps.json"
    payload = kp_extractor.extract_video_keypoints(
        video_path=video_path,
        output_path=out_json,
        weights_path=weight_file,
        expected_sha256=good_sha,
        step=5,
        device="cpu",
        model=FakeRFDETR(),
    )
    assert payload["step"] == 5
    assert payload["sampled_frames"] == 3  # 0, 5, 10
    assert sorted(payload["frames"].keys(), key=int) == ["0", "5", "10"]
    assert payload["model_sha256"] == good_sha
    assert out_json.is_file()

    # Üretilen JSON doğrudan RFDETRPitchCalibrator tarafından kullanılabilmeli
    cal = RFDETRPitchCalibrator(json_path=out_json, line_refine=False)
    assert cal.is_available is True
    res0 = cal.calibrate_frame(frame_img, frame_idx=0)
    assert res0.success is True and res0.side == "L"
    assert cal.calibrate_frame(frame_img, frame_idx=3).success is False
    res10 = cal.calibrate_frame(frame_img, frame_idx=10)
    assert res10.success is True and res10.side == "L"
