"""Açıklamalı video: BALL_PATH açıkken çizilen top, nihai seçilmiş yolla aynı olmalı (sentetik, GPU yok)."""
import os
import sys

import cv2
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main as main_module
from config import config

W, H, FPS = 160, 120, 25.0
OLD_BALL = (15, 100)  # eski (yanlış) takipçinin topu: sabit köşe


def _path_center(i):
    return 40 + 4 * i, 60  # doğru top: soldan sağa gider


class _Dets(list):
    ball_candidates = ()


class _Detector:
    device = "cpu"
    wants_ball_hires = False
    _n = 0

    def enable_ball_candidates(self, *a, **k):
        pass

    def detect_frame(self, frame):
        i = self._n  # batch-size 1: çağrı sırası = işlenen kare indeksi
        self._n += 1
        cx, cy = _path_center(i)
        d = _Dets([{"bbox": [60.0, 20.0, 80.0, 50.0], "confidence": 0.9, "class_name": "player"}])
        d.ball_candidates = [
            {"bbox": [cx - 5.0, cy - 5.0, cx + 5.0, cy + 5.0], "confidence": 0.9},
            {"bbox": [OLD_BALL[0] - 5.0, OLD_BALL[1] - 5.0, OLD_BALL[0] + 5.0, OLD_BALL[1] + 5.0], "confidence": 0.4},
        ]
        return d

    def detect_batch(self, frames):
        return [self.detect_frame(f) for f in frames]


class _PlayerTracker:
    def __init__(self, *a, **k):
        pass

    def update(self, raw, frame):
        return [{"track_id": 1, "bbox": [60, 20, 80, 50], "class_name": "player", "confidence": 0.9}]


class _OldBallTracker:
    def update(self, raw, frame_shape=None):
        x, y = OLD_BALL
        return {"track_id": "ball", "bbox": [x - 5, y - 5, x + 5, y + 5], "class_name": "ball",
                "confidence": 0.9, "is_predicted": False}


class _Team:
    def assign_teams(self, players, frame):
        for p in players:
            p["team"] = "Team A"
        return players

    def get_team_map(self):
        return {1: "Team A"}


class _Flow:
    scene_cut_detected = False

    def update(self, frame, dets=None):
        return None


def _make_video(path, n):
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(n):
        f = np.full((H, W, 3), 60, np.uint8)
        wr.write(f)
    wr.release()


def _run(monkeypatch, tmp_path, n=24, extra=()):
    monkeypatch.setattr(main_module, "ObjectDetector", _Detector)
    monkeypatch.setattr(config, "TRACKER_CAMERA_COMPENSATION", False)  # taklit takipçide apply_camera_motion yok
    monkeypatch.setattr(config, "TEAM_CLASSIFIER_FINAL_RECLUSTER", False)  # taklit sınıflandırıcıda recluster_teams yok
    monkeypatch.setattr(main_module, "PlayerTracker", _PlayerTracker)
    monkeypatch.setattr(main_module, "BallTracker", _OldBallTracker)
    monkeypatch.setattr(main_module, "TeamClassifier", _Team)
    monkeypatch.setattr(main_module, "CameraMotionTracker", _Flow)
    monkeypatch.setattr(config, "SOURCE_CALIBRATION_POINTS", {})
    monkeypatch.setattr(config, "VIDEO_PREFETCH_QUEUE_SIZE", 0)
    monkeypatch.setattr(config, "BALL_PATH_ENABLED", True)
    video = tmp_path / "in.mp4"
    _make_video(video, n)
    out = tmp_path / "out.mp4"
    exp = tmp_path / "exp"
    monkeypatch.setattr(sys, "argv", [
        "main.py", "--input", str(video), "--output", str(out), "--export-dir", str(exp),
        "--no-analytics", "--no-ml", "--no-sql", "--no-auto-calibrate", "--batch-size", "1", *extra])
    main_module.main()
    return video, out, exp


def _read(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    meta = (cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    cap.release()
    return frames, meta


def _orange(frame, cx, cy, r=10):
    """(cx,cy) çevresindeki top rengi (turuncu) piksel sayısı."""
    x0, y0 = max(0, int(cx) - r), max(0, int(cy) - r)
    win = frame[y0:int(cy) + r, x0:int(cx) + r].astype(int)
    b, g, rr = win[..., 0], win[..., 1], win[..., 2]
    return int(((rr > 200) & (g > 110) & (g < 220) & (b < 90)).sum())


def test_video_topu_nihai_yolla_ayni(monkeypatch, tmp_path):
    _, out, exp = _run(monkeypatch, tmp_path)
    frames, _ = _read(out)
    df = pd.read_csv(exp / config.EXPORT_CSV_FILENAME)
    ball = df[df["class_name"] == "ball"].set_index("frame_idx")
    assert len(ball) >= 20
    checked = 0
    for i, fr in enumerate(frames):
        if i not in ball.index:
            continue
        row = ball.loc[i]
        cx, cy = (row.bbox_x1 + row.bbox_x2) / 2, (row.bbox_y1 + row.bbox_y2) / 2
        assert abs(cx - _path_center(i)[0]) < 1.5  # CSV doğru yolu taşıyor
        assert _orange(fr, cx, cy) > 15, f"kare {i}: top nihai yol konumunda çizilmemiş"
        assert _orange(fr, *OLD_BALL, r=4) == 0, f"kare {i}: eski yanlış top hâlâ çiziliyor"
        checked += 1
    assert checked >= 20


def test_video_kare_sayisi_fps_boyut_ayni(monkeypatch, tmp_path):
    video, out, _ = _run(monkeypatch, tmp_path, n=24)
    frames, (fps, _) = _read(out)
    assert len(frames) == 24
    assert abs(fps - FPS) < 0.5
    assert frames[0].shape == (H, W, 3)


def test_video_frame_step_ile_uyumlu(monkeypatch, tmp_path):
    _, out, exp = _run(monkeypatch, tmp_path, n=24, extra=("--frame-step", "2"))
    frames, (fps, _) = _read(out)
    assert len(frames) == 12
    assert abs(fps - FPS / 2) < 0.5


def test_ball_path_kapaliyken_eski_davranis(monkeypatch, tmp_path):
    _, out, _ = _run(monkeypatch, tmp_path, extra=("--no-ball-path",))
    frames, _ = _read(out)
    assert len(frames) == 24
    assert all(_orange(fr, *OLD_BALL, r=6) > 10 for fr in frames[2:])  # eski izleyici topu çizilir
    assert all(_orange(fr, *_path_center(i), r=3) == 0 for i, fr in enumerate(frames) if i > 4)
