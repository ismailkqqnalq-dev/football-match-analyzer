"""Kuyruklu (iş parçacıklı) video okuyucu sözleşme testleri."""

import os
import sys
import threading
import time

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import config
from modules.video_processor import VideoProcessor


def _make_video(path, n=23):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (64, 48))
    for i in range(n):
        w.write(np.full((48, 64, 3), i * 10 % 255, np.uint8))
    w.release()
    return str(path)


def _collect(path, queue_size, step=1):
    config.VIDEO_PREFETCH_QUEUE_SIZE = queue_size
    with VideoProcessor(path, frame_step=step) as vp:
        return [(i, int(f.mean())) for i, f in vp.read_frames()]


@pytest.fixture
def video(tmp_path):
    old = config.VIDEO_PREFETCH_QUEUE_SIZE
    yield _make_video(tmp_path / "v.mp4")
    config.VIDEO_PREFETCH_QUEUE_SIZE = old


@pytest.mark.parametrize("step", [1, 3])
def test_kuyruklu_okuma_senkronla_ayni(video, step):
    assert _collect(video, 4, step) == _collect(video, 0, step)


def test_video_sonu_ve_indeksler_ardisik(video):
    out = _collect(video, 2)
    assert [i for i, _ in out] == list(range(len(out)))
    assert len(out) >= 20


def test_erken_birakinca_is_parcacigi_kapanir(video):
    config.VIDEO_PREFETCH_QUEUE_SIZE = 2
    with VideoProcessor(video) as vp:
        gen = vp.read_frames()
        next(gen)
        gen.close()
        assert not vp._prefetch_thread.is_alive()


def test_okuyucu_hatasi_tuketiciye_aktarilir(video):
    config.VIDEO_PREFETCH_QUEUE_SIZE = 2
    with VideoProcessor(video) as vp:
        real = vp.cap
        calls = {"n": 0}

        class BadCap:
            def read(self):
                calls["n"] += 1
                if calls["n"] > 3:
                    raise RuntimeError("okuma patladi")
                return real.read()

            def __getattr__(self, name):
                return getattr(real, name)

        vp.cap = BadCap()
        with pytest.raises(RuntimeError, match="okuma patladi"):
            list(vp.read_frames())
        assert not vp._prefetch_thread.is_alive()


def test_release_calisan_is_parcacigini_durdurur(video):
    config.VIDEO_PREFETCH_QUEUE_SIZE = 1
    vp = VideoProcessor(video)
    gen = vp.read_frames()
    next(gen)
    vp.release()
    assert not vp._prefetch_thread.is_alive()
    gen.close()
