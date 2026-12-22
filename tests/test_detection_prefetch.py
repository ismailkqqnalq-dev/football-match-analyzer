"""Tespitin takip/kalibrasyondan önde yürümesi (iter_frame_detections) testleri."""

import threading

import numpy as np
import pytest

from modules.detector import iter_frame_detections


class _FakeDetector:
    def __init__(self, fail_on=None):
        self.calls = []
        self.threads = set()
        self.fail_on = fail_on

    def _one(self, frame):
        value = int(frame[0])
        if value == self.fail_on:
            raise RuntimeError("tespit hatası")
        return [{"value": value}]

    def detect_batch(self, frames):
        self.threads.add(threading.current_thread().name)
        self.calls.append(len(frames))
        return [self._one(f) for f in frames]

    def detect_frame(self, frame):
        self.threads.add(threading.current_thread().name)
        self.calls.append(1)
        return self._one(frame)


def _frames(n):
    return ((i, np.array([i])) for i in range(n))


@pytest.mark.parametrize("batch_size,count,max_frames", [(8, 20, None), (8, 17, None), (1, 5, None), (4, 30, 10), (8, 0, None)])
@pytest.mark.parametrize("prefetch", [1, 3])
def test_prefetch_matches_serial(batch_size, count, max_frames, prefetch):
    outputs, calls = [], []
    for value in (0, prefetch):
        det = _FakeDetector()
        rows = iter_frame_detections(_frames(count), det, batch_size, max_frames, value)
        outputs.append([(i, int(f[0]), d) for i, f, d in rows])
        calls.append(det.calls)
    assert outputs[0] == outputs[1]
    assert calls[0] == calls[1]
    expected = count if max_frames is None else min(count, max_frames)
    assert [row[0] for row in outputs[1]] == list(range(expected))


def test_prefetch_detects_in_worker_thread_and_stays_bounded():
    det = _FakeDetector()
    read = []

    def _tracked():
        for item in _frames(100):
            read.append(item[0])
            yield item

    gen = iter_frame_detections(_tracked(), det, 4, prefetch_batches=1)
    next(gen)
    assert len(read) == 8  # işlenen batch + önden giden tek batch
    gen.close()
    assert all(name.startswith("detect-prefetch") for name in det.threads)
    assert not [t for t in threading.enumerate() if t.name.startswith("detect-prefetch")]


def test_prefetch_propagates_detector_error_after_earlier_frames():
    seen = []
    with pytest.raises(RuntimeError, match="tespit hatası"):
        for idx, _, _ in iter_frame_detections(_frames(20), _FakeDetector(fail_on=9), 4, prefetch_batches=1):
            seen.append(idx)
    assert seen == list(range(8))
