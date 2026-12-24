"""Aşamayı ayrı iş parçacığında öne alan iter_stage_ahead testleri."""

import threading
import time

import pytest

from modules.stage_ahead import iter_stage_ahead


def test_order_and_values_match_serial():
    rows = list(iter_stage_ahead(range(50), lambda x: x * 2, 3))
    assert rows == [(i, i * 2) for i in range(50)]


def test_stage_runs_in_worker_thread_and_stays_bounded():
    done, threads = [], set()

    def stage(x):
        done.append(x)
        threads.add(threading.current_thread().name)
        return x

    it = iter_stage_ahead(range(100), stage, 2)
    next(it)
    time.sleep(0.3)
    assert len(done) <= 1 + 2 + 2  # tüketilen + kuyruk + işlenmekte olan
    it.close()
    assert threads == {"stage-ahead"}


def test_stage_error_propagates_after_earlier_items():
    def stage(x):
        if x == 3:
            raise RuntimeError("aşama hatası")
        return x

    got = []
    with pytest.raises(RuntimeError, match="aşama hatası"):
        for item, _ in iter_stage_ahead(range(10), stage, 2):
            got.append(item)
    assert got == [0, 1, 2]


def test_source_error_propagates():
    def src():
        yield 0
        raise ValueError("kaynak hatası")

    with pytest.raises(ValueError, match="kaynak hatası"):
        list(iter_stage_ahead(src(), lambda x: x, 2))


def test_early_close_stops_thread_and_closes_source():
    closed = []

    def src():
        try:
            for i in range(10_000):
                yield i
        finally:
            closed.append(True)

    before = threading.active_count()
    it = iter_stage_ahead(src(), lambda x: x, 2)
    next(it)
    it.close()
    assert closed == [True]
    assert threading.active_count() == before


def test_max_frames_style_truncated_source():
    rows = list(iter_stage_ahead(iter(range(5)), lambda x: -x, 4))
    assert [r for _, r in rows] == [0, -1, -2, -3, -4]
