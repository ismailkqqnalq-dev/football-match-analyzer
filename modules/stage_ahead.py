"""
stage_ahead.py
--------------
Bir aşamayı (ör. kalibrasyon/kamera hareketi) ayrı bir iş parçacığında, tüketicinin
en fazla `depth` öğe önünde yürütür. Sıra korunur; hata tüketiciye aktarılır;
tüketici erken bırakırsa iş parçacığı temiz kapanır.
"""

import queue
import threading
from typing import Any, Callable, Iterable, Iterator, Tuple

_DONE = object()


def iter_stage_ahead(
    source: Iterable[Any], stage: Callable[[Any], Any], depth: int
) -> Iterator[Tuple[Any, Any]]:
    """source öğelerini sırayla (öğe, stage(öğe)) olarak verir; stage ayrı iş parçacığında koşar."""
    out: "queue.Queue" = queue.Queue(maxsize=max(1, int(depth)))
    stop = threading.Event()

    def _put(entry) -> bool:
        while not stop.is_set():
            try:
                out.put(entry, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _work() -> None:
        it = iter(source)
        try:
            for item in it:
                if not _put((item, stage(item), None)):
                    return
            _put((None, None, _DONE))
        except BaseException as exc:  # noqa: BLE001 - tüketiciye aktarılır
            _put((None, None, exc))
        finally:
            close = getattr(it, "close", None)
            if close is not None:
                close()

    worker = threading.Thread(target=_work, name="stage-ahead", daemon=True)
    worker.start()
    try:
        while True:
            item, result, err = out.get()
            if err is _DONE:
                return
            if err is not None:
                raise err
            yield item, result
    finally:
        stop.set()
        worker.join()
