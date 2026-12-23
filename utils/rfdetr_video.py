"""
utils/rfdetr_video.py
---------------------
RF-DETR ön geçiş betiklerinin ortak video okuyucusu: kareleri ayrı iş parçacığında çözer, ilerlemeyi yazar.
"""

from queue import Full, Queue
import threading
import time

import cv2

PROGRESS_SEC = 30.0
_QUEUE_SIZE = 4


class SampledFrames:
    """Videonun her `step` karesinden birini (kare_no, BGR kare) olarak sırayla verir.

    Çözme ayrı iş parçacığında, tüketicinin en çok `_QUEUE_SIZE` kare önünde yürür. Döngü bitince
    `total_frames` ve `sampled` dolu olur.
    """

    def __init__(self, video, step, max_frames=None, label=""):
        self._cap = cv2.VideoCapture(str(video))
        if not self._cap.isOpened():
            raise OSError(f"Video açılamadı: {video}")
        self.fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self._expected = min(count, max_frames) if max_frames else count
        self._step, self._max_frames, self._label = step, max_frames, label
        self._queue, self._stop = Queue(maxsize=_QUEUE_SIZE), threading.Event()
        self.total_frames = self.sampled = 0

    def _put(self, item):
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.2)
                return
            except Full:
                continue

    def _decode(self):
        end = None
        try:
            idx = 0
            while (self._max_frames is None or idx < self._max_frames) and not self._stop.is_set():
                if not self._cap.grab():
                    break
                if idx % self._step == 0:
                    ok, frame = self._cap.retrieve()
                    if not ok or frame is None:
                        break
                    self._put((idx, frame))
                idx += 1
            self.total_frames = idx
        except Exception as exc:  # hata tüketiciye taşınır, yoksa döngü sonsuza dek bekler
            end = exc
        self._put(end)

    def __iter__(self):
        thread = threading.Thread(target=self._decode, daemon=True)
        thread.start()
        start = last = time.time()
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    return
                if isinstance(item, Exception):
                    raise item
                self.sampled += 1
                yield item
                now = time.time()
                if now - last >= PROGRESS_SEC and self._expected:
                    last, done = now, min(1.0, (item[0] + 1) / self._expected)
                    left = (now - start) * (1.0 - done) / done
                    print(f"[{self._label}] %{100 * done:.0f} | kalan yaklaşık {left / 60:.0f} dk", flush=True)
        finally:
            self._stop.set()
            thread.join()
            self._cap.release()
