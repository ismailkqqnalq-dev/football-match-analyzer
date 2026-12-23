"""Ultralytics NMS süre sınırı, parti (batch) hâlinde tespitte kare düşürmemeli."""

import time
from types import SimpleNamespace

import numpy as np
import torch
from ultralytics.models.yolo.detect.predict import DetectionPredictor
from ultralytics.utils import ops

import modules.detector  # noqa: F401  (içe aktarmak korumayı kurar)


def _predictions(n_images: int, seed: int = 0) -> torch.Tensor:
    """Ham YOLO çıktısı biçiminde (parti, 4+2 sınıf, 200 aday) rastgele tahmin."""
    g = torch.Generator().manual_seed(seed)
    pred = torch.rand(n_images, 6, 200, generator=g)
    pred[:, :4] *= 600
    return pred


def test_slow_nms_does_not_drop_frames(monkeypatch):
    expected = ops.non_max_suppression(_predictions(4), conf_thres=0.02)
    clock = iter(range(0, 10**9, 1000))  # her time.time() çağrısı 1000 sn ilerler; gerçek yük yok
    monkeypatch.setattr(ops, "time", SimpleNamespace(time=lambda: next(clock)))
    got = ops.non_max_suppression(_predictions(4), conf_thres=0.02)

    assert len(got) == 4
    for e, o in zip(expected, got):
        assert len(o) > 0
        assert torch.equal(e, o)


def test_output_matches_library_nms():
    original = getattr(ops.non_max_suppression, "__wrapped__", ops.non_max_suppression)
    kwargs = dict(conf_thres=0.02, iou_thres=0.45, classes=[0, 1], max_det=50)
    for seed in range(5):
        expected = original(_predictions(8, seed), **kwargs)
        got = ops.non_max_suppression(_predictions(8, seed), **kwargs)
        assert len(expected) == len(got) == 8
        assert all(torch.equal(e, o) for e, o in zip(expected, got))
    # model çıktısı (tahmin, yardımcı) ikilisi olarak da gelebilir
    pair = ops.non_max_suppression((_predictions(2), None), conf_thres=0.02)
    assert all(torch.equal(e, o) for e, o in zip(original(_predictions(2), conf_thres=0.02), pair))


def test_predictor_path_keeps_all_frames(monkeypatch):
    """`predict` yolunun korumadan geçtiğini sınar: Ultralytics NMS'i başka yere taşırsa burası kırılır."""
    args = SimpleNamespace(conf=0.02, iou=0.45, agnostic_nms=False, max_det=300, classes=None)
    predictor = SimpleNamespace(args=args, model=SimpleNamespace(names={0: "a", 1: "b"}), batch=[["kare"] * 4])
    frames = [np.zeros((640, 640, 3), dtype=np.uint8)] * 4
    clock = iter(range(0, 10**9, 1000))
    monkeypatch.setattr(time, "time", lambda: next(clock))  # NMS hangi modüle taşınırsa taşınsın geçerli

    results = DetectionPredictor.postprocess(predictor, _predictions(4), torch.zeros(4, 3, 640, 640), frames)

    assert [len(r.boxes) > 0 for r in results] == [True] * 4
