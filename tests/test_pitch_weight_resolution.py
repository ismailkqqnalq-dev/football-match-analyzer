"""Saha modeli, ağırlık dosyasında yazan giriş boyutuyla yüklenmeli."""
import sys
from types import SimpleNamespace

import pytest
import torch

from utils import pitch_keypoints_rfdetr as pk


@pytest.mark.parametrize("checkpoint, expected", [
    ({"model": {}, "model_config": {"resolution": 768}}, {"resolution": 768}),
    ({"model": {}, "model_config": {"resolution": 576}}, {"resolution": 576}),
    ({"model": {}}, {}),
])
def test_model_is_built_at_checkpoint_resolution(tmp_path, monkeypatch, checkpoint, expected):
    weights = tmp_path / "w.pth"
    torch.save(checkpoint, weights)
    seen = {}
    monkeypatch.setitem(sys.modules, "rfdetr", SimpleNamespace(RFDETRKeypointPreview=lambda **kw: seen.update(kw)))

    pk.load_rfdetr_keypoint_model(weights)

    assert {k: v for k, v in seen.items() if k == "resolution"} == expected
