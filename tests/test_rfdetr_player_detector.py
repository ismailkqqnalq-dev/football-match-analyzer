"""RF-DETR oyuncu dedektörü testleri (sahte YOLO ve sahte rfdetr; ağırlık/GPU gerekmez)."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import main as main_module
from config import config
from modules import detector as dm
from modules.tracker import PlayerTracker

FRAME = np.zeros((400, 400, 3), np.uint8)
# YOLO: top 0,9 / düşük güvenli top adayı 0,1 / kaleci / hakem / RF-DETR'nin görmediği oyuncu
YOLO_BOXES = [[10, 10, 20, 20], [300, 10, 310, 20], [50, 50, 70, 100], [100, 50, 120, 100], [350, 300, 370, 350]]
# RF-DETR: kaleciyle ve hakemle örtüşen kutular + YOLO'nun kaçırdığı oyuncu
RF_BOXES = [[51, 51, 71, 101], [101, 51, 121, 101], [200, 200, 220, 250]]


class _FakeYOLO:
    names = dict(config.TARGET_CLASS_IDS)

    def __init__(self, path):
        pass

    def predict(self, source, **kw):
        n = len(source) if isinstance(source, list) else 1
        boxes = SimpleNamespace(
            xyxy=np.array(YOLO_BOXES, float), cls=np.array([0, 0, 1, 3, 2]), conf=np.array([0.9, 0.1, 0.8, 0.8, 0.8])
        )
        boxes_cls = type("B", (), {"__len__": lambda s: 5, **vars(boxes)})
        return [SimpleNamespace(boxes=boxes_cls()) for _ in range(n)]


class _FakeRFDETR:
    boxes = RF_BOXES

    def __init__(self, **kw):
        self.init_kwargs, self.batches, self.max_batch = kw, [], 99

    def inference(self, compile, dtype):
        self.dtype = dtype
        return self

    def predict(self, images, threshold, include_source_image):
        if len(images) > self.max_batch:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        self.batches.append(len(images))
        self.threshold, self.first_pixel = threshold, images[0][0, 0].tolist()
        xyxy = np.array(self.boxes, np.float32).reshape(-1, 4)
        return [SimpleNamespace(xyxy=xyxy, confidence=np.full(len(xyxy), 0.75, np.float32)) for _ in images]


@pytest.fixture
def weights(tmp_path):
    path = tmp_path / "oyuncu.pth"
    path.write_bytes(b"sahte")
    return str(path)


@pytest.fixture
def det(monkeypatch, weights):
    monkeypatch.setattr(dm, "YOLO", _FakeYOLO)
    monkeypatch.setitem(sys.modules, "rfdetr", SimpleNamespace(RFDETRSmall=_FakeRFDETR))
    return dm.RFDETRPlayerDetector(weights, 0.6, model_path="dummy.pt", device="cpu")


def test_insan_kutulari_rfdetrden_sinif_yolodan_gelir(det):
    out = det.detect_frame(FRAME)
    humans = {tuple(d["bbox"]): d for d in out if d["class_name"] != "ball"}
    assert [humans[tuple(map(float, b))]["class_name"] for b in RF_BOXES] == ["goalkeeper", "referee", "player"]
    assert [humans[tuple(map(float, b))]["class_inferred"] for b in RF_BOXES] == [False, False, True]
    assert len(humans) == 3 and all(d["confidence"] == 0.75 for d in humans.values())
    assert det.player_model.threshold == 0.6 and det.player_model.dtype is torch.float32
    assert det.player_model.init_kwargs["resolution"] == 960


def test_top_ve_adaylari_yolodan_aynen_gelir(det):
    det.enable_ball_candidates(0.02, 8)
    ref = dm.ObjectDetector.detect_frame(det, FRAME)
    out = det.detect_frame(FRAME)
    assert out.ball_candidates == ref.ball_candidates and len(out.ball_candidates) == 2
    assert [d for d in out if d["class_name"] == "ball"] == [d for d in ref if d["class_name"] == "ball"]


def test_toplu_onden_okuma_ve_bgr_rgb(det):
    frame = FRAME.copy()
    frame[..., 0] = 7  # BGR'de mavi -> RGB'de son kanal
    rows = list(dm.iter_frame_detections(((i, frame) for i in range(5)), det, 2, prefetch_batches=1))
    assert [r[0] for r in rows] == list(range(5))
    assert det.player_model.batches == [2, 2, 1]
    assert det.player_model.first_pixel == [0, 0, 7]


def test_bellek_yetmezse_toplu_cikarim_bolunur(det):
    det.player_model.max_batch = 2
    assert len(det.detect_batch([FRAME] * 5)) == 5
    assert max(det.player_model.batches) == 2 and sum(det.player_model.batches) == 5
    det.player_model.max_batch = 0
    with pytest.raises(torch.cuda.OutOfMemoryError):
        det.detect_frame(FRAME)


def test_rfdetr_bos_donerse_yalniz_top_kalir(det, monkeypatch):
    monkeypatch.setattr(_FakeRFDETR, "boxes", [])
    assert {d["class_name"] for d in det.detect_frame(FRAME)} == {"ball"}


def test_takip_yolo_gormedigi_karelerde_hakem_sinifini_korur():
    tracker = PlayerTracker(tracker_type="bytetrack", n_init=1)
    det = {"bbox": [100, 50, 120, 100], "class_name": "referee", "confidence": 0.8, "class_inferred": False}
    tracker.update([det])
    inferred = {**det, "class_name": "player", "class_inferred": True}
    assert tracker.update([inferred])[0]["class_name"] == "referee"
    # İşaretsiz (yalnız YOLO) tespitte eski davranış: sınıf her karede güncellenir
    assert tracker.update([{k: v for k, v in inferred.items() if k != "class_inferred"}])[0]["class_name"] == "player"


def test_agirlik_veya_paket_yoksa_turkce_hata(monkeypatch, tmp_path, weights):
    with pytest.raises(FileNotFoundError, match="ağırlığı bulunamadı"):
        dm.RFDETRPlayerDetector(str(tmp_path / "yok.pth"))
    monkeypatch.setitem(sys.modules, "rfdetr", None)  # import rfdetr -> ImportError
    with pytest.raises(ImportError, match="pip install rfdetr"):
        dm.RFDETRPlayerDetector(weights)


def test_cli_varsayilan_yolo_ve_eksik_agirlikta_temiz_cikis(monkeypatch, tmp_path, capsys):
    assert main_module.parse_args([]).player_detector == "yolo"
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    monkeypatch.setattr(config, "RFDETR_PLAYER_MODEL_PATH", str(tmp_path / "yok.pth"))
    monkeypatch.setattr(
        sys, "argv", ["main.py", "--input", str(video), "--export-dir", str(tmp_path), "--player-detector", "rfdetr"]
    )
    with pytest.raises(SystemExit) as exc:
        main_module.main()
    assert exc.value.code == 1 and "ağırlığı bulunamadı" in capsys.readouterr().err


def _pitch_frame(grass=(60, 160, 60)):
    """Üstü kırmızı pist (0-119), altı çim (120-399) olan kare; ortasında beyaz orta saha çizgisi."""
    frame = np.full((400, 400, 3), grass, np.uint8)
    frame[:120] = (60, 60, 170)
    frame[120:, 198:202] = 255
    return frame


# Pistteki kişi, sahadaki dört oyuncu, ayağı kare altında kesik kişi
_PITCH_BOXES = np.array(
    [[50, 60, 70, 105], [90, 150, 110, 200], [250, 150, 270, 200], [30, 250, 60, 320], [0, 90, 20, 135], [300, 340, 340, 400]],
    float,
)


def test_saha_disi_eleme_yalniz_cim_disindakini_isaretler():
    assert dm.off_pitch_mask(_pitch_frame(), _PITCH_BOXES).tolist() == [True] + [False] * 5
    assert dm.off_pitch_mask(_pitch_frame(), np.zeros((0, 4))).tolist() == []


def test_saha_disi_eleme_kuskuda_kimseyi_elemez():
    pale, no_grass = _pitch_frame((100, 112, 100)), np.zeros((400, 400, 3), np.uint8)
    many_off = np.vstack([_PITCH_BOXES, _PITCH_BOXES[[0, 0, 0]]])  # 4/9 kişi dışarıda: maske şüpheli
    assert not dm.off_pitch_mask(pale, _PITCH_BOXES).any()
    assert not dm.off_pitch_mask(no_grass, _PITCH_BOXES).any()
    assert not dm.off_pitch_mask(_pitch_frame(), many_off).any()


def test_saha_disi_eleme_varsayilan_kapali_acilinca_kutuyu_atar(det, monkeypatch):
    det.player_model.boxes = _PITCH_BOXES.tolist()
    count = lambda out: sum(d["class_name"] != "ball" for d in out)
    assert config.RFDETR_OFF_PITCH_FILTER is False
    assert count(det.detect_frame(_pitch_frame())) == 6
    monkeypatch.setattr(config, "RFDETR_OFF_PITCH_FILTER", True)
    assert count(det.detect_frame(_pitch_frame())) == 5
    assert [count(d) for d in det.detect_batch([_pitch_frame(), FRAME])] == [5, 6]
