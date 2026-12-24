"""ball_path birim testleri (sentetik veri; GPU/model gerekmez)."""
import os
import sqlite3

import numpy as np
import pandas as pd
import pytest

from config import config
from modules import ball_path as bp
from modules.ball_path import BallPathParams, apply_ball_path_export_dir, path_to_rows, select_ball_path

FPS = 25.0
P = BallPathParams()


def _c(f, px, py, conf=0.5, w=10.0):
    """Saha metresi (px, py) verilen aday; piksel kutusu px/py'den türetilir (testte yalnız göreli önemli)."""
    x, y = px * 15.0, py * 15.0
    return {"frame_idx": f, "x1": x - w / 2, "y1": y - w / 2, "x2": x + w / 2, "y2": y + w / 2,
            "conf": conf, "pitch_x": px, "pitch_y": py}


def _frame(rows):
    return pd.DataFrame(rows, columns=bp.CAND_COLUMNS)


def _chosen_positions(out):
    return list(zip(out["frame_idx"], out["pitch_x"].round(2)))


def test_tutarli_yol_isinlanan_yuksek_guvenli_adaya_tercih_edilir():
    rows = []
    for f in range(60):
        rows.append(_c(f, 20 + 0.3 * f, 30, conf=0.45))                 # gerçek top: yavaş, tutarlı
        rows.append(_c(f, 80 if f % 2 else 5, 10, conf=0.8))             # sahte: her karede ışınlanıyor
    out = select_ball_path(_frame(rows), FPS, params=P)
    assert (out["pitch_y"] == 30).mean() > 0.95
    assert len(out) >= 55


def test_krampon_cezasi_bosta_adayi_one_cikarir():
    # İki aday da tutarlı ilerliyor; biri oyuncunun ayağında uzun süre, diğeri boşta ve biraz daha düşük güvenli
    rows, persons = [], []
    for f in range(100):
        bx, by = 20 + 0.2 * f, 30.0
        rows.append(_c(f, bx, by, conf=0.40))                            # boşta
        rows.append(_c(f, bx + 40, by + 5, conf=0.50))                   # ayakta
        c = rows[-1]
        cx, cy = (c["x1"] + c["x2"]) / 2, (c["y1"] + c["y2"]) / 2
        persons.append({"frame_idx": f, "track_id": "7", "bbox_x1": cx - 15, "bbox_y1": cy - 100,
                        "bbox_x2": cx + 15, "bbox_y2": cy + 4})
    out = select_ball_path(_frame(rows), FPS, persons=pd.DataFrame(persons), params=P)
    assert (out["pitch_y"] == 30).mean() > 0.9
    # ceza yasak değildir: boşta rakip yoksa ayaktaki aday yine seçilir
    only_foot = _frame([r for r in rows if r["pitch_y"] != 30])
    out2 = select_ball_path(only_foot, FPS, persons=pd.DataFrame(persons), params=P)
    assert len(out2) > 80


def test_saha_disi_cezalanir_ama_sureklilikli_aday_elenmez():
    # tribün adayı yüksek güvenli ve her karede saha dışında sabit; gerçek top sahada, düşük güvenli
    rows = [_c(f, 50, 30, conf=0.35) for f in range(40)] + [_c(f, 50, 90, conf=0.6) for f in range(40)]
    out = select_ball_path(_frame(rows), FPS, params=P)
    assert (out["pitch_y"] == 30).all()
    # saha dışında ama sürekli giden (havadaki top) tek aday: yine seçilir
    air = _frame([_c(f, 50 + 0.5 * f, 72 + 0.1 * f, conf=0.5) for f in range(40)])
    assert len(select_ball_path(air, FPS, params=P)) >= 38


def _havadaki_top():
    """Görüntüde kare başına 12 px giden top; 10-39. karelerde yere izdüşümü saha dışına savruluyor."""
    rows = []
    for f in range(50):
        r = _c(f, 30 + 0.8 * f, 30, conf=0.7)
        if 10 <= f < 40:
            r["pitch_y"] = 30 - 12.0 * min(f - 9, 40 - f)
        rows.append(r)
    return rows


def test_havadaki_top_yalniz_ayar_acikken_secilir():
    cands = _frame(_havadaki_top())
    kapali = select_ball_path(cands, FPS, params=P)
    acik = select_ball_path(cands, FPS, params=BallPathParams(air_ball=True))
    assert kapali["frame_idx"].between(14, 35).sum() == 0
    assert len(acik) == 50


def test_havadaki_top_ayari_yerdeki_nesneleri_isaretlemez():
    on = BallPathParams(air_ball=True)
    # yan sahada yavaş yuvarlanan top, duran bayrak, 20 m/sn yerden pas: izdüşüm hızı topun sınırı içinde
    rows = [_c(f, 132 + 0.1 * f, 10, conf=0.7) for f in range(40)]
    rows += [_c(f, -8, 78, conf=0.75) for f in range(40)]
    rows += [_c(f, 20 + 0.8 * f, 40, conf=0.5) for f in range(40)]
    cands = _frame(rows)
    assert not bp.airborne_mask(cands, FPS, on).any()
    pd.testing.assert_frame_equal(
        select_ball_path(cands, FPS, params=on).drop(columns="airborne"), select_ball_path(cands, FPS, params=P))
    # havadaki topun kendisi işaretlenir; kalibrasyon kırılmasını aşan sıçrama ve düşük güvenli komşu kanıt değildir
    assert bp.airborne_mask(_frame(_havadaki_top()), FPS, on)[10:40].all()
    jump = [_c(f, 30, 30, conf=0.7) for f in range(20)]
    for r in jump[10:]:
        r["pitch_x"] = 90.0
    assert bp.airborne_mask(_frame(jump), FPS, on).any()
    assert not bp.airborne_mask(_frame(jump), FPS, on, break_frames=[10]).any()
    weak = _frame(_havadaki_top()).assign(conf=0.1)
    assert not bp.airborne_mask(weak, FPS, on).any()


def test_duran_nesne_yuksek_guvenli_olsa_da_secilmez():
    # saha üzerinde 8 sn boyunca aynı yerde duran yüksek güvenli aday (penaltı noktası) + yavaş ilerleyen gerçek top
    rows = []
    for f in range(200):
        rows.append(_c(f, 60.0, 20.0, conf=0.8))
        rows.append(_c(f, 20 + 0.2 * f, 40, conf=0.4))
    out = select_ball_path(_frame(rows), FPS, params=P)
    assert (out["pitch_y"] == 40).mean() > 0.95


def test_kirilma_yolu_boler_ve_dolgu_yapmaz():
    rows = [_c(f, 20 + 0.1 * f, 30) for f in range(0, 20)] + [_c(f, 20 + 0.1 * f, 30) for f in range(24, 44)]
    cands = _frame(rows)
    chosen = select_ball_path(cands, FPS, break_frames=[22], params=P)
    out = path_to_rows(chosen, FPS, break_frames=[22], reset_frames=[22])
    assert not out[(out.frame_idx >= 20) & (out.frame_idx < 24)].shape[0]
    assert out.loc[out.frame_idx == 22, "calib_reset"].empty
    # kırılma yokken aynı 4 karelik boşluk doldurulur
    filled = path_to_rows(select_ball_path(cands, FPS, params=P), FPS)
    gap = filled[(filled.frame_idx >= 20) & (filled.frame_idx < 24)]
    assert len(gap) == 4 and gap["is_predicted"].all() and gap["confidence"].isna().all()


def test_uzun_bosluk_doldurulmaz():
    rows = [_c(f, 20 + 0.05 * f, 30) for f in range(0, 20)] + [_c(f, 22.5 + 0.05 * f, 30) for f in range(60, 80)]
    out = path_to_rows(select_ball_path(_frame(rows), FPS, params=P), FPS)
    assert out[(out.frame_idx >= 20) & (out.frame_idx < 60)].empty


def test_fps_olcekli_hiz_siniri():
    # Aynı kare başı 3 m: 25 fps (75 m/sn) ulaşılabilir, 50 fps (150 m/sn) ulaşılamaz
    rows = _frame([_c(f, 5 + 3.0 * f, 30) for f in range(40)])
    assert len(select_ball_path(rows, 25.0, params=P)) >= 36
    assert len(select_ball_path(rows, 50.0, params=P)) < 10


def test_kalibrasyonsuz_piksel_yedegi():
    rows = []
    for f in range(40):
        r = _c(f, 20 + 0.1 * f, 30, conf=0.4)
        r["pitch_x"] = r["pitch_y"] = np.nan
        rows.append(r)
    assert len(select_ball_path(_frame(rows), FPS, params=P)) >= 38


def test_metresiz_aday_denetimi_yedek_topu_ve_isigi_eler():
    on = BallPathParams(no_pitch_guard=True)
    # kalibrasyon yok: kenarda duran yedek top daha güvenli, oyundaki top hareketli
    rows = [r for f in range(150) for r in (_c(f, 60, 5, conf=0.8), _c(f, 20 + 0.2 * f, 40, conf=0.7))]
    spare = _frame(rows).assign(pitch_x=np.nan, pitch_y=np.nan)
    assert (select_ball_path(spare, FPS, params=P)["y1"] < 100).mean() > 0.9
    assert (select_ball_path(spare, FPS, params=on)["y1"] > 500).mean() > 0.9
    # kare kalibre, aday ufkun üstünde (metresi yok) ve kamerayla birlikte kayıyor: düşük güvenli ışık elenir, güvenli top kalır
    for conf, keep in ((0.28, False), (0.8, True)):
        rows = []
        for f in range(60):
            light = dict(_c(f, 20 + 0.5 * f, 2, conf=conf), pitch_x=np.nan, pitch_y=np.nan)
            rows += [light, _c(f, 50, 30, conf=0.01)]
        assert len(select_ball_path(_frame(rows), FPS, params=P)) > 50
        assert (len(select_ball_path(_frame(rows), FPS, params=on)) > 50) == keep


def _export_dir(tmp_path, with_ball_rows=True):
    cols = ["frame_idx", "timestamp_sec", "track_id", "class_name", "team", "confidence", "is_predicted",
            "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "pixel_x", "pixel_y", "pitch_x", "pitch_y",
            "on_pitch", "calib_reset"]
    rows = []
    for f in range(40):
        rows.append([f, f / FPS, "3", "player", "Team A", 0.9, False, 100, 100, 130, 200, 115, 200, 10, 10, True, False])
        if with_ball_rows:  # eski top: ışınlanan yanlış satır
            rows.append([f, f / FPS, "ball", "ball", None, 0.8, False, 5, 5, 15, 15, 10, 15, 80, 5, True, False])
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(tmp_path / config.EXPORT_CSV_FILENAME, index=False)
    with sqlite3.connect(tmp_path / config.EXPORT_SQL_FILENAME) as conn:
        df.assign(is_predicted=0, on_pitch=1, calib_reset=0).to_sql(config.EXPORT_SQL_TABLE_NAME, conn, index=False)
    col = bp.BallCandidateCollector(FPS)
    for f in range(40):
        col.add_frame(f, [{"bbox": [290, 440, 300, 450], "confidence": 0.5, "pitch_x": 20 + 0.1 * f, "pitch_y": 30}])
    col.save(str(tmp_path))


def test_disa_aktarim_top_satirlarini_degistirir_digerlerine_dokunmaz(tmp_path):
    _export_dir(tmp_path)
    s = apply_ball_path_export_dir(str(tmp_path))
    assert s["old_ball_rows"] == 40 and s["new_ball_rows"] == 40
    df = pd.read_csv(tmp_path / config.EXPORT_CSV_FILENAME)
    ball = df[df.class_name == "ball"]
    assert (ball.pitch_y == 30).all() and (df.class_name == "player").sum() == 40
    assert list(df.frame_idx) == sorted(df.frame_idx)
    with sqlite3.connect(tmp_path / config.EXPORT_SQL_FILENAME) as conn:
        n_ball = conn.execute(f"select count(*), min(pitch_y) from {config.EXPORT_SQL_TABLE_NAME} where class_name='ball'").fetchone()
        n_all = conn.execute(f"select count(*) from {config.EXPORT_SQL_TABLE_NAME}").fetchone()[0]
    assert n_ball == (40, 30.0) and n_all == 80
    assert os.path.isfile(tmp_path / bp.SUMMARY_FILENAME)


def test_aday_dosyasi_yoksa_dosyalar_degismez(tmp_path):
    _export_dir(tmp_path)
    os.remove(tmp_path / bp.CANDIDATES_FILENAME)
    before = (tmp_path / config.EXPORT_CSV_FILENAME).read_bytes()
    assert apply_ball_path_export_dir(str(tmp_path)) is None
    assert (tmp_path / config.EXPORT_CSV_FILENAME).read_bytes() == before


class _Boxes:
    def __init__(self, xyxy, cls, conf):
        self.xyxy, self.cls, self.conf = np.array(xyxy, float), np.array(cls, float), np.array(conf, float)

    def __len__(self):
        return len(self.cls)


def _detector(monkeypatch, enable):
    from modules import detector as dm

    det = dm.ObjectDetector.__new__(dm.ObjectDetector)
    det.confidence_threshold, det.iou_threshold = 0.3, 0.45
    det.target_class_ids = dict(config.TARGET_CLASS_IDS)
    det._ball_cand_conf, det._ball_cand_max, det._ball_hi_imgsz, det._ball_hi_stride = None, 8, 0, 1
    det.wants_ball_hires = False
    if enable:
        det.enable_ball_candidates(0.02, 3)
    return det


def _result():
    # top 0,9 / top 0,1 / top 0,05 (ilkine çok yakın) / oyuncu 0,8 / oyuncu 0,1
    xyxy = [[10, 10, 20, 20], [100, 100, 110, 110], [11, 10, 21, 20], [200, 200, 230, 300], [300, 300, 330, 400]]
    boxes = _Boxes(xyxy, [0, 0, 0, 2, 2], [0.9, 0.1, 0.05, 0.8, 0.1])
    return type("R", (), {"boxes": boxes})()


def test_dedektor_kapaliyken_eski_davranis(monkeypatch):
    dets = _detector(monkeypatch, enable=False)._parse_result(_result())
    assert type(dets) is list and not hasattr(dets, "ball_candidates")
    assert len(dets) == 5


def test_dedektor_aday_modu_oyuncu_listesini_degistirmez(monkeypatch):
    ref = _detector(monkeypatch, enable=False)
    low = _detector(monkeypatch, enable=True)
    # Eski eşikte (0.3) oyuncu sonucu karşılaştırması: kapalı modda eşik modele verilir, burada elle uygula
    old = [d for d in ref._parse_result(_result()) if d["confidence"] >= 0.3]
    new = low._parse_result(_result())
    assert [d["bbox"] for d in new] == [d["bbox"] for d in old]
    assert [d["confidence"] for d in new] == [d["confidence"] for d in old]
    assert low._predict_conf == 0.02 and ref._predict_conf == 0.3
    # aday listesi: yakın çift birleşir (0.9 kalır), uzak düşük güvenli aday tutulur
    assert [round(c["confidence"], 2) for c in new.ball_candidates] == [0.9, 0.1]


def test_hires_pass_disables_itself_on_oom():
    import torch
    from modules.detector import ObjectDetector, _FrameDetections

    class _Model:
        def predict(self, **kw):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    det = ObjectDetector.__new__(ObjectDetector)
    det.model, det.device, det.half, det.iou_threshold = _Model(), "cuda", False, 0.5
    det.target_class_ids = {0: "ball", 2: "player"}
    det.enable_ball_candidates(0.02, 8, hi_imgsz=1600, hi_stride=1)
    assert det.wants_ball_hires is True
    frames = [_FrameDetections([{"class_name": "player"}])]
    det.add_hires_ball_candidates([0], [np.zeros((4, 4, 3), np.uint8)], frames)
    assert det.wants_ball_hires is False
    assert len(frames[0]) == 1
    det.device = "cpu"
    det.enable_ball_candidates(0.02, 8, hi_imgsz=1600)
    assert det.wants_ball_hires is False


def test_rfdetr_top_adaylari_yoloya_eklenir(monkeypatch):
    from modules import detector as dm

    det = _detector(monkeypatch, enable=True)
    det.enable_ball_candidates(0.02, 3, hi_stride=2)
    det.rfdetr_ball_boxes = {0: np.array([[1290.0, 460.0, 1300.0, 470.0, 0.5]])}
    frame = np.zeros((4, 4, 3), np.uint8)
    monkeypatch.setattr(det, "detect_batch", lambda imgs: [det._parse_result(_result()) for _ in imgs], raising=False)
    rows = list(dm.iter_frame_detections(((i, frame) for i in range(2)), det, 2, prefetch_batches=0))
    ek = rows[0][2].ball_candidates
    # YOLO adayları durur; RF-DETR adayı eklenir, güven üsle ölçeklenir
    assert [c["confidence"] for c in ek] == [0.9, 0.25, 0.1]
    assert ek[1]["bbox"] == [1290.0, 460.0, 1300.0, 470.0]
    assert [c["confidence"] for c in rows[1][2].ball_candidates] == [0.9, 0.1]
    assert [d["bbox"] for d in rows[0][2]] == [d["bbox"] for d in rows[1][2]]  # oyuncu/top listesi değişmez
