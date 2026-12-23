"""
detector.py
-----------
ADIM 2: NESNE TESPİTİ (OBJECT DETECTION) MODÜLÜ

Bu modül, Ultralytics YOLOv8 modelini sarmalayan (wrap eden) bir sınıf sunar.
Sorumluluğu net: bir frame al, o frame içindeki oyuncu/hakem/top nesnelerini
bounding box + sınıf + güven skoru olarak döndür.

Tasarım notu (OOP - Dependency Inversion):
    Bu sınıf sadece "detect_frame(frame) -> List[Dict]" arayüzünü sağlar.
    main.py bu arayüzü kullanır, YOLO'nun iç detaylarını bilmesine gerek kalmaz.
    İleride YOLOv8'i başka bir modelle (örn. RT-DETR veya özel eğitilmiş bir
    futbol modeliyle) değiştirmek istersen, sadece bu dosyayı güncellersin;
    main.py ve video_processor.py hiç değişmez.
"""

import os
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torchvision.ops import box_iou
from ultralytics import YOLO

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import config
from modules.security import validate_model_weight_path
from modules import nms_guard  # noqa: F401  (NMS süre sınırı kare düşürmesin)

_REAL_YOLO_MODULE = YOLO.__module__
_BALL_TILE, _BALL_TILE_STRIDE = 640, 480  # RF-DETR top modelinin karo kenarı ve kaydırması (px); kare küçültülmez


class _FrameDetections(list):
    """Tespit listesi + (yalnız top yolu seçimi açıkken) düşük güvenli top adayları.

    Liste davranışı değişmez; `ball_candidates` ek bilgidir (bkz. modules/ball_path.py).
    """

    ball_candidates: List[Dict] = []


class ObjectDetector:
    """
    YOLOv8 tabanlı nesne tespit sınıfı.

    Kullanım örneği:
        detector = ObjectDetector()
        detections = detector.detect_frame(frame)
        # detections -> [{"bbox": [...], "class_name": "person", "confidence": 0.87}, ...]
    """

    def __init__(
        self,
        model_path: str = config.YOLO_MODEL_PATH,
        confidence_threshold: float = config.DETECTION_CONFIDENCE_THRESHOLD,
        iou_threshold: float = config.DETECTION_IOU_THRESHOLD,
        device: str = config.DEVICE,
        imgsz: int = config.DETECTION_IMG_SIZE,
        half: bool = config.DETECTION_HALF,
        target_class_ids: Optional[Dict[int, str]] = None,
    ):
        """
        Parametreler
        ------------
        model_path : str
            YOLO ağırlık dosyasının (.pt) yolu. Eğer dosya yoksa Ultralytics
            otomatik olarak COCO ile önceden eğitilmiş standart modeli indirir
            (ör. "yolov8x.pt" ismi verilirse internetten çeker).
        confidence_threshold : float
            Bu değerin altındaki tespitler filtrelenir (gürültü azaltma).
        iou_threshold : float
            Non-Max Suppression (örtüşen kutuları birleştirme) eşiği.
        device : str
            "cuda" (GPU) veya "cpu". GPU yoksa otomatik "cpu"ya düşer.
        imgsz : int
            Çıkarım sırasında kullanılacak giriş görüntü boyutu (piksel).
        half : bool
            FP16 yarı duyarlıklı çıkarım (sadece CUDA aktifken etkinleşir).
        """
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz

        # --- ÖNEMLİ DÜZELTME ---
        # Daha önce burada "device" parametresi hiç kontrol edilmeden doğrudan
        # kullanılıyordu -- docstring "GPU yoksa otomatik cpu'ya düşer" diyordu
        # ama bu DAVRANIŞ HİÇ YAZILMAMIŞTI. Sonuç: config.py'de DEVICE="cuda"
        # iken CUDA'sız bir makinede çalıştırılınca Ultralytics/torch,
        # "Invalid CUDA 'device=0' requested" hatasıyla çöküyordu. Şimdi
        # gerçekten kontrol edip otomatik düşüyoruz.
        if device.startswith("cuda") and not torch.cuda.is_available():
            print(
                f"[ObjectDetector] UYARI: '{device}' istendi ama bu makinede CUDA kullanılamıyor "
                f"(torch.cuda.is_available() == False). CPU'ya düşülüyor.\n"
                f"                 CPU'da özellikle yolov8x gibi büyük modeller ÇOK YAVAŞ çalışabilir "
                f"(kare başına saniyeler sürebilir). İki seçeneğin var:\n"
                f"                   1) NVIDIA GPU'n varsa CUDA destekli PyTorch kur:\n"
                f"                      pip uninstall torch torchvision -y\n"
                f"                      pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121\n"
                f"                      (kendi CUDA sürücü versiyonuna uygun linki https://pytorch.org/get-started/locally/ adresinden bul)\n"
                f"                   2) GPU'n yoksa, config.py'de YOLO_MODEL_PATH'i daha küçük/hızlı bir\n"
                f"                      modele çevir: YOLO_MODEL_PATH = os.path.join(MODELS_DIR, \"yolov8n.pt\")"
            )
            self.device = "cpu"
        else:
            self.device = device

        self.half = bool(half and self.device.startswith("cuda"))

        print(
            f"[ObjectDetector] Model yükleniyor: {model_path} "
            f"(device={self.device}, imgsz={self.imgsz}, half={self.half})"
        )

        # Model ağırlık yolunun güvenliğini (dizin beyaz listesi + SHA-256) doğrula.
        # Yalnızca birim testlerdeki `dummy.pt` + sahte YOLO mock birleşimi istisna tutulur.
        is_mock_yolo = getattr(YOLO, "__module__", "") != _REAL_YOLO_MODULE
        if not (is_mock_yolo and str(model_path) == "dummy.pt"):
            validated_path = validate_model_weight_path(model_path)
            model_load_arg = str(validated_path)
        else:
            model_load_arg = model_path

        # YOLO modelini yüklüyoruz. Ultralytics kütüphanesi hem .pt dosyasını
        # yerelden okur hem de yoksa otomatik indirir.
        self.model = YOLO(model_load_arg)

        # Top yolu seçimi için aday toplama (enable_ball_candidates ile açılır; kapalıyken davranış eskisi gibi)
        self._ball_cand_conf: Optional[float] = None
        self._ball_cand_max = 8
        self._ball_hi_imgsz = 0
        self._ball_hi_stride = 1
        self.wants_ball_hires = False
        self.ball_model: Any = None  # enable_rfdetr_ball ile yüklenir

        raw_targets = target_class_ids if target_class_ids is not None else config.TARGET_CLASS_IDS
        self.target_class_ids = {int(k): str(v) for k, v in raw_targets.items()}
        self._validate_model_names()

        print("[ObjectDetector] Model başarıyla yüklendi.")

    # ----------------------------------------------------------------
    def enable_ball_candidates(self, conf: float, max_cands: int, hi_imgsz: int = 0, hi_stride: int = 1) -> None:
        """Kare başına düşük güvenli top adaylarını da toplar (oyuncu eşiği ve sonuçları değişmez).

        conf: aday eşiği; hi_imgsz > 0 ise her `hi_stride` karede top için ikinci, yüksek çözünürlüklü geçiş.
        """
        self._ball_cand_conf = float(conf)
        self._ball_cand_max = max(1, int(max_cands))
        self._ball_hi_imgsz = int(hi_imgsz)
        self._ball_hi_stride = max(1, int(hi_stride))
        # Ekran kartı yoksa 1600 px ikinci geçiş çok yavaş kalır; yalnız ilk geçişin adayları kullanılır
        self.wants_ball_hires = self._ball_hi_imgsz > 0 and str(self.device) != "cpu"

    @property
    def _predict_conf(self) -> float:
        """Modele verilen eşik: aday toplama açıksa düşük (oyuncular sonradan eski eşikle süzülür)."""
        if self._ball_cand_conf is None:
            return self.confidence_threshold
        return min(self.confidence_threshold, self._ball_cand_conf)

    def _ball_class_ids(self) -> List[int]:
        return [i for i, n in self.target_class_ids.items() if n == config.BALL_CLASS_NAME]

    @staticmethod
    def _merge_ball_candidates(cands: List[Dict], max_n: int) -> List[Dict]:
        """Yakın (aynı topun iki çözünürlükteki kutusu) adayları birleştirir, güvene göre en çok max_n tutar."""
        kept: List[Dict] = []
        for c in sorted(cands, key=lambda d: -d["confidence"]):
            x1, y1, x2, y2 = c["bbox"]
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            tol = max(6.0, 0.75 * max(x2 - x1, y2 - y1))
            if any(np.hypot(cx - (k["bbox"][0] + k["bbox"][2]) / 2.0,
                            cy - (k["bbox"][1] + k["bbox"][3]) / 2.0) < tol for k in kept):
                continue
            kept.append(c)
            if len(kept) >= max_n:
                break
        return kept

    def add_hires_ball_candidates(self, frame_indices: List[int], frames: List[np.ndarray], detections: List[List[Dict]]) -> None:
        """`hi_stride`'a denk gelen karelerde top için yüksek çözünürlüklü ikinci geçiş yapıp adaylara ekler."""
        sel = [k for k, f_idx in enumerate(frame_indices) if f_idx % self._ball_hi_stride == 0]
        ids = self._ball_class_ids()
        if not sel or not ids or self._ball_hi_imgsz <= 0:
            return
        try:
            with torch.inference_mode():
                results = self.model.predict(
                    source=[frames[k] for k in sel], conf=self._ball_cand_conf, iou=self.iou_threshold,
                    device=self.device, imgsz=self._ball_hi_imgsz, half=self.half, batch=len(sel),
                    classes=ids, verbose=False,
                )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            self.wants_ball_hires = False
            print("[Top Yolu] UYARI: Ekran kartı belleği yetmedi; yüksek çözünürlüklü top geçişi kapatıldı.")
            return
        for k, result in zip(sel, results):
            extra = self._parse_result(result, split_balls=False)
            merged = list(getattr(detections[k], "ball_candidates", []))
            merged += [d for d in extra if d["class_name"] == config.BALL_CLASS_NAME]
            detections[k].ball_candidates = self._merge_ball_candidates(merged, self._ball_cand_max)

    def enable_rfdetr_ball(self) -> None:
        """Karolu RF-DETR top modelini ek aday kaynağı olarak yükler (config.BALL_PATH_RFDETR_ENABLED)."""
        weights = validate_model_weight_path(
            config.RFDETR_BALL_MODEL_PATH, enforce_whitelist=False, sha256_config_attr="SECURITY_RFDETR_BALL_MODEL_SHA256"
        )
        if not weights.is_file():
            raise FileNotFoundError(
                f"RF-DETR top modeli ağırlığı bulunamadı: {weights}. Dosyayı buraya koyun ya da yolunu "
                "FOOTBALL_RFDETR_BALL_MODEL_PATH ortam değişkeniyle verin."
            )
        try:
            from rfdetr import RFDETRSmall
        except ImportError as exc:
            raise ImportError(
                f"RF-DETR top modeli için 'rfdetr' paketi gerekli ama yüklenemedi ({exc}). Kurulum: pip install rfdetr==1.13.2"
            ) from exc
        self.ball_model = RFDETRSmall(
            pretrain_weights=str(weights), num_classes=1, resolution=_BALL_TILE, device=self.device
        ).inference(compile=False, dtype=torch.float16 if self.half else torch.float32)

    def add_rfdetr_ball_candidates(self, frame_indices: List[int], frames: List[np.ndarray], detections: List[List[Dict]]) -> None:
        """`hi_stride`'a denk gelen karelerde RF-DETR top adaylarını (karo karo) YOLO adaylarına ekler."""
        ball_id = self._ball_class_ids()[0]
        for f_idx, frame, dets in zip(frame_indices, frames, detections):
            if f_idx % self._ball_hi_stride:
                continue
            ys, xs = (
                sorted({*range(0, max(n - _BALL_TILE, 0) + 1, _BALL_TILE_STRIDE), max(n - _BALL_TILE, 0)})
                for n in frame.shape[:2]
            )
            origins = [(x, y) for y in ys for x in xs]
            tiles = [
                cv2.cvtColor(frame[y:y + _BALL_TILE, x:x + _BALL_TILE], cv2.COLOR_BGR2RGB) for x, y in origins
            ]
            results = self.ball_model.predict(tiles, threshold=config.BALL_PATH_RFDETR_CONF, include_source_image=False)
            merged = list(getattr(dets, "ball_candidates", []))
            for (x, y), res in zip(origins, results):
                for box, conf in zip(res.xyxy, res.confidence):
                    merged.append({
                        "bbox": [float(box[0]) + x, float(box[1]) + y, float(box[2]) + x, float(box[3]) + y],
                        "class_id": ball_id,
                        "class_name": config.BALL_CLASS_NAME,
                        "confidence": round(float(conf) ** config.BALL_PATH_RFDETR_GAMMA, 4),
                        "track_id": None,
                        "team": None,
                    })
            dets.ball_candidates = self._merge_ball_candidates(merged, self._ball_cand_max)

    # ----------------------------------------------------------------
    def _validate_model_names(self) -> None:
        """
        Model ağırlığındaki `model.names` sınıf haritasının `self.target_class_ids`
        ile uyumlu olduğunu doğrular. Mock modellerde `names` yoksa atlanır.
        """
        if not self.target_class_ids:
            raise ValueError("[ObjectDetector] target_class_ids boş olamaz.")

        raw_names = getattr(self.model, "names", None)
        if raw_names is None:
            return

        if isinstance(raw_names, dict):
            model_names = {int(k): str(v).strip() for k, v in raw_names.items()}
        elif isinstance(raw_names, (list, tuple)):
            model_names = {i: str(v).strip() for i, v in enumerate(raw_names)}
        else:
            return

        mismatches = []
        for cls_id, expected_name in self.target_class_ids.items():
            expected_norm = expected_name.strip().lower()
            if cls_id not in model_names:
                mismatches.append(f"id={cls_id}: beklenen='{expected_name}', modelde yok")
                continue

            actual_name = model_names[cls_id]
            actual_norm = actual_name.strip().lower()
            is_coco_ball_alias = (
                cls_id == 32 and expected_norm == "ball" and actual_norm == "sports ball"
            )
            if actual_norm != expected_norm and not is_coco_ball_alias:
                mismatches.append(
                    f"id={cls_id}: beklenen='{expected_name}', modeldeki='{actual_name}'"
                )

        if mismatches:
            raise ValueError(
                "[ObjectDetector] Model sınıf eşlemesi config.TARGET_CLASS_IDS ile uyuşmuyor "
                "(config.YOLO_MODEL_PATH ve config.TARGET_CLASS_IDS ayarlarını kontrol edin). "
                f"Beklenen: {self.target_class_ids} | Model: {model_names} | "
                f"Uyuşmazlıklar: {'; '.join(mismatches)}"
            )

    # ----------------------------------------------------------------
    def _parse_result(self, result, split_balls: bool = True) -> List[Dict]:
        """Tek bir YOLO tahmin sonucunu standart tespit sözlüğü listesine dönüştürür.

        Aday toplama açıksa (split_balls) eşik altındaki toplar listeye girmez, `ball_candidates`a gider.
        """
        split = split_balls and self._ball_cand_conf is not None
        empty = _FrameDetections() if split else []
        if result is None or getattr(result, "boxes", None) is None:
            return empty

        boxes = result.boxes
        if len(boxes) == 0:
            return empty

        detections: List[Dict] = _FrameDetections() if split else []

        # Gerçek Ultralytics Boxes nesnesi için tek seferde toplu GPU->CPU->NumPy dönüşümü
        if hasattr(boxes, "xyxy") and hasattr(boxes, "cls") and hasattr(boxes, "conf"):
            xyxy_raw = boxes.xyxy
            cls_raw = boxes.cls
            conf_raw = boxes.conf

            xyxy_arr = (
                xyxy_raw.detach().cpu().numpy()
                if hasattr(xyxy_raw, "detach")
                else (xyxy_raw.cpu().numpy() if hasattr(xyxy_raw, "cpu") else np.asarray(xyxy_raw))
            )
            cls_arr = (
                cls_raw.detach().cpu().numpy()
                if hasattr(cls_raw, "detach")
                else (cls_raw.cpu().numpy() if hasattr(cls_raw, "cpu") else np.asarray(cls_raw))
            )
            conf_arr = (
                conf_raw.detach().cpu().numpy()
                if hasattr(conf_raw, "detach")
                else (conf_raw.cpu().numpy() if hasattr(conf_raw, "cpu") else np.asarray(conf_raw))
            )

            cands_list: List[Dict] = []
            for i in range(len(cls_arr)):
                class_id = int(cls_arr[i])
                if class_id not in self.target_class_ids:
                    continue

                x1, y1, x2, y2 = (float(v) for v in xyxy_arr[i])
                confidence = float(conf_arr[i])

                det = {
                    "bbox": [x1, y1, x2, y2],
                    "class_id": class_id,
                    "class_name": self.target_class_ids[class_id],
                    "confidence": round(confidence, 4),
                    "track_id": None,
                    "team": None,
                }
                if split and det["class_name"] == config.BALL_CLASS_NAME:
                    cands_list.append(det)
                    if confidence < self.confidence_threshold:
                        continue
                elif confidence < self.confidence_threshold and split:
                    continue
                detections.append(det)
            if split:
                detections.ball_candidates = self._merge_ball_candidates(cands_list, self._ball_cand_max)
            return detections

        # Test mock'ları (list[FakeBox]) için uyumluluk yolu
        for box in boxes:
            class_id = int(box.cls[0])
            if class_id not in self.target_class_ids:
                continue

            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
            confidence = float(box.conf[0])

            detections.append({
                "bbox": [x1, y1, x2, y2],
                "class_id": class_id,
                "class_name": self.target_class_ids[class_id],
                "confidence": round(confidence, 4),
                "track_id": None,   # 3. adımda (Tracking) doldurulacak
                "team": None,       # 4. adımda (K-Means Team Classification) doldurulacak
            })

        return detections

    # ----------------------------------------------------------------
    def detect_frame(self, frame: np.ndarray) -> List[Dict]:
        """
        Tek bir frame üzerinde nesne tespiti yapar.

        Parametreler
        ------------
        frame : np.ndarray
            BGR formatında (OpenCV varsayılanı) tek bir video karesi.

        Dönüş
        -----
        List[Dict]
            Her biri şu formatta bir sözlük listesi:
            {
                "bbox": [x1, y1, x2, y2],     # piksel koordinatları (float)
                "class_id": int,               # YOLO sınıf ID'si
                "class_name": str,             # sınıf adı (ör. "player", "ball")
                "confidence": float,           # 0-1 arası güven skoru
                "track_id": None,              # 3. adımda (tracking) doldurulacak
                "team": None,                  # 4. adımda (K-Means) doldurulacak
            }
        """
        with torch.inference_mode():
            results = self.model.predict(
                source=frame,
                conf=self._predict_conf,
                iou=self.iou_threshold,
                device=self.device,
                imgsz=self.imgsz,
                half=self.half,
                classes=list(self.target_class_ids.keys()),
                verbose=False,
            )

        if not results:
            return []

        return self._parse_result(results[0])

    # ----------------------------------------------------------------
    def _predict_batch_with_oom_fallback(self, frames: List[np.ndarray]) -> List[List[Dict]]:
        """
        Batch çıkarımı çalıştırır; CUDA OutOfMemoryError durumunda önbelleği
        temizleyip batch'i fiziksel olarak yarıya bölerek tekrar dener.
        """
        try:
            with torch.inference_mode():
                results = self.model.predict(
                    source=frames,
                    conf=self._predict_conf,
                    iou=self.iou_threshold,
                    device=self.device,
                    imgsz=self.imgsz,
                    half=self.half,
                    batch=len(frames),
                    classes=list(self.target_class_ids.keys()),
                    verbose=False,
                )
            return [self._parse_result(result) for result in results]
        except RuntimeError as exc:
            is_oom = isinstance(exc, torch.cuda.OutOfMemoryError) or (
                "out of memory" in str(exc).lower()
            )
            if not is_oom:
                raise

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if len(frames) <= 1:
                raise torch.cuda.OutOfMemoryError(
                    f"[ObjectDetector] batch_size=1 iken bile CUDA belleği yetersiz "
                    f"(imgsz={self.imgsz}, half={self.half}). Orijinal hata: {exc}"
                ) from exc

            mid = len(frames) // 2
            return (
                self._predict_batch_with_oom_fallback(frames[:mid])
                + self._predict_batch_with_oom_fallback(frames[mid:])
            )

    # ----------------------------------------------------------------
    def detect_batch(self, frames: List[np.ndarray]) -> List[List[Dict]]:
        """
        Birden fazla frame'i tek seferde (batch) işleyerek GPU verimliliğini artırır.
        Büyük videolarda frame-by-frame yerine batch halinde tahmin yapmak
        çıkarım süresini ciddi oranda kısaltır.

        Parametreler
        ------------
        frames : List[np.ndarray]
            İşlenecek frame'lerin listesi.

        Dönüş
        -----
        List[List[Dict]]
            Her frame için ayrı bir detection listesi içeren liste.
        """
        if not frames:
            return []

        return self._predict_batch_with_oom_fallback(frames)


class RFDETRPlayerDetector(ObjectDetector):
    """
    Oyuncu kutularını RF-DETR'den (tek sınıf `person`), topu ve kaleci/hakem sınıfını YOLO'dan alan dedektör.

    YOLO yolu (aday top toplama, 1600 px ikinci geçiş, OOM bölmesi) üst sınıftan aynen gelir; yalnız
    insan kutuları değiştirilir. YOLO ile örtüşmeyen kutu "player" sayılır ve `class_inferred` ile işaretlenir.
    """

    def __init__(self, player_model_path: Optional[str] = None, player_confidence: Optional[float] = None, **yolo_kwargs):
        raw_path = player_model_path or config.RFDETR_PLAYER_MODEL_PATH
        weights = validate_model_weight_path(
            raw_path, enforce_whitelist=False, sha256_config_attr="SECURITY_RFDETR_PLAYER_MODEL_SHA256"
        )
        if not weights.is_file():
            raise FileNotFoundError(
                f"RF-DETR oyuncu modeli ağırlığı bulunamadı: {weights}. Dosyayı buraya koyun ya da yolunu "
                "FOOTBALL_RFDETR_PLAYER_MODEL_PATH ortam değişkeniyle verin; YOLO için --player-detector yolo kullanın."
            )
        try:
            from rfdetr import RFDETRSmall
        except ImportError as exc:
            raise ImportError(
                f"RF-DETR oyuncu dedektörü için 'rfdetr' paketi gerekli ama yüklenemedi ({exc}). "
                "Kurulum: pip install rfdetr==1.13.2; YOLO için --player-detector yolo kullanın."
            ) from exc

        super().__init__(**yolo_kwargs)
        self.player_model_path = str(weights)
        self.player_confidence = float(
            config.RFDETR_PLAYER_CONFIDENCE if player_confidence is None else player_confidence
        )
        self._human_class_ids = {n: i for i, n in self.target_class_ids.items() if n in config.HUMAN_CLASS_NAMES}
        self.player_model = RFDETRSmall(
            pretrain_weights=self.player_model_path, num_classes=1,
            resolution=config.RFDETR_PLAYER_RESOLUTION, device=self.device,
        ).inference(compile=False, dtype=torch.float16 if self.half else torch.float32)
        print(
            f"[RFDETRPlayerDetector] Oyuncu modeli yüklendi: {self.player_model_path} "
            f"(eşik={self.player_confidence}, half={self.half})"
        )

    # ----------------------------------------------------------------
    def detect_frame(self, frame: np.ndarray) -> List[Dict]:
        return self._replace_humans(super().detect_frame(frame), self._predict_players([frame])[0])

    def detect_batch(self, frames: List[np.ndarray]) -> List[List[Dict]]:
        if not frames:
            return []
        yolo_dets = super().detect_batch(frames)
        return [self._replace_humans(d, p) for d, p in zip(yolo_dets, self._predict_players(frames))]

    def _predict_players(self, frames: List[np.ndarray]) -> List[Any]:
        """RF-DETR'yi toplu çalıştırır; ekran kartı belleği yetmezse kareleri yarıya bölerek yeniden dener."""
        try:
            return self.player_model.predict(
                [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames],
                threshold=self.player_confidence, include_source_image=False,
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(frames) <= 1:
                raise
        mid = len(frames) // 2
        return self._predict_players(frames[:mid]) + self._predict_players(frames[mid:])

    def _replace_humans(self, detections: List[Dict], players: Any) -> List[Dict]:
        """YOLO'nun insan kutularını RF-DETR kutularıyla değiştirir (liste nesnesi ve top adayları korunur)."""
        humans = [d for d in detections if d["class_name"] in self._human_class_ids]
        yolo_class: Dict[int, str] = {}
        if humans and len(players.xyxy):
            iou = box_iou(
                torch.as_tensor(players.xyxy, dtype=torch.float32), torch.tensor([d["bbox"] for d in humans])
            ).numpy()
            for p, h in zip(*linear_sum_assignment(-iou)):
                if iou[p, h] >= config.RFDETR_PLAYER_CLASS_MATCH_IOU:
                    yolo_class[int(p)] = humans[h]["class_name"]

        merged = [d for d in detections if d["class_name"] not in self._human_class_ids]
        for i, (box, conf) in enumerate(zip(players.xyxy, players.confidence)):
            name = yolo_class.get(i, "player")
            merged.append({
                "bbox": [float(v) for v in box],
                "class_id": self._human_class_ids[name],
                "class_name": name,
                "confidence": round(float(conf), 4),
                "track_id": None,
                "team": None,
                "class_inferred": i not in yolo_class,
            })
        detections[:] = merged
        return detections


def iter_frame_detections(
    frames: Iterable[Tuple[int, np.ndarray]],
    detector: Any,
    batch_size: int,
    max_frames: Optional[int] = None,
    prefetch_batches: Optional[int] = None,
) -> Iterator[Tuple[int, np.ndarray, List[Dict]]]:
    """
    Kareleri batch'ler hâlinde tespit edip (kare_no, kare, tespitler) olarak sırayla verir.

    prefetch_batches > 0 ise tespit tek bir iş parçacığında, tüketicinin en fazla bu
    kadar batch önünde yürür; GPU tespit yaparken CPU takip/kalibrasyona devam eder.
    Batch sınırları ve sıra iki modda da aynıdır.
    """
    if prefetch_batches is None:
        prefetch_batches = int(getattr(config, "DETECTION_PREFETCH_BATCHES", 0) or 0)

    def _batches():
        batch = []
        for frame_idx, frame in frames:
            if max_frames is not None and frame_idx >= max_frames:
                break
            batch.append((frame_idx, frame))
            if len(batch) >= batch_size:
                yield batch
                batch = []
        if batch:
            yield batch

    def _detect(batch):
        images = [frame for _, frame in batch]
        if len(images) > 1:
            dets = detector.detect_batch(images)
        else:
            dets = [detector.detect_frame(images[0])]
        if getattr(detector, "wants_ball_hires", None) is True:
            detector.add_hires_ball_candidates([i for i, _ in batch], images, dets)
        if getattr(detector, "ball_model", None) is not None:
            detector.add_rfdetr_ball_candidates([i for i, _ in batch], images, dets)
        return dets

    def _emit(batch, detections):
        for (frame_idx, frame), raw_detections in zip(batch, detections):
            yield frame_idx, frame, raw_detections

    if prefetch_batches <= 0:
        for batch in _batches():
            yield from _emit(batch, _detect(batch))
        return

    pending: deque = deque()
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="detect-prefetch")
    try:
        for batch in _batches():
            pending.append((batch, executor.submit(_detect, batch)))
            if len(pending) > prefetch_batches:
                done_batch, future = pending.popleft()
                yield from _emit(done_batch, future.result())
        while pending:
            done_batch, future = pending.popleft()
            yield from _emit(done_batch, future.result())
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


# ----------------------------------------------------------------------
# Bu dosya doğrudan çalıştırılırsa video_processor ile birlikte uçtan uca test eder:
# Videoyu okur -> her frame'de tespit yapar -> kutuları çizer -> yeni videoya yazar.
# ----------------------------------------------------------------------
if __name__ == "__main__":
    # Modülü paket dışından da çalıştırılabilir yapmak için import'u burada tekrar yapıyoruz
    from modules.video_processor import VideoProcessor

    detector = ObjectDetector()

    with VideoProcessor(config.DEFAULT_INPUT_VIDEO, config.DEFAULT_OUTPUT_VIDEO) as vp:
        for frame_idx, frame in vp.read_frames():
            # 1) Bu frame'deki oyuncu/top tespitlerini al
            detections = detector.detect_frame(frame)

            # 2) Tespitleri frame üzerine çiz (henüz track_id/team yok, sadece kutu+sınıf)
            annotated_frame = vp.draw_detections(frame, detections)

            # 3) Çizilmiş frame'i çıktı videosuna yaz
            vp.write_frame(annotated_frame)

    print("Tespit testi tamamlandı. Çıktı videosunda oyuncu ve top kutularını görebilirsiniz.")
