"""
team_classifier.py
-------------------
ADIM 4: TAKIM SINIFLANDIRMASI (K-MEANS CLUSTERING + ÇOK RENKLİ / GÖLGE DAYANIKLI TEMSİL)

Bu modülün görevi: her oyuncunun forma görünümüne bakarak onu Takım A, Takım B
veya Hakem olarak etiketlemek; kaleciyi de kendi yarı sahasındaki savunma bloğunun
konumuna göre ilgili takımla (Team A / Team B) eşleştirmektir.

GENEL STRATEJİ (Faz A1):
    1) Her tespit edilen oyuncu kutusundan gövde bölgesi kırpılır ve 3-kümeli
       (köşe arka plan ayrıştırmalı) + çim kenar temizlemeli yöntemle forma
       pikselleri ayrılır; böylece çubuklu/parçalı (2 renkli) formalar arka
       planla veya tek renge çökerek kaybolmaz.
    2) Çıkarılan özellik vektörü yalnızca tek bir 3B LAB ortalaması değil;
       gölgeye dayanıklı normalize RGB (r, g) 2B kromatik histogram, LAB (a, b)
       2B kromatik histogram, normalize parlaklık (L) dağılımı ve özet
       istatistiklerden oluşan sabit uzunluklu (60 boyutlu float32) bir
       betimleyicidir.
    3) Yeterli sayıda farklı oyuncudan (config.TEAM_CLASSIFIER_MIN_UNIQUE_TRACKS)
       örnek toplanınca K-Means eğitilir. İlk kilitleme sonrası kilitli izler
       her `refresh_interval` gözlemde yenilenir, hareketli çoğunluk oylaması
       (`_vote_history`) ile hatalı ilk kilitlemeler düzeltilir ve erken dönemde
       sınırlı sayıda küme merkezi iyileştirmesi (`_maybe_refit_kmeans`) ile
       küme sınırları rafine edilir (küme etiketleri minimum merkez mesafesiyle
       hizalanarak Team A / Team B kimlikleri korunur).
    4) Kaleci (`class_name == "goalkeeper"`): Model eğitilmiş ve iki takımın
       saha içi yatay konumları belirgin biçimde ayrışmışsa, kaleci kendi
       savunma bloğuna en yakın takımla ("Team A" veya "Team B") eşleştirilir
       (devre arası taraf değişimlerine uyum için EMA penceresi kullanılır).
       Henüz model eğitilmemiş veya takımlar yatayda ayrışmamışsa güvenli
       geri dönüş olarak geçici `"Goalkeeper"` döner; `det["class_name"]`
       hiçbir zaman değiştirilmez.
"""

import functools
import itertools
import os
import sys
from collections import Counter, defaultdict, deque
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import config



def relabel_players(dets: List[Dict], team_map: Dict[str, str]) -> List[Dict]:
    """
    Oyuncu kayıtlarının takımını `team_map` (metin iz kimliği -> takım) ile yerinde değiştirir; top, kaleci ve
    hakem kayıtlarına dokunmaz. Gerçek hakem izleri haritada yoktur (bkz. `recluster_teams`); haritadaki izin
    "Referee" yazılı oyuncu kaydı, tespitin bir an hakem sanmasından kalmadır ve düzeltilir.
    `TEAM_CLASSIFIER_REFEREE_BY_KIT` açıkken takıma yazılan izin hakem kayıtları da oyuncu olur.
    """
    for det in dets:
        team = team_map.get(str(det.get("track_id")))
        if team is None or det.get("class_name") in (config.BALL_CLASS_NAME, "goalkeeper"):
            continue
        if det.get("class_name") == "referee":
            if not config.TEAM_CLASSIFIER_REFEREE_BY_KIT or team == "Referee":
                continue
            det["class_name"] = "player"
        det["team"] = team
    return dets


def split_track_ids(dets: List[Dict], splits: Dict[str, List[Tuple[int, int]]], frame_idx: Optional[int] = None) -> List[Dict]:
    """Bölünen izlerin kayıtlarına parçanın yeni `track_id`'sini yazar (bkz. `TeamClassifier.track_splits`)."""
    for det in dets:
        for start, new_id in splits.get(str(det.get("track_id")), ()):
            if int(det["frame_idx"] if frame_idx is None else frame_idx) >= start:
                det["track_id"] = new_id
    return dets


@functools.lru_cache(maxsize=8)
def _corner_indices(crop_h: int, crop_w: int) -> np.ndarray:
    """Kırpının dört köşe bloğunun düz piksel indeksleri (boyuta göre önbelleklenir)."""
    n_pix = crop_h * crop_w
    idx_grid = np.arange(n_pix, dtype=np.int32).reshape(crop_h, crop_w)
    c_h = min(3, max(1, crop_h // 4))
    c_w = min(3, max(1, crop_w // 4))
    corner_idx = np.concatenate([
        idx_grid[:c_h, :c_w].ravel(),
        idx_grid[:c_h, -c_w:].ravel(),
        idx_grid[-c_h:, :c_w].ravel(),
        idx_grid[-c_h:, -c_w:].ravel(),
    ])
    corner_idx.setflags(write=False)
    return corner_idx


def _count_unique_colors(pixels_cs: np.ndarray) -> int:
    """
    Benzersiz (tamsayıya yuvarlanmış) piksel sayısı. [0, 255] aralığındaki 3 kanalı tek
    bir int32 anahtarda paketleyip 1B sıralar (`np.unique(axis=0)`'dan ~25x hızlı,
    sonuç aynıdır); aralık dışı değer varsa eski yola düşer.
    """
    q = pixels_cs.astype(np.int32)
    if q.min() < 0 or q.max() > 255:
        return len(np.unique(q, axis=0))
    keys = (q[:, 0] << 16) | (q[:, 1] << 8) | q[:, 2]
    return int(np.unique(keys).size)


class TeamClassifier:
    """
    Forma rengine/desenine ve gölgeye dayanıklı temsile göre oyuncuları
    Takım A / Takım B / Hakem olarak sınıflandıran ve kalecileri savunma
    bloğuna göre takımlara eşleştiren sınıf.
    """

    FEATURE_DIM = 60  # 4 özet + 36 (r,g) hist + 16 (a,b) hist + 4 L hist

    def __init__(
        self,
        n_clusters: int = config.TEAM_CLASSIFIER_N_CLUSTERS,
        min_unique_tracks: int = config.TEAM_CLASSIFIER_MIN_UNIQUE_TRACKS,
        max_history_per_track: int = config.TEAM_COLOR_HISTORY_MAX_SAMPLES,
        color_space: str = config.TEAM_COLOR_SPACE,
        min_samples_for_lock: int = config.TEAM_CLASSIFIER_MIN_SAMPLES_FOR_LOCK,
        refresh_interval: int = getattr(config, "TEAM_CLASSIFIER_LOCK_REFRESH_INTERVAL", 5),
        vote_window: int = getattr(config, "TEAM_CLASSIFIER_VOTE_WINDOW", 7),
        max_refits: int = getattr(config, "TEAM_CLASSIFIER_MAX_REFITS", 3),
        gk_lock_min_votes: int = getattr(config, "TEAM_CLASSIFIER_GK_LOCK_MIN_VOTES", 25),
        gk_lock_min_agreement: float = getattr(config, "TEAM_CLASSIFIER_GK_LOCK_MIN_AGREEMENT", 0.8),
        gk_vote_window: int = getattr(config, "TEAM_CLASSIFIER_GK_VOTE_WINDOW", 40),
    ):
        self.n_clusters = n_clusters
        self.min_unique_tracks = min_unique_tracks
        self.max_history_per_track = max_history_per_track
        self.color_space = color_space
        self.min_samples_for_lock = max(1, min_samples_for_lock)
        self.refresh_interval = max(1, int(refresh_interval))
        self.vote_window = max(3, int(vote_window))
        self.max_refits = max(0, int(max_refits))
        self.gk_lock_min_votes = max(1, int(gk_lock_min_votes))
        self.gk_lock_min_agreement = float(gk_lock_min_agreement)
        self.gk_vote_window = max(self.gk_lock_min_votes, int(gk_vote_window))

        # Kilitlenmemiş izler için geçici ön-örnek tamponu (kilitlenince pop edilir!)
        self.color_history: Dict[int, List[np.ndarray]] = defaultdict(list)

        # track_id -> "Team A" / "Team B" / "Referee" (kararlı önbellek)
        self.team_assignment: Dict[int, str] = {}

        # Post-lock hareketli oylama ve sınırlı model rafinasyonu tamponları
        self._track_seen_count: Dict[int, int] = {}
        self._vote_history: Dict[int, Deque[str]] = {}
        self._track_feature_bank: Dict[int, np.ndarray] = {}
        self._refit_count: int = 0
        self._samples_since_fit: int = 0

        # Kaleci mekânsal eşleştirme ve kilitli çoğunluk oylaması durumu
        self._team_x_ema: Dict[str, Dict[str, float]] = {}  # uzay ("pitch"/"pixel") -> takım -> x
        self._gk_vote_history: Dict[int, Deque[str]] = {}
        self._locked_gk_tracks: set = set()

        # Video sonu yeniden kümeleme: iz -> [gözlem sayısı, örnekleme adımı, [(ışık ölçümü sırası, ton), ...]]
        self._final_samples: Dict[int, list] = {}
        self._class_counts: Dict[int, List[int]] = {}  # iz -> [bütün kutular, tespitin hakem dediği kutular]
        self._n_frames: int = 0
        self._light_log: List[np.ndarray] = []         # her LIGHT_STRIDE karede bir bütün karenin tonu
        self.team_separation: Optional[Dict] = None

        # İz bölme (TEAM_CLASSIFIER_SPLIT_TRACKS). `frame_idx`i her kareden önce çağıran günceller.
        self.frame_idx: int = 0
        self.track_splits: Dict[str, List[Tuple[int, int]]] = {}  # iz -> [(başlangıç karesi, yeni track_id), ...]
        self._split_samples: Dict[int, list] = {}  # iz -> [gözlem sayısı, [(kare, son belirsiz kare, ışık ölçümü sırası, ton), ...]]
        self._last_seen: Dict[int, int] = {}       # iz -> son gerçek kutunun karesi
        self._last_unsure: Dict[int, int] = {}     # iz -> kutunun son örtüştüğü ya da izin son kaybolduğu kare
        self._max_track_id: int = 0

        # Konumdan kaleci (TEAM_CLASSIFIER_GK_BY_POSITION): [(kare, [[iz, x, y], ...]), ...]
        self._positions: List[Tuple[int, np.ndarray]] = []

        # K-Means modeli ve küme->rol haritası
        self.kmeans: Optional[KMeans] = None
        self.is_fitted: bool = False
        self.cluster_role_map: Dict[int, str] = {}

        print(
            f"[TeamClassifier] Oluşturuldu (color_space={self.color_space}). "
            f"En az {min_unique_tracks} farklı oyuncu görülünce K-Means kümeleme "
            f"otomatik olarak devreye girecek."
        )

    # ----------------------------------------------------------------
    @staticmethod
    def _separate_jersey_foreground(
        pixels_cs: np.ndarray,
        pixels_bgr: np.ndarray,
        crop_h: int = 30,
        crop_w: int = 30,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Deterministik 3-kümeli köşe-arka-plan ayrıştırması:
        Çubuklu/parçalı formalardaki iki farklı forma renginin tek arka plan
        kümesiyle karışmasını önler.
        """
        n_pix = len(pixels_cs)
        if n_pix < 9:
            return pixels_cs, pixels_bgr

        uniq_cnt = _count_unique_colors(pixels_cs)
        if uniq_cnt < 2:
            return pixels_cs, pixels_bgr

        k_px = 3 if uniq_cnt >= 3 else 2

        corner_idx = _corner_indices(crop_h, crop_w)

        # Deterministik en-uzak-nokta başlatma (köşe medyanından başlayarak)
        centers = np.empty((k_px, 3), dtype=np.float32)
        centers[0] = np.median(pixels_cs[corner_idx], axis=0)
        d_min = np.sum((pixels_cs - centers[0]) ** 2, axis=1)
        centers[1] = pixels_cs[int(np.argmax(d_min))]
        if k_px == 3:
            d1 = np.sum((pixels_cs - centers[1]) ** 2, axis=1)
            d_min = np.minimum(d_min, d1)
            centers[2] = pixels_cs[int(np.argmax(d_min))]

        # Kanal bazlı (3, n) görünüm: (n, k, 3) yayınlama (broadcast) geçicisi yerine
        # her merkez için ((d0²+d1²)+d2²) toplamı; eski np.sum(axis=2) ile aynı sırada.
        ch0, ch1, ch2 = (np.ascontiguousarray(pixels_cs[:, c]) for c in range(3))
        dists = np.empty((k_px, n_pix), dtype=np.float32)

        labels = np.zeros(n_pix, dtype=np.int32)
        for _ in range(6):
            for c_i in range(k_px):
                d0 = ch0 - centers[c_i, 0]
                d1 = ch1 - centers[c_i, 1]
                d2 = ch2 - centers[c_i, 2]
                dists[c_i] = d0 * d0 + d1 * d1 + d2 * d2
            new_labels = np.argmin(dists, axis=0)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for c_i in range(k_px):
                cm = labels == c_i
                cnt = int(np.count_nonzero(cm))
                if cnt:
                    # np.mean'in yaptığı işlemin aynısı (float32 toplam / adet), sarmalayıcı yükü olmadan
                    centers[c_i] = np.add.reduce(pixels_cs[cm], axis=0) / cnt

        corner_labels = labels[corner_idx]
        corner_counts = np.bincount(corner_labels, minlength=k_px)
        bg_primary = int(np.argmax(corner_counts))
        bg_mask = labels == bg_primary

        if k_px == 3:
            for c_i in range(k_px):
                if c_i != bg_primary and corner_counts[c_i] >= 0.30 * len(corner_idx):
                    cand_bg = bg_mask | (labels == c_i)
                    if int((~cand_bg).sum()) >= max(30, int(0.15 * n_pix)):
                        bg_mask = cand_bg

        fg_mask = ~bg_mask
        if int(fg_mask.sum()) < max(25, int(0.08 * n_pix)):
            return pixels_cs, pixels_bgr

        fg_cs = pixels_cs[fg_mask]
        fg_bgr = pixels_bgr[fg_mask]

        # Köşeler çim yeşiliyse, kenarlardan sızan artık yeşil pikselleri temizle
        corner_bgr = pixels_bgr[corner_idx]
        c_med_bgr = np.median(corner_bgr, axis=0)
        corners_are_green = (c_med_bgr[1] > c_med_bgr[2] + 15.0) and (c_med_bgr[1] > c_med_bgr[0] + 15.0)
        if corners_are_green:
            green_fg = (fg_bgr[:, 1] > fg_bgr[:, 2] + 20.0) & (fg_bgr[:, 1] > fg_bgr[:, 0] + 20.0)
            non_green = ~green_fg
            if int(non_green.sum()) >= max(20, int(0.25 * len(fg_bgr))):
                fg_cs = fg_cs[non_green]
                fg_bgr = fg_bgr[non_green]

        return fg_cs, fg_bgr

    # ----------------------------------------------------------------
    @staticmethod
    def _tone_feature(mean_lab: np.ndarray) -> np.ndarray:
        """
        Ortalama LAB renginden [log parlaklık, a, b] özelliği. Gölge a ve b'yi de
        küçülttüğü için ton parlaklığa bölünür; +40 koyu piksel gürültüsünü bastırır,
        160 orta parlaklıkta (L=120) ölçeği 1 yapar. İndeks 0 parlaklık sırasını korur.
        """
        lum, a, b = (float(v) for v in mean_lab)
        scale = 160.0 / (lum + 40.0)
        return np.array([
            config.TEAM_CLASSIFIER_LUMA_WEIGHT * np.log((lum + 10.0) / 10.0),
            (a - 128.0) * scale,
            (b - 128.0) * scale,
        ], dtype=np.float32)

    # ----------------------------------------------------------------
    def extract_jersey_color(
        self, frame: np.ndarray, bbox: List[float], tone: Optional[bool] = None
    ) -> Optional[np.ndarray]:
        """
        Bir oyuncunun bounding box'ından forma görünüm betimleyicisi çıkarır.

        `tone` (verilmezse `TEAM_CLASSIFIER_TONE_FEATURE`) açıkken: ön planın ortalama rengi
        (3 boyut, bkz. `_tone_feature`). Histogram, nötr renkleri (beyaz/gri) tam kutu sınırında
        böldüğü için beyaz forma açık maviyle karışıyordu.

        Kapalıyken 60 boyutlu (float32) eski betimleyici:
          - [0..3]: Gölge ölçekli ortalama parlaklık L (indeks 0 -> Team A/B sırası),
                    ortalama normalize r, g ve parlaklık yayılımı
          - [4..39]: 6x6 2B normalize RGB (r, g) kromatik histogram (parçalı/çubuklu + gölgeye dayanıklı)
          - [40..55]: 4x4 2B LAB (a, b) kromatik histogram
          - [56..59]: 4 kutulu normalize parlaklık (L) dağılımı (akromatik beyaz/siyah ayrımı için)
        """
        if tone is None:
            tone = config.TEAM_CLASSIFIER_TONE_FEATURE
        x1, y1, x2, y2 = map(int, bbox)
        h, w = frame.shape[:2]

        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)

        box_height = y2 - y1
        box_width = x2 - x1

        if box_height < 10 or box_width < 10:
            return None

        crop_y1 = y1 + int(box_height * config.JERSEY_CROP_TOP_RATIO)
        crop_y2 = y1 + int(box_height * config.JERSEY_CROP_BOTTOM_RATIO)
        crop_x1 = x1 + int(box_width * config.JERSEY_CROP_LEFT_RATIO)
        crop_x2 = x1 + int(box_width * config.JERSEY_CROP_RIGHT_RATIO)

        jersey_crop_bgr = frame[crop_y1:crop_y2, crop_x1:crop_x2]
        if jersey_crop_bgr.size == 0:
            return None

        jersey_crop_bgr = cv2.resize(jersey_crop_bgr, (30, 30), interpolation=cv2.INTER_AREA)
        jersey_crop_lab = cv2.cvtColor(jersey_crop_bgr, cv2.COLOR_BGR2LAB)

        pixels_bgr = jersey_crop_bgr.reshape(-1, 3).astype(np.float32)
        pixels_lab = jersey_crop_lab.reshape(-1, 3).astype(np.float32)
        pixels_cs = pixels_lab if self.color_space.upper() == "LAB" else pixels_bgr

        if tone:
            if float(np.linalg.norm(pixels_lab.std(axis=0))) < config.TEAM_CLASSIFIER_MIN_CROP_CONTRAST:
                return None  # boş kutu: yalnız çim, renk kümelerini bozar

        _, fg_bgr = self._separate_jersey_foreground(pixels_cs, pixels_bgr, 30, 30)
        # Ayrılmış ön plan pikselleri için karşılık gelen LAB değerlerini hesapla
        if len(fg_bgr) == len(pixels_bgr):
            fg_lab = pixels_lab
        else:
            fg_lab = cv2.cvtColor(
                np.clip(fg_bgr, 0, 255).astype(np.uint8).reshape(-1, 1, 3),
                cv2.COLOR_BGR2LAB,
            ).reshape(-1, 3).astype(np.float32)

        if tone and len(fg_lab):
            return self._tone_feature(fg_lab.mean(axis=0))

        n_fg = float(len(fg_bgr))
        if n_fg <= 0:
            return None

        # 1) Parlaklık L [0..1]
        if self.color_space.upper() == "LAB":
            l_norm = np.clip(fg_lab[:, 0] / 255.0, 0.0, 0.9999)
        else:
            l_norm = np.clip(fg_bgr.mean(axis=1) / 255.0, 0.0, 0.9999)

        # 2) Gölge-değişmez normalize RGB (r, g) kromatiklik
        rgb_sum = fg_bgr[:, 2] + fg_bgr[:, 1] + fg_bgr[:, 0] + 1e-3
        r_ch = np.clip(fg_bgr[:, 2] / rgb_sum, 0.0, 0.9999)
        g_ch = np.clip(fg_bgr[:, 1] / rgb_sum, 0.0, 0.9999)

        r_bin = (r_ch * 6.0).astype(np.int32)
        g_bin = (g_ch * 6.0).astype(np.int32)
        rg_hist = (np.bincount(r_bin * 6 + g_bin, minlength=36).astype(np.float32) / n_fg) * 1.20

        # 3) LAB (a, b) 4x4 histogram [64..192]
        a_norm = np.clip((fg_lab[:, 1] - 64.0) / 128.0, 0.0, 0.9999)
        b_norm = np.clip((fg_lab[:, 2] - 64.0) / 128.0, 0.0, 0.9999)
        a_bin = (a_norm * 4.0).astype(np.int32)
        b_bin = (b_norm * 4.0).astype(np.int32)
        ab_hist = (np.bincount(a_bin * 4 + b_bin, minlength=16).astype(np.float32) / n_fg) * 0.15

        # 4) 4 kutulu normalize parlaklık dağılımı (akromatik beyaz/siyah ayrımı için)
        l_bin = (l_norm * 4.0).astype(np.int32)
        l_hist = (np.bincount(l_bin, minlength=4).astype(np.float32) / n_fg) * 0.25

        # 5) Özet özellikler (indeks 0: ölçekli ortalama parlaklık)
        summary = np.array([
            float(l_norm.mean()) * 0.25,
            float(r_ch.mean()) * 0.60,
            float(g_ch.mean()) * 0.60,
            float(l_norm.std()) * 0.15,
        ], dtype=np.float32)

        return np.concatenate([summary, rg_hist, ab_hist, l_hist]).astype(np.float32)

    # ----------------------------------------------------------------
    def _collect_sample(self, track_id: int, color: np.ndarray):
        """Bir oyuncunun renk/görünüm betimleyicisini ön-örnek geçmişine ekler."""
        if self.is_fitted and track_id not in self.color_history:
            max_unlocked = int(getattr(config, "TEAM_COLOR_HISTORY_MAX_UNLOCKED_TRACKS", 512))
            if max_unlocked > 0:
                while len(self.color_history) >= max_unlocked:
                    oldest_tid = next(iter(self.color_history))
                    self.color_history.pop(oldest_tid, None)
        history = self.color_history[track_id]
        history.append(color)
        if len(history) > self.max_history_per_track:
            history.pop(0)

    # ----------------------------------------------------------------
    def _store_track_feature_bank(self, track_id: int, feat: np.ndarray):
        """Model rafinasyonu için track başına sınırlı EMA özellik bankasını günceller."""
        max_bank = int(getattr(config, "TEAM_CLASSIFIER_MAX_FEATURE_BANK", 512))
        if track_id in self._track_feature_bank:
            prev = self._track_feature_bank[track_id]
            if prev.shape == feat.shape:
                self._track_feature_bank[track_id] = (0.7 * prev + 0.3 * feat).astype(np.float64)
            else:
                self._track_feature_bank[track_id] = feat.astype(np.float64)
        else:
            if max_bank > 0 and len(self._track_feature_bank) >= max_bank:
                oldest_tid = next(iter(self._track_feature_bank))
                self._track_feature_bank.pop(oldest_tid, None)
            self._track_feature_bank[track_id] = feat.astype(np.float64)

    # ----------------------------------------------------------------
    def _record_vote_and_maybe_update(self, track_id: int, pred_label: str):
        """Kilitli iz için hareketli çoğunluk oylaması penceresini günceller."""
        max_votes = int(getattr(config, "TEAM_CLASSIFIER_MAX_TRACKED_VOTES", 2048))
        if track_id not in self._vote_history:
            if max_votes > 0 and len(self._vote_history) >= max_votes:
                oldest_tid = next(iter(self._vote_history))
                self._vote_history.pop(oldest_tid, None)
            self._vote_history[track_id] = deque(maxlen=self.vote_window)

        votes = self._vote_history[track_id]
        votes.append(pred_label)

        if len(votes) >= self.min_samples_for_lock:
            counts = Counter(votes)
            top_label, top_cnt = counts.most_common(1)[0]
            min_agree = float(getattr(config, "TEAM_CLASSIFIER_VOTE_MIN_AGREEMENT", 0.6))
            if (
                top_label != self.team_assignment.get(track_id)
                and (top_cnt / len(votes)) >= min_agree
                and top_cnt >= self.min_samples_for_lock
            ):
                self.team_assignment[track_id] = top_label

    # ----------------------------------------------------------------
    def _get_average_color(self, track_id: int) -> Optional[np.ndarray]:
        """Bir track_id için biriken örneklerin ortalamasını float64 döndürür."""
        history = self.color_history.get(track_id)
        if not history:
            return None
        return np.mean(history, axis=0).astype(np.float64)

    # ----------------------------------------------------------------
    def _predict_cluster(self, feat: np.ndarray) -> int:
        """
        Tek örnek için en yakın küme merkezinin indeksi. `KMeans.predict([x])` ile
        aynı kararı verir; ancak her çağrıdaki sklearn girdi doğrulama yükü
        (~0.1 ms/çağrı, karede onlarca kez) olmadan.
        """
        diff = self.kmeans.cluster_centers_ - np.asarray(feat, dtype=np.float64)
        return int(np.argmin(np.einsum("ij,ij->i", diff, diff)))

    # ----------------------------------------------------------------
    def _try_fit_kmeans(self):
        """
        Yeterli sayıda farklı oyuncudan örnek toplandıysa global K-Means modelini
        eğitir ve küme->rol eşlemesini (Team A / Team B / Referee) belirler.
        """
        if self.is_fitted:
            return

        if len(self.color_history) < self.min_unique_tracks:
            return

        track_ids = list(self.color_history.keys())
        feature_matrix = np.array([self._get_average_color(tid) for tid in track_ids], dtype=np.float64)

        print(
            f"[TeamClassifier] {len(track_ids)} farklı oyuncudan yeterli renk örneği "
            f"toplandı. K-Means(n_clusters={self.n_clusters}) eğitiliyor..."
        )

        self.kmeans = KMeans(n_clusters=self.n_clusters, n_init=10, random_state=42)
        cluster_labels = self.kmeans.fit_predict(feature_matrix)

        unique, counts = np.unique(cluster_labels, return_counts=True)
        cluster_sizes = dict(zip(unique.tolist(), counts.tolist()))

        def _cluster_brightness(cluster_idx: int) -> float:
            center = self.kmeans.cluster_centers_[cluster_idx]
            return float(center[0])

        if self.n_clusters == 2:
            if len(cluster_sizes) < 2:
                print("[TeamClassifier] UYARI: Renk örnekleri en az 2 kümeye ayrışamadı; daha fazla veri bekleniyor.")
                return
            clusters_by_brightness = sorted(cluster_sizes.keys(), key=_cluster_brightness)
            self.cluster_role_map = {
                clusters_by_brightness[0]: "Team A",
                clusters_by_brightness[1]: "Team B",
            }
        else:
            if len(cluster_sizes) < 2:
                print("[TeamClassifier] UYARI: Renk örnekleri yeterli kümeye ayrışamadı; daha fazla veri bekleniyor.")
                return

            referee_cluster = min(cluster_sizes, key=cluster_sizes.get)
            other_sizes = [s for c, s in cluster_sizes.items() if c != referee_cluster]
            avg_other_size = sum(other_sizes) / len(other_sizes) if other_sizes else 0

            if avg_other_size > 0 and cluster_sizes[referee_cluster] >= avg_other_size * config.TEAM_CLASSIFIER_REFEREE_SIZE_RATIO_THRESHOLD:
                print(
                    f"\n[TeamClassifier] UYARI: En küçük küme ({cluster_sizes[referee_cluster]} oyuncu) "
                    f"diğer kümelere ({other_sizes}) göre yeterince küçük DEĞİL. Bu, görüntüde GERÇEK bir "
                    f"hakem grubu OLMAYABİLECEĞİNİ gösteriyor -- K-Means muhtemelen sadece kusurlu bir "
                    f"renk ayrımı yaptı ve bazı GERÇEK OYUNCULARI yanlışlıkla 'Hakem' etiketleyecek.\n"
                    f"                 Eğer görüntüde net, ayırt edici renkli bir hakem YOKSA, "
                    f"config.py içinde şunu ayarla: TEAM_CLASSIFIER_ASSUME_REFEREE_PRESENT = False\n"
                )

            remaining_clusters = [c for c in cluster_sizes if c != referee_cluster]
            remaining_clusters.sort(key=_cluster_brightness)

            if len(remaining_clusters) < 2:
                clusters_by_brightness = sorted(cluster_sizes.keys(), key=_cluster_brightness)
                self.cluster_role_map = {
                    clusters_by_brightness[0]: "Team A",
                    clusters_by_brightness[1]: "Team B",
                }
            else:
                self.cluster_role_map = {
                    remaining_clusters[0]: "Team A",
                    remaining_clusters[1]: "Team B",
                    referee_cluster: "Referee",
                }

        print(f"[TeamClassifier] Küme boyutları: {cluster_sizes} -> Rol eşlemesi: {self.cluster_role_map}")

        for tid, label, feat in zip(track_ids, cluster_labels, feature_matrix):
            role = self.cluster_role_map[int(label)]
            self.team_assignment[tid] = role
            self._store_track_feature_bank(tid, feat)
            self._vote_history[tid] = deque([role], maxlen=self.vote_window)
            self._track_seen_count[tid] = 0
            self.color_history.pop(tid, None)

        self.is_fitted = True
        self._samples_since_fit = 0

    # ----------------------------------------------------------------
    def _maybe_refit_kmeans(self):
        """
        Maç başında çarpık/gölgeli ilk örneklerle eğitilmiş K-Means merkezlerini,
        yeni ve taze oyuncu örnekleri geldikçe sınırlı sayıda rafine eder.
        Küme rolleri minimum merkez mesafesi permütasyonu ile hizalanır, böylece
        'Team A' / 'Team B' kimlikleri sahne kesmeleri veya maç boyunca ters dönmez.
        """
        if not self.is_fitted or self.kmeans is None or self._refit_count >= self.max_refits:
            return
        min_bank = max(self.min_unique_tracks + 4, int(self.min_unique_tracks * 1.4))
        if len(self._track_feature_bank) < min_bank:
            return
        if self._samples_since_fit < max(6, self.min_unique_tracks // 2):
            return

        tids = list(self._track_feature_bank.keys())
        mat = np.array([self._track_feature_bank[tid] for tid in tids], dtype=np.float64)
        if mat.ndim != 2 or mat.shape[0] < self.n_clusters or mat.shape[1] != self.kmeans.cluster_centers_.shape[1]:
            return

        new_km = KMeans(n_clusters=self.n_clusters, n_init=10, random_state=42)
        new_labels = new_km.fit_predict(mat)
        if len(np.unique(new_labels)) < self.n_clusters:
            return

        old_centers = self.kmeans.cluster_centers_
        new_centers = new_km.cluster_centers_

        # Eski ve yeni küme merkezlerini minimum toplam Öklid mesafesiyle eşle
        best_perm = tuple(range(self.n_clusters))
        best_dist = float("inf")
        for perm in itertools.permutations(range(self.n_clusters)):
            d = sum(
                float(np.linalg.norm(new_centers[c] - old_centers[perm[c]]))
                for c in range(self.n_clusters)
            )
            if d < best_dist:
                best_dist = d
                best_perm = perm

        new_role_map = {
            c: self.cluster_role_map.get(best_perm[c], f"Cluster_{c}")
            for c in range(self.n_clusters)
        }
        self.kmeans = new_km
        self.cluster_role_map = new_role_map

        # Mevcut kilitli izleri güncellenmiş karar sınırına göre yeniden değerlendir
        for tid, cl_idx in zip(tids, new_labels):
            if tid in self._locked_gk_tracks:
                continue
            if tid in self.team_assignment:
                cur_role = self.team_assignment[tid]
                if cur_role not in ("Team A", "Team B", "Referee"):
                    continue
                new_role = self.cluster_role_map[int(cl_idx)]
                self._record_vote_and_maybe_update(tid, new_role)

        self._refit_count += 1
        self._samples_since_fit = 0

    # ----------------------------------------------------------------
    @staticmethod
    def _det_x(det: Dict, space: str) -> Optional[float]:
        """Tespitin yatay konumu: 'pitch' -> saha metresi (pitch_x), 'pixel' -> kutu merkezi."""
        if space == "pitch":
            v = det.get("pitch_x")
            if v is None:
                return None
            v = float(v)
            return v if np.isfinite(v) else None
        bbox = det.get("bbox")
        if bbox is None or len(bbox) < 4:
            return None
        return 0.5 * (float(bbox[0]) + float(bbox[2]))

    def _team_xs(self, dets: List[Dict], team_label: str, space: str) -> List[float]:
        xs = (self._det_x(d, space) for d in dets if d.get("team") == team_label)
        return sorted(x for x in xs if x is not None)

    def _update_team_spatial_ema(self, outfield_dets: List[Dict]):
        """
        Her iki takımın saha oyuncuları birlikte görüldüğünde yatay x EMA'sını
        günceller. Saha metresi ve piksel uzayları ayrı tutulur: dönen kamerada
        piksel x kayar, saha metresi kaymaz.
        """
        alpha = float(getattr(config, "TEAM_CLASSIFIER_GK_X_EMA_ALPHA", 0.15))
        for space in ("pitch", "pixel"):
            xs_a = self._team_xs(outfield_dets, "Team A", space)
            xs_b = self._team_xs(outfield_dets, "Team B", space)
            if not xs_a or not xs_b:
                continue
            ema = self._team_x_ema.setdefault(space, {})
            for team_label, xs in (("Team A", xs_a), ("Team B", xs_b)):
                cur_mean = float(np.mean(xs))
                if team_label not in ema:
                    ema[team_label] = cur_mean
                else:
                    ema[team_label] = (1.0 - alpha) * ema[team_label] + alpha * cur_mean

    # ----------------------------------------------------------------
    def _resolve_goalkeeper_team(
        self,
        gk_det: Dict,
        outfield_dets: List[Dict],
    ) -> str:
        """
        Model eğitilmiş ve saha oyuncuları yatayda yeterince ayrışmışsa kaleciyi
        en yakın savunma bloğunun takımıyla eşleştirir; aksi halde geçici 'Goalkeeper' döner.
        Kalibrasyon varsa saha metresi, yoksa piksel konumu kullanılır.
        """
        if not self.is_fitted:
            return "Goalkeeper"

        min_seps = {
            "pitch": float(getattr(config, "TEAM_CLASSIFIER_GK_MIN_SEPARATION_M", 5.0)),
            "pixel": float(getattr(config, "TEAM_CLASSIFIER_GK_MIN_SEPARATION_PX", 40.0)),
        }
        for space in ("pitch", "pixel"):
            gk_x = self._det_x(gk_det, space)
            ema = self._team_x_ema.get(space, {})
            if gk_x is None or "Team A" not in ema or "Team B" not in ema:
                continue

            ema_a = ema["Team A"]
            ema_b = ema["Team B"]
            xs_a = self._team_xs(outfield_dets, "Team A", space)
            xs_b = self._team_xs(outfield_dets, "Team B", space)

            # Savunma bloğu merkezi: soldaki takımın en derin %50'si, sağdaki takımın en derin %50'si
            if ema_a <= ema_b:
                cur_a = float(np.mean(xs_a[:max(1, (len(xs_a) + 1) // 2)])) if xs_a else ema_a
                cur_b = float(np.mean(xs_b[len(xs_b) // 2:])) if xs_b else ema_b
            else:
                cur_a = float(np.mean(xs_a[len(xs_a) // 2:])) if xs_a else ema_a
                cur_b = float(np.mean(xs_b[:max(1, (len(xs_b) + 1) // 2)])) if xs_b else ema_b

            block_a = 0.5 * cur_a + 0.5 * ema_a if xs_a else ema_a
            block_b = 0.5 * cur_b + 0.5 * ema_b if xs_b else ema_b

            min_sep = min_seps[space]
            if abs(block_a - block_b) < min_sep and abs(ema_a - ema_b) < min_sep:
                return "Goalkeeper"
            return "Team A" if abs(gk_x - block_a) <= abs(gk_x - block_b) else "Team B"

        return "Goalkeeper"

    # ----------------------------------------------------------------
    def assign_teams(self, tracked_players: List[Dict], frame: np.ndarray) -> List[Dict]:
        """
        Bir karedeki takip edilmiş oyuncu listesini alır, her birine "team"
        alanını doldurup geri döndürür (`det["class_name"]` asla değiştirilmez).
        """
        gk_dets: List[Dict] = []
        outfield_dets: List[Dict] = []
        split_on = config.TEAM_CLASSIFIER_FINAL_RECLUSTER and config.TEAM_CLASSIFIER_SPLIT_TRACKS
        if config.TEAM_CLASSIFIER_FINAL_RECLUSTER:
            if config.TEAM_CLASSIFIER_GK_BY_POSITION and self._n_frames % config.TEAM_CLASSIFIER_GK_POS_STRIDE == 0:
                self._note_positions(tracked_players)
            self._note_light_and_classes(tracked_players, frame)
        if split_on:
            self._note_unsure_tracks(tracked_players)

        for det in tracked_players:
            track_id = det.get("track_id")
            if track_id is None:
                continue

            cls_name = det.get("class_name")
            if config.USES_FINE_TUNED_FOOTBALL_MODEL:
                if cls_name == "referee":
                    det["team"] = "Referee"
                    self.team_assignment[track_id] = "Referee"
                    self.color_history.pop(track_id, None)
                    continue
                if cls_name == "goalkeeper":
                    self.color_history.pop(track_id, None)
                    gk_dets.append(det)
                    continue
            elif cls_name == "goalkeeper":
                self.color_history.pop(track_id, None)
                gk_dets.append(det)
                continue

            outfield_dets.append(det)
            # Takibin yalnız tahmin ettiği kutuda oyuncu görülmedi: rengi arka plandır, ağırlığa da girmez
            if config.TEAM_CLASSIFIER_FINAL_RECLUSTER and not det.get("is_predicted"):
                self._collect_final_sample(track_id, frame, det["bbox"])
                if split_on:
                    self._collect_split_sample(track_id, frame, det["bbox"])

            # --- 1) ÖNBELLEK KONTROLÜ + PERİYODİK YENİLEME / ÇOĞUNLUK OYLAMASI ---
            if track_id in self.team_assignment:
                seen = self._track_seen_count.get(track_id, 0) + 1
                self._track_seen_count[track_id] = seen

                if (
                    self.is_fitted
                    and self.kmeans is not None
                    and (seen % self.refresh_interval == 0)
                ):
                    color = self.extract_jersey_color(frame, det["bbox"])
                    if color is not None:
                        self._store_track_feature_bank(track_id, color)
                        self._samples_since_fit += 1
                        feat = color.astype(np.float64)
                        if feat.shape[0] == self.kmeans.cluster_centers_.shape[1]:
                            pred_cluster = self._predict_cluster(feat)
                            pred_label = self.cluster_role_map[pred_cluster]
                            self._record_vote_and_maybe_update(track_id, pred_label)
                            self._maybe_refit_kmeans()

                det["team"] = self.team_assignment[track_id]
                continue

            # --- 2) Henüz sabitlenmediyse bu karedeki forma betimleyicisini çıkar ve geçmişe ekle ---
            color = self.extract_jersey_color(frame, det["bbox"])
            if color is not None:
                self._collect_sample(track_id, color)
                self._samples_since_fit += 1

            # --- 3) Henüz kesin karar yoksa, model fit edilmeye hazır mı diye dene ---
            self._try_fit_kmeans()

            if track_id in self.team_assignment:
                det["team"] = self.team_assignment[track_id]
            elif self.is_fitted:
                avg_color = self._get_average_color(track_id)
                if avg_color is not None:
                    predicted_cluster = self._predict_cluster(avg_color)
                    label = self.cluster_role_map[predicted_cluster]
                    det["team"] = label
                    history = self.color_history.get(track_id)
                    if history is not None and len(history) >= self.min_samples_for_lock:
                        self.team_assignment[track_id] = label
                        self._store_track_feature_bank(track_id, avg_color)
                        self._vote_history[track_id] = deque([label], maxlen=self.vote_window)
                        self._track_seen_count[track_id] = 0
                        self.color_history.pop(track_id, None)
                        self._maybe_refit_kmeans()
                else:
                    det["team"] = None
            else:
                det["team"] = None

        # Aynı kare içinde K-Means ilk kez fit edildiyse, döngünün başındaki
        # oyuncuların etiketlerini de yeni dolan team_assignment'tan tamamla.
        if self.is_fitted:
            for det in outfield_dets:
                if det.get("team") is None:
                    tid = det.get("track_id")
                    if tid in self.team_assignment:
                        det["team"] = self.team_assignment[tid]

        # Takım savunma/saha içi yatay konum EMA'larını güncelle ve kalecileri çoğunluk oyuyla kilitle
        self._update_team_spatial_ema(outfield_dets)
        for det in gk_dets:
            tid = det.get("track_id")
            if tid is not None and tid in self._locked_gk_tracks and tid in self.team_assignment:
                det["team"] = self.team_assignment[tid]
                continue

            matched = self._resolve_goalkeeper_team(det, outfield_dets)
            if tid is None:
                det["team"] = matched
                continue

            if matched in ("Team A", "Team B"):
                votes = self._gk_vote_history.get(tid)
                if votes is None:
                    votes = deque(maxlen=self.gk_vote_window)
                    self._gk_vote_history[tid] = votes
                votes.append(matched)

                if len(votes) >= self.gk_lock_min_votes:
                    top_label, top_cnt = Counter(votes).most_common(1)[0]
                    if (
                        top_label in ("Team A", "Team B")
                        and (top_cnt / len(votes)) >= self.gk_lock_min_agreement
                    ):
                        self.team_assignment[tid] = top_label
                        self._locked_gk_tracks.add(tid)
                        self._gk_vote_history.pop(tid, None)
                        det["team"] = top_label
                        continue

            det["team"] = "Goalkeeper"

        return tracked_players

    # ----------------------------------------------------------------
    def get_team_map(self) -> Dict[int, str]:
        """
        Bilinen tüm track_id -> team eşlemelerini döndürür. Henüz min_samples_for_lock
        eşiğini doldurmamış ama model fit edilmiş track'leri de predict ederek ekler.
        """
        team_map = dict(self.team_assignment)
        if self.is_fitted and self.kmeans is not None:
            for track_id in self.color_history:
                if track_id not in team_map:
                    avg_color = self._get_average_color(track_id)
                    if avg_color is not None:
                        predicted_cluster = self._predict_cluster(avg_color)
                        team_map[track_id] = self.cluster_role_map[predicted_cluster]
        return team_map

    # ----------------------------------------------------------------
    def _note_light_and_classes(self, dets: List[Dict], frame: np.ndarray):
        """Video sonu kümelemesi için karenin ışığını (seyrek) ve izlerin kaç kez hakem sanıldığını not eder."""
        if self._n_frames % config.TEAM_CLASSIFIER_LIGHT_STRIDE == 0:
            small = np.ascontiguousarray(frame[::10, ::10])
            self._light_log.append(self._tone_feature(cv2.cvtColor(small, cv2.COLOR_BGR2LAB).reshape(-1, 3).mean(axis=0)))
        self._n_frames += 1
        for det in dets:
            if det.get("track_id") is not None:
                counts = self._class_counts.setdefault(det["track_id"], [0, 0])
                counts[0] += 1
                counts[1] += det.get("class_name") == "referee"

    def _is_referee_track(self, track_id: int) -> bool:
        """
        Kutularının çoğuna tespit "hakem" dediyse hakemdir. Tek bir yanlış hakem tespiti canlı etiketi kalıcı
        "Referee" yapabildiğinden canlı etikete yalnız tespit hiç hakem demediyse (renk kümesi dediyse) uyulur.
        """
        n_boxes, n_referee = self._class_counts.get(track_id, (0, 0))
        if n_referee:
            return n_referee >= 0.5 * n_boxes
        return self.team_assignment.get(track_id) == "Referee"

    def _light_groups(self) -> np.ndarray:
        """Işık ölçümlerini benzer ışığa göre gruplar (ölçüm -> grup); grup bir zaman aralığı olmak zorunda değildir."""
        log = np.array(self._light_log)
        step = len(log) // 1000 + 1  # uzun maçta bellek: en çok ~1000 ölçüm gruplanır
        if len(log[::step]) < 2:
            return np.zeros(max(len(log), 1), dtype=int)
        labels = AgglomerativeClustering(
            n_clusters=None, linkage="average", distance_threshold=config.TEAM_CLASSIFIER_LIGHT_CHANGE
        ).fit_predict(log[::step])
        return labels[np.arange(len(log)) // step]

    # ----------------------------------------------------------------
    def _note_positions(self, dets: List[Dict]):
        """Oyuncuların saha konumunu not eder; çoğu saha dışına düşüyorsa kalibrasyona güvenilmez, kare atlanır."""
        seen = [d for d in dets if d.get("track_id") is not None and not d.get("is_predicted")
                and d.get("class_name") != "referee"]
        rows = [(d["track_id"], d["pitch_x"], d["pitch_y"]) for d in seen
                if d.get("on_pitch") and d.get("pitch_x") is not None]
        if len(rows) >= max(config.TEAM_CLASSIFIER_GK_MIN_PLAYERS, 0.7 * len(seen)):
            self._positions.append((self.frame_idx, np.array(rows, dtype=np.float64)))

    def _keepers_by_position(self, team_map: Dict[str, str], odd_kit: set) -> Dict[str, str]:
        """
        Forması iki takıma da uymayan (`odd_kit`) ve göründüğü karelerin çoğunda bir kalenin önündeki en geri kişi
        olan izi, o kaleyi savunan takıma yazar. Savunan takım: çevredeki karelerde ortalaması o kaleye yakın olan.
        """
        n_seen: Counter = Counter()
        hits: Dict[Tuple[str, int], List[int]] = defaultdict(list)  # (iz, kale: 0 sol / 1 sağ) -> kareler
        votes = []  # (kare, Team A solda mı)
        for frame_idx, rows in self._positions:
            ids = []
            for tid in rows[:, 0]:
                part = str(int(tid))
                for start, new_id in self.track_splits.get(part, ()):
                    if frame_idx >= start:
                        part = str(new_id)
                ids.append(part)
            n_seen.update(ids)
            x, y = rows[:, 1], rows[:, 2]
            field = np.ones(len(ids), dtype=bool)
            for end, depth in enumerate((x, config.PITCH_LENGTH_M - x)):
                i = int(depth.argmin())
                if (depth[i] <= config.TEAM_CLASSIFIER_GK_MAX_DEPTH_M
                        and abs(y[i] - config.PITCH_WIDTH_M / 2) <= config.TEAM_CLASSIFIER_GK_MAX_DEPTH_M):
                    hits[ids[i], end].append(frame_idx)
                    field[i] = False
            teams = np.array([team_map.get(i) for i in ids], dtype=object)
            xs_a, xs_b = x[field & (teams == "Team A")], x[field & (teams == "Team B")]
            if len(xs_a) and len(xs_b):
                votes.append((frame_idx, xs_a.mean() < xs_b.mean()))

        keepers: Dict[str, str] = {}
        vote_frames, a_left = np.array([v[0] for v in votes]), np.array([v[1] for v in votes])
        for (tid, end), frames in hits.items():
            if (tid not in odd_kit or n_seen[tid] < config.TEAM_CLASSIFIER_GK_MIN_SAMPLES
                    or len(frames) < config.TEAM_CLASSIFIER_GK_LOCK_MIN_AGREEMENT * n_seen[tid]):
                continue
            # Devre arasında kaleler değişir: yalnız izin çevresindeki karelere bakılır
            near = np.abs(vote_frames - np.clip(vote_frames, frames[0], frames[-1])) <= config.TEAM_CLASSIFIER_GK_SIDE_WINDOW
            share = float(a_left[near].mean()) if near.any() else 0.5
            if abs(share - 0.5) >= config.TEAM_CLASSIFIER_GK_SIDE_MARGIN:
                keepers[tid] = "Team A" if (share > 0.5) == (end == 0) else "Team B"
        return keepers

    # ----------------------------------------------------------------
    def _final_tone(self, frame: np.ndarray, bbox: List[float]) -> Optional[np.ndarray]:
        """Video sonu kümelemesinin ton örneği; parlaklık `TEAM_CLASSIFIER_FINAL_LUMA_GAIN` ile ağırlıklanır."""
        feat = self.extract_jersey_color(frame, bbox, tone=True)
        gain = config.TEAM_CLASSIFIER_FINAL_LUMA_GAIN
        if feat is None or gain == 1.0:
            return feat
        return feat * np.array([gain, 1.0, 1.0], dtype=np.float32)

    def _collect_final_sample(self, track_id: int, frame: np.ndarray, bbox: List[float]):
        """Video sonu kümelemesi için izden seyrek ve üst sınırlı ton örneği biriktirir."""
        rec = self._final_samples.setdefault(
            track_id, [0, max(1, int(config.TEAM_CLASSIFIER_FINAL_SAMPLE_STRIDE)), []]
        )
        rec[0] += 1
        if (rec[0] - 1) % rec[1]:
            return
        feat = self._final_tone(frame, bbox)
        if feat is None:
            return
        rec[2].append((len(self._light_log) - 1, feat))
        if len(rec[2]) > config.TEAM_CLASSIFIER_FINAL_MAX_SAMPLES:
            del rec[2][1::2]  # bütün maça yayılı kalsın: yarısını at, adımı ikiye katla
            rec[1] *= 2

    # ----------------------------------------------------------------
    def _note_unsure_tracks(self, dets: List[Dict]):
        """Takip numarasının başkasına kayabileceği anları not eder: kutu örtüşmesi ya da izin kaybolup dönmesi."""
        dets = [d for d in dets if d.get("track_id") is not None]
        if not dets:
            return
        x1, y1, x2, y2 = np.array([d["bbox"] for d in dets], dtype=np.float64).T
        inter = (np.clip(np.minimum(x2[:, None], x2) - np.maximum(x1[:, None], x1), 0, None)
                 * np.clip(np.minimum(y2[:, None], y2) - np.maximum(y1[:, None], y1), 0, None))
        area = np.maximum((x2 - x1) * (y2 - y1), 1.0)
        overlap = inter / np.minimum(area[:, None], area)
        np.fill_diagonal(overlap, 0.0)
        for det, unsure in zip(dets, overlap.max(axis=1) >= config.TEAM_CLASSIFIER_SPLIT_MIN_OVERLAP):
            tid = det["track_id"]
            self._max_track_id = max(self._max_track_id, int(tid))
            if not det.get("is_predicted"):
                last = self._last_seen.get(tid, self.frame_idx)
                unsure = unsure or self.frame_idx - last >= config.TEAM_CLASSIFIER_SPLIT_LOST_FRAMES
                self._last_seen[tid] = self.frame_idx
            if unsure:
                self._last_unsure[tid] = self.frame_idx

    def _collect_split_sample(self, track_id: int, frame: np.ndarray, bbox: List[float]):
        """İz bölme için sık ton örneği biriktirir (kısa el değiştirmeler `_final_samples` adımında görünmez)."""
        rec = self._split_samples.setdefault(track_id, [0, []])
        rec[0] += 1
        if (rec[0] - 1) % max(1, int(config.TEAM_CLASSIFIER_SPLIT_SAMPLE_STRIDE)):
            return
        feat = self._final_tone(frame, bbox)
        if feat is not None:
            rec[1].append((self.frame_idx, self._last_unsure.get(track_id, -1), len(self._light_log) - 1, feat))

    @staticmethod
    def _team_path(score: np.ndarray, may_switch: np.ndarray, penalty: float) -> np.ndarray:
        """
        Örnek başına takım (0/1): renk puanına (-1: takım 0, +1: takım 1) en iyi uyan, takım değiştirmenin
        `penalty` ödediği ve yalnız `may_switch[i]` iken (i-1 -> i) mümkün olduğu yol (Viterbi).
        """
        n = len(score)
        miss = np.stack([(1.0 + score) / 2.0, (1.0 - score) / 2.0], axis=1)
        cost, switched = miss[0].copy(), np.zeros((n, 2), dtype=bool)
        for i in range(1, n):
            other = cost[::-1] + (penalty if may_switch[i] else np.inf)
            switched[i] = other < cost
            cost = np.minimum(cost, other) + miss[i]
        path = np.empty(n, dtype=int)
        path[-1] = int(cost.argmin())
        for i in range(n - 1, 0, -1):
            path[i - 1] = 1 - path[i] if switched[i, path[i]] else path[i]
        return path

    def _split_tracks(self, tids: List[int], centers: np.ndarray, names: Tuple[str, str]) -> Dict[str, str]:
        """
        Rakibe geçen izleri böler: `track_splits`i doldurur, bölünen izlerin parça başına takımını döndürür.
        `centers[i]`: i. ışık ölçümü sırasında iki takımın merkezi.
        """
        teams: Dict[str, str] = {}
        for tid in tids:
            samples = self._split_samples.get(tid, (0, ()))[1]
            if len(samples) < 2:
                continue
            frames, unsure = (np.array([s[i] for s in samples]) for i in (0, 1))
            feats = np.array([s[3] for s in samples], dtype=np.float64)
            pair = centers[[s[2] for s in samples]]
            axis = pair[:, 1] - pair[:, 0]
            score = np.clip(2.0 * ((feats - pair.mean(axis=1)) * axis).sum(axis=1)
                            / np.maximum((axis ** 2).sum(axis=1), 1e-9), -1.0, 1.0)
            # Örneklerin yanındaki birer komşu da sayılır: renk, örtüşme bitince netleşir
            idx = np.arange(len(frames))
            may_switch = unsure[np.minimum(idx + 1, idx[-1])] >= frames[np.maximum(idx - 2, 0)]
            path = self._team_path(score, may_switch, float(config.TEAM_CLASSIFIER_SPLIT_PENALTY))
            cuts = np.flatnonzero(np.diff(path)) + 1
            if not len(cuts):
                continue
            teams[str(tid)] = names[path[0]]
            parts = self.track_splits[str(tid)] = []
            for c in cuts:
                self._max_track_id += 1
                parts.append((int(frames[c]), self._max_track_id))
                teams[str(self._max_track_id)] = names[path[c]]
        return teams

    # ----------------------------------------------------------------
    @staticmethod
    def _team_centers(feats: np.ndarray, weights: np.ndarray) -> Optional[np.ndarray]:
        """
        Ağırlıklı K-Means'in iki takım merkezi (koyu önce): en ağır iki küme. İkisi neredeyse aynı renkse tek
        takımın iki tonudur; ikinci takım üçüncü kümedir. Renk çeşidi yetmezse None.
        """
        k = min(int(config.TEAM_CLASSIFIER_FINAL_CLUSTERS), len(np.unique(feats, axis=0)))
        if k < 2:
            return None
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(feats, sample_weight=weights)
        order = np.argsort(-np.bincount(km.labels_, weights=weights, minlength=k))
        centers = km.cluster_centers_[order]
        same_kit = np.linalg.norm(centers[0] - centers[1]) < config.TEAM_CLASSIFIER_MIN_KIT_DISTANCE
        pair = centers[[0, 2 if k > 2 and same_kit else 1]]
        return pair[np.argsort(pair[:, 0], kind="stable")]

    # ----------------------------------------------------------------
    def _referees_by_kit(self, centers: Dict[int, np.ndarray], light: np.ndarray, names: Tuple[str, str]) -> Dict[str, str]:
        """Dedektörün en az bir kez hakem dediği izlerin kararı: forması iki takıma da uymuyorsa "Referee", uyuyorsa o takım."""
        teams: Dict[str, str] = {}
        for tid, (_, _, samples) in self._final_samples.items():
            n_boxes, n_referee = self._class_counts.get(tid, (0, 0))
            if not samples or not n_referee or tid in self._locked_gk_tracks:
                continue
            pair = centers[np.bincount(light[[idx for idx, _ in samples]]).argmax()]
            dist = np.linalg.norm(np.median([tone for _, tone in samples], axis=0) - pair, axis=1)
            majority = self._is_referee_track(tid)
            need = config.TEAM_CLASSIFIER_REFEREE_KEEP_KIT_RATIO if majority else config.TEAM_CLASSIFIER_REFEREE_MIN_KIT_RATIO
            odd = dist.min() >= need * np.linalg.norm(pair[1] - pair[0])
            if odd and n_referee >= config.TEAM_CLASSIFIER_REFEREE_MIN_SHARE * n_boxes:
                teams.update({str(t): "Referee" for t in (tid, *(new for _, new in self.track_splits.get(str(tid), ())))})
            elif majority:
                teams[str(tid)] = names[int(dist.argmin())]
        return teams

    def recluster_teams(self) -> Dict[str, str]:
        """
        Takımları bütün videonun iz renkleriyle bir kez yeniden kurar. Işığı belirgin değişen bölümler ayrı
        kümelenir (aynı kırmızı, karanlıkta siyaha yakın görünür); bölümler, iki takım arasındaki renk farkının
        yönüyle eşlenir: ışık iki takımı birlikte kaydırır, fark korunur. Koyu olan "Team A"dır; canlı adlarla
        çoğunlukla ters düşerse adlar değişir (kilitli kaleciler canlı adı taşıyor). Kilitli kaleci ve hakem
        izleri haritaya girmez. Veri yetmezse boş harita döner (canlı etiketler kalır).
        """
        tids = [tid for tid, rec in self._final_samples.items()
                if rec[2] and tid not in self._locked_gk_tracks and not self._is_referee_track(tid)]
        light = self._light_groups()
        parts = []  # (iz sırası, ışık grubu, ağırlık, ton medyanı)
        for i, tid in enumerate(tids):
            n_seen, _, samples = self._final_samples[tid]
            groups = light[[idx for idx, _ in samples]]
            tones = np.array([tone for _, tone in samples], dtype=np.float64)
            for g in np.unique(groups):
                parts.append((i, g, n_seen * float(np.mean(groups == g)), np.median(tones[groups == g], axis=0)))
        track, group, part_w = (np.array([p[j] for p in parts]) for j in range(3))
        feats = np.array([p[3] for p in parts], dtype=np.float64)

        # Az oyuncu görülen ışık grubu kendi başına kümelenemez: en kalabalık gruba katılır
        group_w = {g: part_w[group == g].sum() for g in np.unique(group)}
        main = max(group_w, key=group_w.get, default=0)
        for g, w in group_w.items():
            if (group == g).sum() < config.TEAM_CLASSIFIER_LIGHT_MIN_TRACKS or w < 0.1 * part_w.sum():
                group[group == g], light[light == g] = main, main
        light[~np.isin(light, group)] = main

        centers = {g: self._team_centers(feats[group == g], part_w[group == g]) for g in np.unique(group)}
        if centers.get(main) is None:
            share, team_map = 0.0, {}
        else:
            axis = centers[main][1] - centers[main][0]
            for g, c in centers.items():
                if c is None:
                    centers[g] = centers[main]
                elif (c[1] - c[0]) @ axis < 0:
                    centers[g] = c[::-1]
            dist = np.linalg.norm(feats[:, None] - np.array([centers[g] for g in group]), axis=2)
            lean = (dist[:, 0] - dist[:, 1]) / np.maximum(dist.sum(axis=1), 1e-9)  # -1: takım 0, +1: takım 1
            is_b = (np.bincount(track, weights=lean * part_w) > 0).astype(int)
            weights = np.array([self._final_samples[tid][0] for tid in tids], dtype=np.float64)
            live = self.get_team_map()
            same = np.array([{"Team A": -1, "Team B": 1}.get(live.get(tid), 0) for tid in tids]) * (2 * is_b - 1)
            names = ("Team A", "Team B")
            if (same * weights).sum() < 0:
                is_b = 1 - is_b
                names = names[::-1]
            share_b = float(weights[is_b == 1].sum() / weights.sum())
            share = min(share_b, 1.0 - share_b)
            team_map = {str(tid): "Team B" if b else "Team A" for tid, b in zip(tids, is_b)}
            if config.TEAM_CLASSIFIER_SPLIT_TRACKS:
                team_map.update(self._split_tracks(tids, np.array([centers[g] for g in light]), names))
                print(f"[TeamClassifier] İz bölme: {len(self.track_splits)} iz, forma rengi rakibe geçtiği anda bölündü.")
            if config.TEAM_CLASSIFIER_REFEREE_BY_KIT:
                team_map.update(self._referees_by_kit(centers, light, names))
            if config.TEAM_CLASSIFIER_GK_BY_POSITION:
                kit = np.array([np.linalg.norm(centers[g][1] - centers[g][0]) for g in group])
                far = dist.min(axis=1) >= np.maximum(config.TEAM_CLASSIFIER_GK_MIN_KIT_DISTANCE,
                                                     config.TEAM_CLASSIFIER_GK_MIN_KIT_RATIO * kit)
                odd = {str(tids[i]) for i in np.flatnonzero(np.bincount(track, weights=(far - 0.5) * part_w) > 0)}
                odd |= {str(new_id) for tid in odd for _, new_id in self.track_splits.get(tid, ())}
                keepers = self._keepers_by_position(team_map, odd)
                changed = sum(team_map[tid] != team for tid, team in keepers.items())
                team_map.update(keepers)
                print(f"[TeamClassifier] Konumdan kaleci: {len(keepers)} iz, {changed} izin takımı değişti.")

        ok = share >= config.TEAM_CLASSIFIER_MIN_TEAM_SHARE
        self.team_separation = {"status": "ok" if ok else "failed", "smaller_team_share": round(share, 3)}
        if not ok:
            self.team_separation["warning"] = (
                f"Takımlar ayrılamadı: küçük takım, oyuncu görüntülerinin yalnız %{100 * share:.0f}'i. "
                "Pas, sahiplik ve diğer takım istatistiklerine güvenmeyin."
            )
            print(f"\n[TeamClassifier] UYARI: {self.team_separation['warning']}\n")
        else:
            print(f"[TeamClassifier] Takımlar bütün videodan yeniden kuruldu: {len(tids)} iz, küçük takım payı %{100 * share:.0f}.")
        return team_map


# ----------------------------------------------------------------------
# Bu dosya doğrudan çalıştırılırsa Adım 1+2+3+4'ü uçtan uca test eder.
# ----------------------------------------------------------------------
if __name__ == "__main__":
    from modules.video_processor import VideoProcessor
    from modules.detector import ObjectDetector
    from modules.tracker import PlayerTracker, BallTracker

    detector = ObjectDetector()
    player_tracker = PlayerTracker()
    ball_tracker = BallTracker()
    team_classifier = TeamClassifier()

    with VideoProcessor(config.DEFAULT_INPUT_VIDEO, config.DEFAULT_OUTPUT_VIDEO) as vp:
        for frame_idx, frame in vp.read_frames():
            raw_detections = detector.detect_frame(frame)
            tracked_players = player_tracker.update(raw_detections, frame)
            tracked_ball = ball_tracker.update(raw_detections)

            # Adım 4: forma rengine göre takım ata
            tracked_players = team_classifier.assign_teams(tracked_players, frame)

            all_tracked = tracked_players.copy()
            if tracked_ball is not None:
                all_tracked.append(tracked_ball)

            annotated_frame = vp.draw_detections(frame, all_tracked)
            vp.write_frame(annotated_frame)

    print("Takım sınıflandırma testi tamamlandı. Oyuncular artık takım rengine göre boyanmış olmalı.")
