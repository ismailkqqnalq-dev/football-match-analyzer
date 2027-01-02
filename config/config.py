"""
config.py
---------
Projedeki TÜM sabitleri (dosya yolları, model parametreleri, eşik değerleri vb.)
tek bir merkezden yönetmek için oluşturulmuş konfigürasyon dosyası.

Neden ayrı bir config dosyası?
- Modüller içine "sihirli sayılar" (magic numbers) gömmek yerine, her ayarı
  buradan değiştirebilmek proje bakımını kolaylaştırır.
- Örneğin YOLO güven eşiğini (confidence threshold) değiştirmek istediğinde
  tüm kod tabanını taramana gerek kalmaz, sadece burayı güncellersin.
"""

import os

# ------------------------------------------------------------------
# TEMEL DİZİN YOLLARI
# ------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_VIDEO_DIR = os.path.join(BASE_DIR, "data", "input_videos")
OUTPUT_VIDEO_DIR = os.path.join(BASE_DIR, "data", "output_videos")
EXPORT_DIR = os.path.join(BASE_DIR, "data", "exports")

# ------------------------------------------------------------------
# VERİ DIŞA AKTARMA (ADIM 6) AYARLARI
# ------------------------------------------------------------------
EXPORT_CSV_FILENAME = "tracking_data.csv"              # ham, kare-kare takip verisi
EXPORT_SQL_FILENAME = "tracking_data.db"                # aynı veri, SQLite veritabanı olarak
EXPORT_SQL_TABLE_NAME = "tracking_data"
EXPORT_DISTANCE_SUMMARY_FILENAME = "player_distance_summary.csv"  # oyuncu başına özet
EXPORT_ANALYTICS_SUMMARY_FILENAME = "match_analytics_summary.json"
EXPORT_POSSESSION_FILENAME = "possession_timeline.csv"
EXPORT_HEATMAP_DIR = os.path.join(EXPORT_DIR, "heatmaps")
EXPORT_FLUSH_INTERVAL_FRAMES = 0                       # DataExporter varsayılanı (0 = bellekte tut; main.py CLI'da 2500 kullanır)

# ------------------------------------------------------------------
# İZ BİRLEŞTİRME (modules/track_stitcher.py) -- kopan oyuncu izlerini sonradan birleştirir
# ------------------------------------------------------------------
TRACK_STITCH_ENABLED = True         # CLI: --track-stitch / --no-track-stitch
TRACK_STITCH_MAX_GAP_SEC = 2.0      # iki iz arasındaki en uzun boşluk (sn)
TRACK_STITCH_MAX_SPEED_MPS = 8.0    # boşlukta oyuncunun alabileceği en yüksek hız (m/sn)
TRACK_STITCH_MARGIN_M = 1.5         # saha konumu gürültüsü için ek pay (m)

# Mesafe/hız hesabı (saha koordinatları üzerinden), sadece ARDIŞIK karelerde yapılır.
# Aradan kare kaçarsa (ör. oyuncu geçici olarak kayboldu) o segment mesafeye
# KATILMAZ -- aksi halde "ışınlanma" gibi görünen sahte, çok büyük mesafeler hesaplanır.
DISTANCE_CALC_MAX_FRAME_GAP = 1
# Kalman filtresinin TAHMİN ettiği (gerçek tespit olmayan) konumlar mesafe
# hesabına katılmaz -- tahmini konumlar gerçek hareketi yansıtmayabilir.
DISTANCE_CALC_EXCLUDE_PREDICTED = True
# Saha dışı (on_pitch=False) sayılan noktalar da mesafeye katılmaz (kalibrasyon
# hatası ya da kenar çizgisi dışına taşan tespitlerin mesafeyi şişirmesini önler).

# Mesafe ve hız hesaplamasında bbox titremesini azaltmak için yumuşatma ve fiziksel sınırlar
SPEED_SMOOTHING_WINDOW_FRAMES = 5
MAX_REALISTIC_PLAYER_SPEED_KMH = 38.0
# P3-4: Azami hız hesabında tek karelik (50 fps'te 0,02 sn) kutu titremesi veya sıçramanın
# sınır değerine (37-38 km/sa) yapışmaması için sürdürülen zaman penceresi (sn; <=0 ise adım hızı).
SPEED_MAX_WINDOW_SEC = 0.5

# FIFA hız bantları (km/saat) ve sprint süresi eşiği
SPEED_ZONE_WALKING_MAX_KMH = 7.0
SPEED_ZONE_JOGGING_MAX_KMH = 14.0
SPEED_ZONE_RUNNING_MAX_KMH = 20.0
SPEED_ZONE_HSR_MAX_KMH = 25.0
SPRINT_MIN_DURATION_SEC = 0.5

MODELS_DIR = os.path.join(BASE_DIR, "models")

# Örnek varsayılan giriş/çıkış video yolları (main.py içinde override edilebilir)
DEFAULT_INPUT_VIDEO = os.path.join(INPUT_VIDEO_DIR, "match_sample.mp4")
DEFAULT_OUTPUT_VIDEO = os.path.join(OUTPUT_VIDEO_DIR, "match_sample_annotated.mp4")

# ------------------------------------------------------------------
# YOLO NESNE TESPİTİ AYARLARI
# ------------------------------------------------------------------
# Not: Standart "yolov8x.pt" COCO veri seti ile eğitilmiştir ve sadece
# "person" (0) ve "sports ball" (32) sınıflarını tanır. Hakem ile oyuncuyu
# YOLO seviyesinde ayırt edemez (ikisi de "person"). Hakem/oyuncu/takım
# ayrımını biz 4. adımda (K-Means forma renk kümeleme) yapıyoruz.
#
# --- FİNE-TUNE EDİLMİŞ (FUTBOLA ÖZEL) MODEL KULLANMAK İSTERSEN ---
# Roboflow Universe'teki halka açık "football-players-detection" veri seti
# (bkz. https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc)
# ile fine-tune edilmiş bir YOLO modeli kullanabilirsin. Bu veri setinin sınıf
# sırası: 0=ball, 1=goalkeeper, 2=player, 3=referee. Kendi modelini eğitmek
# için utils/train_custom_yolo.py betiğini KENDİ GPU'lu ortamında (Google
# Colab, kendi makinen vb.) çalıştırabilirsin -- bu betik ve fine-tune süreci
# hakkında ayrıntılı açıklama o dosyanın başında.
#
# Fine-tune edilmiş modele geçmek için AŞAĞIDAKİ İKİ DEĞERİ DEĞİŞTİRMEN YETERLİ,
# başka hiçbir modüle (tracker.py, team_classifier.py, main.py) DOKUNMANA
# gerek yok -- bu dosyanın altındaki HUMAN_CLASS_NAMES, BALL_CLASS_NAME ve
# USES_FINE_TUNED_FOOTBALL_MODEL değerleri, TARGET_CLASS_IDS'ten OTOMATİK
# olarak türetiliyor ve tüm pipeline buna göre kendini ayarlıyor:
#
#   YOLO_MODEL_PATH = os.path.join(MODELS_DIR, "football_yolov8_best.pt")
#   TARGET_CLASS_IDS = {0: "ball", 1: "goalkeeper", 2: "player", 3: "referee"}
#
# (Farklı bir Roboflow projesi/veri seti kullanıyorsan, indirdiğin data.yaml
# dosyasındaki "names:" listesinin SIRASINI birebir buraya kopyala -- sıra
# yanlışsa sınıf ID'leri yanlış isimlere eşlenir.)
YOLO_MODEL_PATH = os.path.join(MODELS_DIR, "football_yolo11s_best.pt")  # M1 futbola özel fine-tune model
MODEL_DOWNLOAD_URL = ""  # Opsiyonel ağırlık indirme adresi (örn. GitHub Releases)

# Saha anahtar nokta (32 keypoint) YOLO-Pose kalibrasyon modeli (Phase A2)
PITCH_KEYPOINT_MODEL_PATH = os.path.join(MODELS_DIR, "football_pitch_pose.pt")
PITCH_KEYPOINT_MODEL_DOWNLOAD_URL = ""  # Opsiyonel ağırlık indirme adresi
# RF-DETR 19-nokta (yarı saha) saha kalibrasyon modeli (ayrı venv-tv ortamında çıkarım)
RFDETR_PITCH_MODEL_PATH = os.environ.get("FOOTBALL_RFDETR_PITCH_MODEL_PATH") or ""
RFDETR_PITCH_LOCAL_MODEL_PATH = os.path.join(MODELS_DIR, "football_pitch_rfdetr_v9.pth")  # "rfdetr" kaynağının ağırlığı (yalnız models/ içinden)
RFDETR_PYTHON_PATH = os.environ.get("FOOTBALL_RFDETR_PYTHON") or r"C:\football_data\venvs\rfdetr\Scripts\python.exe"
# RF-DETR ön geçişlerinin (saha, top) zaman sınırı: taban + çarpan x video süresi; aşılırsa eski modele dönülür
RFDETR_TIMEOUT_BASE_SEC = 600.0
RFDETR_TIMEOUT_VIDEO_FACTOR = 4.0
PITCH_RFDETR_STEP = 20  # "rfdetr" kaynağı her N karede bir nokta üretir; yenileme aralığını (40) bölmeli, 40 ise 2. maçta bozdu
# Sabit yerde dönen/yakınlaştıran kamera: maç bitince saha konumunu baştan hesaplar (modules/ptz_pitch.py).
# Açıkken noktalar aşağıdaki adımla üretilir (canlı akış yine yukarıdaki adımı görür). Varsayılan KAPALI.
PITCH_FIXED_CAMERA_ENABLED = False
PITCH_FIXED_CAMERA_STEP = 10  # PITCH_RFDETR_STEP'i bölmeli
# "auto" (varsayılan: RF-DETR ağırlığı ve ortamı varsa "rfdetr", yoksa uyarıyla "yolo_pose") | "yolo_pose" |
# "rfdetr" (RF-DETR noktalarını kendisi üretir) | "rfdetr_json" (hazır JSON). Seçimi modules/pitch_keypoint_runner.py yapar.
# Üç maçta saha içine düşen oyuncu oranı, yolo_pose -> v7: %35 -> %97, %11 -> %83, %37 -> %90.
PITCH_KEYPOINT_SOURCE = os.environ.get("FOOTBALL_PITCH_KEYPOINT_SOURCE") or "auto"
PITCH_KEYPOINT_JSON_PATH = os.environ.get("FOOTBALL_PITCH_KEYPOINT_JSON_PATH") or ""

# YOLO çıkarım (inference) çözünürlüğü, FP16 ve batch ayarları
DETECTION_IMG_SIZE = 960
DETECTION_HALF = True
DETECTION_BATCH_SIZE = 8

# Oyuncu dedektörü: "yolo" (varsayılan) | "rfdetr" (CLI: --player-detector). "rfdetr" seçilince oyuncu kutuları
# RF-DETR Small'dan (tek sınıf `person`, Apache-2.0), top ve kaleci/hakem sınıfı yine YOLO'dan gelir.
# İsteğe bağlı kurulum: pip install rfdetr==1.13.2 (requirements.txt'te yoktur; yalnız seçilince içe aktarılır).
# Ölçüm (43 tribün karesi, YOLO -> RF-DETR): bulma 0,45 -> 0,93, kesinlik 0,97 -> 0,90; TV'de ikisi eşit.
PLAYER_DETECTOR = "yolo"
RFDETR_PLAYER_MODEL_PATH = (
    os.environ.get("FOOTBALL_RFDETR_PLAYER_MODEL_PATH") or os.path.join(MODELS_DIR, "football_player_rfdetr_small.pth")
)
RFDETR_PLAYER_RESOLUTION = 960       # modelin eğitildiği çözünürlük
RFDETR_PLAYER_CONFIDENCE = 0.5       # CLI: --player-conf; 0.7'de bulma 0,89, yanlış alarm 1,58 -> 1,28/kare
RFDETR_PLAYER_CLASS_MATCH_IOU = 0.5  # YOLO kutusuyla en az bu kadar örtüşen oyuncu, sınıfını YOLO'dan alır

# Video çözmeyi ayrı iş parçacığında yapıp sınırlı kuyruğa koyar (kare sayısı; 0 = kapalı)
VIDEO_PREFETCH_QUEUE_SIZE = 12

# Tespit (GPU) ayrı iş parçacığında, takip/kalibrasyonun (CPU) bu kadar batch önünde yürür (0 = kapalı)
DETECTION_PREFETCH_BATCHES = 1

# Tespit güven eşiği: Bu değerin altındaki tespitler göz ardı edilir.
DETECTION_CONFIDENCE_THRESHOLD = 0.3

# IOU eşiği (Non-Max Suppression için): Örtüşen kutuların birleştirilme oranı.
DETECTION_IOU_THRESHOLD = 0.45

# Futbola özel fine-tune edilmiş 4 sınıflı model ID eşlemesi (data.yaml sırası):
#   0 -> ball
#   1 -> goalkeeper
#   2 -> player
#   3 -> referee
TARGET_CLASS_IDS = {
    0: "ball",
    1: "goalkeeper",
    2: "player",
    3: "referee",
}

# --- AŞAĞIDAKİLER TARGET_CLASS_IDS'TEN OTOMATİK TÜRETİLİR, ELLE DEĞİŞTİRME ---
#
# Top olarak sayılan sınıf ismi (varsayım: veri setinde her zaman "ball" olarak
# adlandırılmıştır -- farklıysa TARGET_CLASS_IDS'teki ismi güncelle, burası
# otomatik uyum sağlar).
BALL_CLASS_NAME = "ball"

# "İnsan" (oyuncu/kaleci/hakem, her ne olursa olsun top DIŞINDAKİ her şey)
# sayılan tüm sınıf isimleri. tracker.py'deki PlayerTracker, DeepSORT'a
# BUNLARI besler -- COCO modelinde bu sadece {"person"}, fine-tune futbol
# modelinde ise {"player", "goalkeeper", "referee"} olur.
HUMAN_CLASS_NAMES = {name for name in TARGET_CLASS_IDS.values() if name != BALL_CLASS_NAME}

# Model, hakemi YOLO SEVİYESİNDE ayrı bir sınıf olarak zaten tanıyor mu?
# (COCO modelinde HAYIR -- hakem/oyuncu ayrımını K-Means renk kümelemesiyle
# TAHMİN ETMEMİZ gerekiyor. Fine-tune futbol modelinde EVET -- bu durumda
# team_classifier.py, hakemleri renk kümelemesine hiç sokmadan doğrudan
# "Referee" etiketler; bu hem daha doğru hem de K-Means'in geriye kalan
# kümelemeyi SADECE Takım A/Takım B arasında yapmasını sağlar.)
USES_FINE_TUNED_FOOTBALL_MODEL = "referee" in HUMAN_CLASS_NAMES

# Cihaz seçimi: GPU varsa "cuda", yoksa "cpu" (Apple Silicon için "mps")
DEVICE = "cuda"  # gerekirse "cpu" olarak değiştir

# ------------------------------------------------------------------
# TAKİP (TRACKING) AYARLARI - DeepSORT
# ------------------------------------------------------------------
# max_age: Bir nesne tespit edilemeden (örn. kamera dışına çıkınca) kaç FRAME
# boyunca track'in "hayatta" tutulacağını belirler. Bu değer ne kadar büyükse,
# oyuncu ekrandan uzun süre kaybolsa bile geri geldiğinde aynı ID'yi alma
# ihtimali o kadar artar. FAKAT çok büyük tutmak, biri sahadan tamamen çıkıp
# başka biri girdiğinde de eski ID'nin yanlışlıkla yeni oyuncuya atanma riskini
# artırır. Yayın maçlarda tipik değer: 30-90 frame arası (fps=25 varsayımıyla
# ~1.2 - 3.6 saniyeye denk gelir).
TRACKER_MAX_AGE = 70

# n_init: Bir tespitin "gerçek" bir track olarak onaylanması (confirmed) için
# üst üste kaç karede eşleşmesi gerektiği. Küçük tutulursa gürültülü/yanlış
# tespitler bile hemen ID alır; büyük tutulursa gerçek oyuncular bile ID almadan
# önce birkaç kare bekler.
TRACKER_N_INIT = 3

# max_cosine_distance: Görünüm (appearance) embedding'leri arasındaki kosinüs
# mesafesi eşiği. Bu değerin altındaki mesafeler "aynı kişi" olarak kabul edilir.
# Küçültürsen eşleştirme daha katı (daha az yanlış eşleşme, ama ID kaybı artabilir),
# büyütürsen daha esnek (ID sürekliliği artar, ama forma rengi/postür benzer
# oyuncular karışabilir).
TRACKER_MAX_COSINE_DISTANCE = 0.3

# nn_budget: Her track için bellekte tutulacak maksimum geçmiş görünüm
# embedding sayısı. None -> sınırsız (bellek maliyeti artar).
TRACKER_NN_BUDGET = 100

# embedder: Görünüm özelliği (appearance feature) çıkarmak için kullanılan
# hafif CNN modeli. "mobilenet" hızlı ve CPU'da bile makul çalışır.
# (Bu embedder torch/torchvision gerektirir.)
TRACKER_EMBEDDER = "mobilenet"

# GPU varsa embedder'ı hızlandırmak için True yap (CUDA yoksa PlayerTracker otomatik CPU'ya düşer).
TRACKER_EMBEDDER_GPU = True
TRACKER_EMBEDDER_HALF = True

# 90 dakikalık maç ölçeklenebilirliği için takipçi tipi ("deepsort" veya "bytetrack")
# ve DeepSORT görünüm embedding hesaplama adımı (1 = her kare, >1 = ara karelerde Kalman+IoU)
# 2026-12-22 A/B (taktik 10 dk): ByteTrack 35 dk / DeepSORT 73 dk; insan etiketli 34 pasta 33 / 32,
# iz ortanca ömrü 3,9 / 3,5 sn, A2 aynı. Varsayılan ByteTrack; görünüm tabanlı takip için --tracker deepsort.
TRACKER_TYPE = "bytetrack"
TRACKER_EMBEDDING_STRIDE = 1
TRACKER_MAX_IOU_DISTANCE = 0.7
TRACKER_HIGH_CONF_THRESH = 0.45
TRACKER_LOW_CONF_THRESH = 0.05
TRACKER_NEW_TRACK_CONF_THRESH = 0.30

# Hayalet kutu ayarları (varsayılan AÇIK; üç maçta tahmin kutusu %34 -> %13, %23 -> %7, %44 -> %17). Oyuncu kaybolunca iz TRACKER_MAX_AGE kare daha tahminle
# yaşar; bu kutular boş çimde sürüklenebilir. Son ikisi yalnız ByteTrack'te çalışır.
# Tahmin kutusu en fazla kaç kare dışa verilsin (None = sınırsız; iz kimliği içeride yine yaşar)
TRACKER_MAX_PREDICTED_OUTPUT_FRAMES = 5
# Kayıp oyuncunun kutu boyunu dondur (True) ya da son büyüme hızıyla büyütmeye devam et (False)
TRACKER_FREEZE_LOST_BOX_SIZE = True
# Kamera dönüşünü/yakınlaşmasını iz konumlarına uygula (tahmin kutusu sahneyle birlikte kayar)
TRACKER_CAMERA_COMPENSATION = True

# ------------------------------------------------------------------
# TOP TAKİBİ (BALL TRACKING) AYARLARI
# ------------------------------------------------------------------
# Top, oyunculardan farklı olarak DeepSORT'un appearance-embedding mantığıyla
# takip edilmez (küçük, tekdüze görünümlü bir nesne için görünüm embedding'i
# güvenilir değildir). Bunun yerine "en yüksek güven skorlu tek top tespiti"
# + "kayıp karelerde sönümlenen hızla konum tahmini" mantığıyla tekil takip yapıyoruz.
BALL_MAX_MISSING_FRAMES = 15  # top bu kadar karede tespit edilmezse "kayıp" sayılır
BALL_VELOCITY_DAMPING = 0.85
BALL_MAX_VELOCITY_PX_PER_FRAME = 150.0
BALL_INTERPOLATE_MAX_GAP = 15
# Saha çizgisinin bu kadar metre ötesine düşen top adayları takipçiye verilmez
# (kale arkasındaki sabit beyaz işaret gerçek topu çalıyordu). Negatif = kapalı.
BALL_OFF_PITCH_REJECT_MARGIN_M = 1.5

# ------------------------------------------------------------------
# TOP YOLU SEÇİMİ (modules/ball_path.py) -- çok adaylı küresel yol; kare başına tek "en parlak" top yerine
# ------------------------------------------------------------------
# 2026-12-22 (10 dk taktik klip, aynı makinede kapalı -> açık): pas F1 0,65/0,65 -> 0,70/0,76, top kaybı 0,20/0,40 -> 0,44/0,44,
# 5 m'den uzun top ışınlanması 776 -> 8, süre +%8. Kapalıyken eski tek-aday BallTracker çıktısı aynen korunur.
# CLI: --ball-path / --no-ball-path
BALL_PATH_ENABLED = True
BALL_PATH_CONF = 0.02          # aday güven eşiği (oyuncu eşiği 0.3'te kalır)
BALL_PATH_MAX_CANDS = 8        # kare başına tutulan en çok aday
BALL_PATH_HI_IMGSZ = 1600      # top için ikinci (yüksek çözünürlüklü) geçiş; 0 = kapalı
BALL_PATH_HI_STRIDE = 2        # ikinci geçiş her N karede bir
# Ek aday kaynağı: karolu RF-DETR Small top modeli (v4b). YOLO adaylarına eklenir, yerlerine geçmez; ikinci geçişle
# aynı karelerde (HI_STRIDE) koşar. Analizden önce RFDETR_PYTHON_PATH ortamında üretilir; ağırlık yalnız models/ içinden kabul edilir.
# VARSAYILAN AÇIK: 2026-12-24 pas sınavı (görülmemiş 2 maç, 23 pas; pas başlangıcı ve havadaki top ayarlarıyla birlikte):
# doğru/söylenen pas 2/6 -> 8/16, F1 0,14 -> 0,41; yanlış top kaybı 1 -> 2. Bedeli 90 dk maçta yaklaşık 1,5 saat ek süre.
# Ağırlık ya da RF-DETR ortamı yoksa uyarıyla yalnız YOLO adaylarına dönülür.
# Ortamdan kapatmak için: FOOTBALL_BALL_PATH_RFDETR=0
BALL_PATH_RFDETR_ENABLED = os.environ.get("FOOTBALL_BALL_PATH_RFDETR") != "0"
RFDETR_BALL_MODEL_PATH = (
    os.environ.get("FOOTBALL_RFDETR_BALL_MODEL_PATH") or os.path.join(MODELS_DIR, "football_ball_rfdetr_small.pth")
)
BALL_PATH_RFDETR_CONF = 0.03   # aday eşiği (ham güven)
BALL_PATH_RFDETR_GAMMA = 2.0   # güven üssü: RF-DETR güvenini YOLO ölçeğine yaklaştırır (conf ** üs)
# Yol ağırlıkları (BallPathParams alanlarının BALL_PATH_<AD> karşılıkları; yoksa dataclass varsayılanı geçerli)
# Havadaki top: yere izdüşümü saha dışına/uzağa savrulan ama görüntüde düzgün giden top elenmesin (modules/ball_path.py airborne_mask).
# 2026-12-24, görülmüş 3 klip: mac4 +87, mac5 +58 yeni seçim (gözle bakılan 68/68 gerçek top), mac3 aynı; pas ve kayıp sayıları değişmedi.
# VARSAYILAN AÇIK: pas sınavında (görülmemiş 2 maç) pas ve kayıp sayılarını değiştirmedi, bozmadı.
BALL_PATH_AIR_BALL = True

# ------------------------------------------------------------------
# TAKIM SINIFLANDIRMA (K-MEANS) AYARLARI
# ------------------------------------------------------------------
# Bazı görüntülerde (amatör maç, antrenman klibi, drone/stok footage, hakemin
# sürekli kadraj dışında olduğu kısa klipler vb.) SAHADA GÖRÜNÜR bir hakem
# olmayabilir ya da forma rengi oyunculardan yeterince AYIRT EDİCİ olmayabilir.
# Bu durumda K-Means'in "en az üyeli küme = hakem" varsayımı YANLIŞ POZİTİF
# üretir -- gerçekte hakem OLMAYAN bir grup oyuncuyu "Hakem" diye etiketler
# (bu tam olarak stok/amatör görüntülerde sık karşılaşılan bir durumdur).
#
# Görüntünde net, oyunculardan farklı renkli forma giyen bir hakem YOKSA
# ya da "Hakem" etiketinin yanlışlıkla oyunculara yapıştığını görüyorsan,
# bunu False yap -- K-Means artık SADECE 2 küme (Takım A / Takım B) kullanır,
# hiçbir grup zorla "Hakem" etiketlenmez.
TEAM_CLASSIFIER_ASSUME_REFEREE_PRESENT = True

# (Sadece TEAM_CLASSIFIER_ASSUME_REFEREE_PRESENT=True iken kullanılır.)
# En küçük kümenin GERÇEKTEN bir azınlık (yani muhtemelen hakem) sayılabilmesi
# için, boyutunun diğer iki kümenin ortalamasının bu ORANDAN küçük olması
# gerekir. Örn. 0.6 demek: en küçük küme, diğerlerinin ortalamasının
# %60'ından DAHA BÜYÜKSE, muhtemelen gerçek bir hakem grubu DEĞİLDİR --
# sadece K-Means'in kusurlu bir renk ayrımıdır. Bu durumda konsola uyarı
# basılır (ama işlem yine de devam eder, en küçük küme yine "Hakem" sayılır --
# kalıcı çözüm için yukarıdaki bayrağı False yapmak gerekir).
TEAM_CLASSIFIER_REFEREE_SIZE_RATIO_THRESHOLD = 0.6

# Küme sayısı, iki farklı sebepten 2'ye düşebilir:
#   1) Fine-tune futbol modeli kullanılıyorsa (hakem zaten YOLO'dan ayrı sınıf)
#   2) TEAM_CLASSIFIER_ASSUME_REFEREE_PRESENT=False ise (görüntüde ayırt
#      edilebilir bir hakem yok/olmadığı varsayılıyor)
TEAM_CLASSIFIER_N_CLUSTERS = (
    2 if USES_FINE_TUNED_FOOTBALL_MODEL
    else (3 if TEAM_CLASSIFIER_ASSUME_REFEREE_PRESENT else 2)
)

# Renk uzayı ("LAB" ışık/gölge değişimlerine daha dayanıklıdır, "BGR" klasik mod)
TEAM_COLOR_SPACE = "LAB"
# True: forma özelliği = ön planın ortalama rengi [log parlaklık, a, b]; ton gölgeye
# göre ölçeklenir. False: eski 60 boyutlu histogram betimleyicisi.
# Varsayılan KAPALI: 7 sınav maçında ortalama doğruluk %84,8 -> %90,6 ama bir maçta
# (N-pM3SXoSRM) 46/47 -> 42/47 düştü; yeni maçlarda doğrulanmadan açılmasın.
TEAM_CLASSIFIER_TONE_FEATURE = False
# Log parlaklığın ton yanındaki ağırlığı: gölgeyi bastıracak kadar küçük,
# siyah-beyaz formayı ayıracak kadar büyük (6-24 arası sonuç birbirine yakın).
TEAM_CLASSIFIER_LUMA_WEIGHT = 12.0
# (Ton özelliği açıkken) gövde kırpıntısının LAB yayılımı bunun altındaysa kutu boştur (yalnız çim);
# renk örneği sayılmaz. Etiketli gerçek oyuncularda en düşük değer 17.8.
TEAM_CLASSIFIER_MIN_CROP_CONTRAST = 12.0
# Fit sonrası yeni gelen bir track_id'nin takımını kalıcı olarak önbelleğe
# kilitlemeden önce görülmesi gereken minimum örnek sayısı
TEAM_CLASSIFIER_MIN_SAMPLES_FOR_LOCK = 3
# Kilitli bir track_id için periyodik forma rengi yenileme aralığı (kare/gözlem)
TEAM_CLASSIFIER_LOCK_REFRESH_INTERVAL = 5
# Hareketli çoğunluk oylaması pencere boyutu ve kilit güncelleme eşiği
TEAM_CLASSIFIER_VOTE_WINDOW = 7
TEAM_CLASSIFIER_VOTE_MIN_AGREEMENT = 0.6
# İlk fit sonrası sınırlı K-Means küme merkezi iyileştirme sayısı ve bellek limitleri
TEAM_CLASSIFIER_MAX_REFITS = 3
TEAM_CLASSIFIER_MAX_TRACKED_VOTES = 2048
TEAM_CLASSIFIER_MAX_FEATURE_BANK = 512
# Kaleci -> takım mekânsal eşleştirmesi ve kilitleme eşikleri
TEAM_CLASSIFIER_GK_MIN_SEPARATION_PX = 40.0
TEAM_CLASSIFIER_GK_MIN_SEPARATION_M = 5.0  # kalibrasyon varken aynı kontrol saha metresiyle
TEAM_CLASSIFIER_GK_X_EMA_ALPHA = 0.15
TEAM_CLASSIFIER_GK_LOCK_MIN_VOTES = 25
TEAM_CLASSIFIER_GK_LOCK_MIN_AGREEMENT = 0.8
TEAM_CLASSIFIER_GK_VOTE_WINDOW = 40
# Video bitiminde K-Means fit edilmeden önceki ilk karelerdeki None takım
# etiketlerini sonradan öğrenilen track_id -> team eşlemesiyle doldur
TEAM_CLASSIFIER_BACKFILL_TEAMS = True
# True: video bitince takımlar, bütün videodan toplanan iz renkleriyle (ton özelliği) bir kez
# yeniden kurulur ve oyuncu satırlarının takımı bununla değiştirilir. İlk 10 izden kurulan canlı
# model, farklı renkli tek kişiyi (hakem, yelekli) bir takım sanabiliyor.
# Varsayılan AÇIK (iz bölmeyle birlikte; TRACKER_* hayalet kutu ayarları iki kolda da açıktı): 24 görülmemiş maçta takım
# doğruluğu %82,3 -> %92,5, fark +10,2 puan [+5,0, +16,3]; en kötü maç -7,7 puan, %65 altındaki maç 4 -> 1.
TEAM_CLASSIFIER_FINAL_RECLUSTER = True
TEAM_CLASSIFIER_FINAL_CLUSTERS = 3        # iki takım + aykırı renkler; en ağır iki küme takımdır
TEAM_CLASSIFIER_FINAL_SAMPLE_STRIDE = 10  # iz başına kaç gerçek (tahmin olmayan) kutuda bir renk örneği alınır
TEAM_CLASSIFIER_FINAL_MAX_SAMPLES = 64    # iz başına üst sınır; dolunca örnekler seyreltilir
# Işık değişimi (gün batımı, projektör, bulut): karelerin ortalama tonu bu kadar farklıysa o kareler ayrı kümelenir.
# Kanıtı zayıf: ayar yarısında katkısı sıfıra yakın (orada ışığı çok değişen maç yok). Kararı kontrol yarısındaki
# tek maç verdi (p4PBghOqYi0: %80,0 -> %98,9); bedeli oZr5rOzzJ6w: %66,2 -> %60,0. Bağımsız kanıt yeni sınavda.
TEAM_CLASSIFIER_LIGHT_CHANGE = 12.0
TEAM_CLASSIFIER_LIGHT_STRIDE = 25         # kaç karede bir ışık ölçülür
TEAM_CLASSIFIER_LIGHT_MIN_TRACKS = 8      # daha az iz görülen ışık bölümü ayrı kümelenmez
# En ağır iki kümenin renk farkı bundan azsa ikisi aynı formadır (ör. güneşte ve gölgede beyaz).
# Ayar yarısındaki kazancın tamamı tek maçtan (RHz5BwVCTyU).
TEAM_CLASSIFIER_MIN_KIT_DISTANCE = 6.0
# True: iki rakip çarpışınca takip numarası birinden ötekine kayarsa iz o anda bölünür ve parçaya yeni
# track_id verilir (yalnız TEAM_CLASSIFIER_FINAL_RECLUSTER açıkken). Yalnız forma rengi kalıcı değişmişse VE
# o anda kutu başka bir kişiyle örtüşmüş ya da oyuncu kaybolmuşsa bölünür (güneş/gölge geçişi bölmesin).
# Varsayılan AÇIK: 14 görülmüş maçta etiketli kırpıntı doğruluğu 580 -> 596 / 641 (10 maç arttı, 1 düştü);
# görülmemiş maç sınavı TEAM_CLASSIFIER_FINAL_RECLUSTER ile birlikte yapıldı (sonuç yukarıda).
TEAM_CLASSIFIER_SPLIT_TRACKS = True
TEAM_CLASSIFIER_SPLIT_SAMPLE_STRIDE = 5   # iz başına kaç gerçek kutuda bir renk örneği alınır
TEAM_CLASSIFIER_SPLIT_PENALTY = 3.0       # renk değişimi en az bu kadar net örnekle kanıtlanmalı (aradaki parça: iki katı)
TEAM_CLASSIFIER_SPLIT_MIN_OVERLAP = 0.3   # örtüşme: kesişim / küçük kutunun alanı
TEAM_CLASSIFIER_SPLIT_LOST_FRAMES = 10    # iz bu kadar kare gerçek kutusuz kaldıysa "kayboldu" sayılır
# Küçük takımın oyuncu-kare payı bunun altındaysa "takımlar ayrılamadı" uyarısı verilir.
# 24 maçta canlı modelin payı 4 bozuk maçta 0.09-0.21, diğer 20 maçta en az 0.31. Karışık ama dengeli kümeyi yakalamaz.
TEAM_CLASSIFIER_MIN_TEAM_SHARE = 0.25
# True: video sonunda, forması iki takıma da uymayan ve bir kalenin önünde en geride duran iz (kaleci) o kaleyi
# savunan takıma yazılır (yalnız TEAM_CLASSIFIER_FINAL_RECLUSTER açıkken). Dedektör TV görüntüsünde kaleci sınıfını
# neredeyse hiç vermiyor; kaleci saha oyuncusu gibi renge göre yazılıyor. Varsayılan KAPALI: eşikler üç görülmüş
# klipte seçildi (yalnız birinde yanlış kaleci vardı), görülmemiş maçta sınanmadı.
TEAM_CLASSIFIER_GK_BY_POSITION = False
TEAM_CLASSIFIER_GK_POS_STRIDE = 5         # kaç karede bir konum not edilir
TEAM_CLASSIFIER_GK_MIN_PLAYERS = 6        # sahada en az bu kadar oyuncu yoksa kareye bakılmaz
TEAM_CLASSIFIER_GK_MIN_SAMPLES = 5        # izin en az kaç konum örneği olmalı
TEAM_CLASSIFIER_GK_MAX_DEPTH_M = 20.0     # kaleci: kale çizgisine ve kale ortasına en çok bu kadar uzak
TEAM_CLASSIFIER_GK_SIDE_WINDOW = 1500     # savunan takım, izin bu kadar kare öncesi ve sonrasıyla bulunur
TEAM_CLASSIFIER_GK_SIDE_MARGIN = 0.15     # o karelerin en az %65'i aynı takımı göstermeli
# Forma, yakın takım merkezine en az bu kadar uzak olmalı (ton birimi ve iki takım arası farkın oranı)
TEAM_CLASSIFIER_GK_MIN_KIT_DISTANCE = 15.0
TEAM_CLASSIFIER_GK_MIN_KIT_RATIO = 0.7

# True: video bitince takım/hakem etiketleri, bütün kişilerin küçük görüntülerinden gözetimsiz olarak baştan
# bulunur (modules/team_relabeler.py). Koyu formalıların "referee" yazılmasını düzeltir: 6 görülmemiş maçta takım
# doğruluğu %72 -> %97,3. Hakem satırları yalnız saha içinde aynı anda birden çok "hakem" görünüyorsa takıma
# çevrilir (saha konumu gerekir); o maçlarda gerçek hakem de bir takıma yazılabilir. İlk çalıştırmada ResNet18
# ağırlığı indirilir. Varsayılan KAPALI.
TEAM_RELABEL_ENABLED = False
TEAM_RELABEL_SAMPLE_STRIDE = 5   # kaç işlenen karede bir kesit alınır
TEAM_RELABEL_MAX_CROPS = 120000  # bellek sınırı (~400 MB kesit); dolunca kareler seyreltilir, adım ikiye katlanır

# K-Means'i "fit" etmeden (eğitmeden) önce en az kaç FARKLI oyuncunun (track_id)
# forma rengi örneği toplanmalı? Çok erken fit edersek (örn. sadece 2-3 oyuncu
# görülmüşken), kümeler yanlış oturur ve tüm maç boyunca yanlış takım
# etiketleri üretilebilir. Genelde ilk birkaç saniyede her iki takımdan ve
# hakemden en az birkaç örnek görülmesi yeterlidir.
TEAM_CLASSIFIER_MIN_UNIQUE_TRACKS = 10

# Her track_id için bellekte tutulacak maksimum forma rengi örneği sayısı.
# Bu örneklerin ortalaması, o oyuncunun "referans rengi" olarak kullanılır.
# Çok büyük tutmak gereksiz bellek kullanır, çok küçük tutmak tek bir kötü
# kareden etkilenmeyi artırır.
TEAM_COLOR_HISTORY_MAX_SAMPLES = 30
# Henüz kilitlenmemiş (unlocked) gürültü track'leri için bellek üst sınırı
TEAM_COLOR_HISTORY_MAX_UNLOCKED_TRACKS = 512

# Forma rengi çıkarılırken bounding box'ın hangi dikey aralığı kullanılsın?
# (0.0 = kutunun tepesi, 1.0 = kutunun tabanı)
# Baştaki saçı/kafayı ve alttaki şortu/çorabı dışarıda bırakıp sadece
# formanın olduğu gövde bölgesini almak için varsayılan olarak 0.15-0.55 arası.
JERSEY_CROP_TOP_RATIO = 0.15
JERSEY_CROP_BOTTOM_RATIO = 0.55

# Yatayda da kenarlardaki komşu oyuncu/arka plan sızıntısını azaltmak için
# kutunun sadece orta genişliğini kullanıyoruz.
JERSEY_CROP_LEFT_RATIO = 0.2
JERSEY_CROP_RIGHT_RATIO = 0.8

# ------------------------------------------------------------------
# KAMERA HAREKETİ TAKİBİ (OPTICAL FLOW) AYARLARI
# ------------------------------------------------------------------
# Yayın kamerası maç sırasında pan/tilt/zoom yaptığında, tek bir statik
# homografi matrisi geçersizleşir. Bu ayarlar, arka plandaki sabit noktaları
# (çizgiler, reklam panoları vb.) kare-kare takip ederek kamera hareketini
# tahmin etmemizi ve homografiyi buna göre güncellememizi sağlar.

# goodFeaturesToTrack: takip edilecek "köşe" (corner) noktalarını bulan fonksiyon.
CAMERA_MOTION_MAX_CORNERS = 300       # aranacak maksimum özellik noktası sayısı
CAMERA_MOTION_QUALITY_LEVEL = 0.01    # köşe kalitesi eşiği (düşük = daha fazla nokta, daha gürültülü)
CAMERA_MOTION_MIN_DISTANCE = 15       # iki nokta arası minimum piksel mesafesi

# Oyuncu/top bounding box'larının etrafına eklenen güvenlik payı (piksel).
# Bu bölgeler "hareketli nesne" sayılıp özellik noktası aranmaz -- sadece
# SABİT arka plan (çim, çizgiler, reklam panosu) üzerinde nokta ararız.
PLAYER_MASK_PADDING_PX = 10

# Lucas-Kanade Optical Flow parametreleri
OPTICAL_FLOW_WIN_SIZE = (21, 21)      # her noktanın izlendiği pencere boyutu
OPTICAL_FLOW_MAX_LEVEL = 3            # piramit seviyesi (büyük hareketleri yakalamak için)
OPTICAL_FLOW_CRITERIA_COUNT = 30      # maksimum iterasyon
OPTICAL_FLOW_CRITERIA_EPS = 0.01      # yakınsama hassasiyeti

# Bir karede güvenilir bir hareket tahmini yapabilmek için gereken minimum
# eşleşmiş (başarıyla takip edilmiş) nokta sayısı. Bunun altına düşülürse
# (örn. kamera çok hızlı hareket etti, motion blur oluştu) o karede hareket
# GÜNCELLENMEZ, son bilinen matris korunur.
CAMERA_MOTION_MIN_TRACKED_POINTS = 15

# Kare-kare hareket homografisi hesaplanırken RANSAC eşiği (piksel).
CAMERA_MOTION_RANSAC_THRESHOLD = 3.0

# SAHNE KESMESİ (SCENE CUT) TESPİTİ
# Yayın başka bir kameraya (tekrar izleme, close-up vb.) aniden geçtiğinde,
# iki ardışık karenin histogramı çok farklılaşır. Bu korelasyon değerinin
# ALTINA düşülürse "sahne kesmesi" kabul edilir ve kamera takibi sıfırlanır
# (o kareden itibaren saha koordinatı üretilmez, yeniden kalibrasyon gerekir).
SCENE_CUT_CORRELATION_THRESHOLD = 0.5
SCENE_CUT_HSV_CORRELATION_THRESHOLD = 0.45
SCENE_CUT_FADE_WINDOW = 8
SCENE_CUT_FADE_CORRELATION_THRESHOLD = 0.58
CAMERA_MOTION_SCALE = 0.5
CAMERA_MOTION_SCALE_MIN_WIDTH = 960
CAMERA_ORB_MAX_FEATURES = 600
CAMERA_KEYFRAME_MAX_BANK = 8
CAMERA_KEYFRAME_MIN_INTERVAL = 25
CAMERA_RECOVERY_MIN_INLIERS = 14
CAMERA_RECOVERY_MIN_INLIER_RATIO = 0.25
CAMERA_DRIFT_CHECK_INTERVAL = 45
CAMERA_MAIN_GREEN_MIN_RATIO = 0.22

# ------------------------------------------------------------------
# PERSPEKTİF DÖNÜŞÜMÜ (HOMOGRAPHY) AYARLARI
# ------------------------------------------------------------------
# STANDART FUTBOL SAHASI BOYUTLARI (FIFA/IFAB önerisi, metre cinsinden).
# Koordinat sistemi: orijin (0,0) sol üst köşe, x ekseni uzun kenar (uzunluk),
# y ekseni kısa kenar (genişlik) boyunca artar.
PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0
CENTER_CIRCLE_RADIUS_M = 9.15  # FIFA/IFAB standardı

# Sahadaki, kamerada genelde net görülen sabit referans noktalarının GERÇEK
# metre cinsinden konumları. Bunlar değişmez -- her sahada aynıdır (standart
# ölçülere göre). Homografi hesaplamak için bu noktalardan en az 4 tanesinin
# YAYIN KAMERASINDAKİ piksel karşılığını (SOURCE_CALIBRATION_POINTS) bulmamız
# gerekiyor.
#
# NOT -- orta yuvarlağın 4 kritik noktası (üst/alt/sol/sağ):
# Standart bir yayın kamerası genelde sahanın SADECE ORTA KISMINI net gösterir
# -- köşe bayrakları, ceza sahaları çoğu zaman kadraj dışında kalır. Orta
# yuvarlağın orta çizgiyle kesiştiği 4 nokta ise (yarıçap = 9.15m) HEMEN HEMEN
# HER kamera açısında net görünür. Bu yüzden bunlar, köşe/ceza sahası
# noktalarından daha PRATİK ve GÜVENİLİR bir kalibrasyon seçimi olabilir.
PITCH_LANDMARKS_METERS = {
    "top_left_corner": (0.0, 0.0),
    "top_right_corner": (105.0, 0.0),
    "bottom_left_corner": (0.0, 68.0),
    "bottom_right_corner": (105.0, 68.0),
    "halfway_top": (52.5, 0.0),
    "halfway_bottom": (52.5, 68.0),
    "center_spot": (52.5, 34.0),
    "center_circle_top": (52.5, 34.0 - CENTER_CIRCLE_RADIUS_M),      # (52.5, 24.85)
    "center_circle_bottom": (52.5, 34.0 + CENTER_CIRCLE_RADIUS_M),   # (52.5, 43.15)
    "center_circle_left": (52.5 - CENTER_CIRCLE_RADIUS_M, 34.0),     # (43.35, 34.0)
    "center_circle_right": (52.5 + CENTER_CIRCLE_RADIUS_M, 34.0),    # (61.65, 34.0)
    "left_penalty_spot": (11.0, 34.0),
    "right_penalty_spot": (94.0, 34.0),
    "left_penalty_box_top_left": (0.0, 13.84),
    "left_penalty_box_top_right": (16.5, 13.84),
    "left_penalty_box_bottom_left": (0.0, 54.16),
    "left_penalty_box_bottom_right": (16.5, 54.16),
    "right_penalty_box_top_left": (88.5, 13.84),
    "right_penalty_box_top_right": (105.0, 13.84),
    "right_penalty_box_bottom_left": (88.5, 54.16),
    "right_penalty_box_bottom_right": (105.0, 54.16),
    "left_six_yard_box_top_left": (0.0, 24.84),
    "left_six_yard_box_top_right": (5.5, 24.84),
    "left_six_yard_box_bottom_left": (0.0, 43.16),
    "left_six_yard_box_bottom_right": (5.5, 43.16),
    "right_six_yard_box_top_left": (99.5, 24.84),
    "right_six_yard_box_top_right": (105.0, 24.84),
    "right_six_yard_box_bottom_left": (99.5, 43.16),
    "right_six_yard_box_bottom_right": (105.0, 43.16),
}

# !!! BURASI HER VİDEO/KAMERA AÇISI İÇİN ELLE DOLDURULMALI !!!
# Yukarıdaki isimlerden seçtiğin en az 4 tanesinin, senin video görüntündeki
# PİKSEL koordinatlarını buraya gir. utils/calibrate_homography.py aracı,
# --frame-index (ya da --timestamp) ile seçtiğin karedeki tıkladığın
# noktaların piksel koordinatlarını ekrana basar -- oradan kopyalayıp buraya
# yapıştırman yeterli.
# Format: {"landmark_ismi": (piksel_x, piksel_y), ...}
# Örnek (kendi videonla değiştirmen gerekir):
SOURCE_CALIBRATION_POINTS = {
    # "top_left_corner": (145, 210),
    # "top_right_corner": (1780, 195),
    # "left_penalty_box_top_left": (145, 340),
    # "left_penalty_box_bottom_left": (160, 610),
}

# --- HANGİ KAREDE KALİBRASYON YAPILDI? ---
# YUKARIDAKİ SOURCE_CALIBRATION_POINTS'İ HANGİ KAREYE BAKARAK DOLDURDUYSAN,
# o karenin numarasını (frame_idx) buraya yaz. Videonun İLK karesinde
# kalibrasyon yapmak ZORUNDA DEĞİLSİN -- video başında saha net görünmüyorsa
# (intro, tekrar izleme, farklı bir açı vb.) sahanın net göründüğü herhangi
# bir kareyi seçebilirsin (bkz. utils/calibrate_homography.py --frame-index).
#
# ÖNEMLİ: Bu değer, kamera hareketi telafisinin (camera_motion_tracker.py)
# "referans karesi" ile BİREBİR AYNI OLMAK ZORUNDADIR -- main.py bunu otomatik
# ayarlar (bkz. main.py'deki ilgili yorum), sen sadece bu sayıyı doğru girmen
# yeterli. Bu kareden ÖNCEKİ kareler için saha (metre) koordinatı üretilmez
# (pitch_x/y = None kalır) -- kamera hareketi takibi henüz "referans" almadığı
# için o kareler için güvenilir bir dönüşüm yoktur.
CALIBRATION_FRAME_INDEX = 0

# findHomography için RANSAC eşiği (piksel). Kalibrasyon noktalarında küçük
# tıklama hataları olabileceğinden RANSAC, aykırı (outlier) noktaları eleyerek
# daha sağlam bir dönüşüm matrisi bulmaya yardımcı olur. 4 nokta ile tam
# çözüm (getPerspectiveTransform) kullanılır; 4'ten fazla nokta girilirse
# RANSAC devreye girer.
HOMOGRAPHY_RANSAC_THRESHOLD = 5.0
HOMOGRAPHY_MIN_ABS_DET = 1e-10
HOMOGRAPHY_MAX_CONDITION_NUMBER = 1e8
HOMOGRAPHY_MIN_HOMOGENEOUS_W = 1e-6

# Otomatik saha kalibrasyonu (Phase A2: 32 keypoint YOLO-Pose + hibrit takip)
AUTO_CALIBRATE_PITCH = True
PITCH_CALIBRATION_REFRESH_INTERVAL = 40  # 2026-12-11 A/B: 15'e gore kalibrasyon ~%19 hizli, A2 isabeti korundu
PITCH_CALIBRATION_SMOOTH_FRAMES = 5
PITCH_KEYPOINT_CONF_THRESHOLD = 0.50
PITCH_KEYPOINT_DET_CONF_THRESHOLD = 0.25
PITCH_KEYPOINT_IMGSZ = 640
PITCH_KEYPOINT_HALF = True
PITCH_CALIBRATION_MIN_KEYPOINTS = 4
PITCH_CALIBRATION_RANSAC_PX = 8.0
PITCH_CALIBRATION_MAX_REPROJ_ERR_PX = 12.0
PITCH_CALIBRATION_MAX_REPROJ_ERR_M = 2.0

# RF-DETR 19-nokta (yarı saha) JSON kalibrasyonu ayarları
PITCH_RFDETR_SIDE_RATIO = 2.0             # ikinci en iyi yarı, en iyinin bu katından küçükse kare belirsiz sayılır
PITCH_RFDETR_MAX_FRAME_GAP = 0            # 0 = yalnızca aynı kare indeksi; >0 = en yakın tahmin için en fazla kare farkı
PITCH_RFDETR_RANSAC_PX = 15.0             # 19-nokta RF-DETR tahminleri için RANSAC eşiği (piksel)
PITCH_RFDETR_MAX_REPROJ_ERR_PX = 20.0     # RF-DETR inlier ortalama yeniden izdüşüm hatası üst sınırı (piksel)
PITCH_RFDETR_MAX_REPROJ_ERR_M = 2.5       # RF-DETR inlier ortalama yeniden izdüşüm hatası üst sınırı (metre)
PITCH_RFDETR_MIN_ORIENT_COS = 0.08        # yayın/tribün kamerası yönelim eşiği (cos(dX/du), cos(dY/dv) > bu değer)
PITCH_RFDETR_LINE_REFINE_ENABLED = False     # pitch_eval_v2 (58 kare) ölçümünde v7 için çizgi iyileştirme kazanç sağlamadı (medyan 1,35→1,45 m)
PITCH_RFDETR_LINE_REFINE_MAX_KP_SHIFT_M = 2.0  # çizgi iyileştirme sonrası anahtar noktaların medyan kayma sınırı (m)
# Yalnız orta çizgi + orta yuvarlağın göründüğü kareler (modules/midfield_calibrator.py). Normal yol
# reddettiğinde denenir; normal yolun kabul ettiği kareleri değiştirmez.
PITCH_RFDETR_MIDFIELD_ENABLED = os.environ.get("FOOTBALL_PITCH_MIDFIELD") == "1"  # varsayılan KAPALI
PITCH_RFDETR_MIDFIELD_MIN_CIRCLE_RATIO = 0.70   # yuvarlağın görüntüdeki beyaz çizgiye oturan kısmı en az bu kadar
PITCH_RFDETR_MIDFIELD_MIN_LINE_RATIO = 0.85     # orta çizginin görüntüdeki beyaz çizgiye oturan kısmı en az bu kadar
PITCH_RFDETR_MIDFIELD_MAX_UNCERTAINTY_M = 2.5   # noktalar 5 px kayarsa saha konumu bundan fazla oynuyorsa ret (m)

# A2: Saha çizgisine oturtma — model tablosunu beyaz çizgilere hizalayan ince ayar (modules/pitch_line_refiner.py)
PITCH_LINE_REFINE_ENABLED = True
PITCH_LINE_REFINE_LOOSE_RANSAC_PX = 25.0     # ek başlangıç adayı: gevşek RANSAC (model noktaları 20-50 px sapabiliyor)
PITCH_LINE_REFINE_WORK_HEIGHT = 540          # oturtma bu yükseklikteki küçültülmüş karede yapılır (hız)
PITCH_LINE_REFINE_SAMPLE_STEP_M = 1.0        # saha çiziminden örnek aralığı (metre)
PITCH_LINE_REFINE_TOPHAT_THRESHOLD = 18      # çizgi maskesi parlaklık eşiği (top-hat)
PITCH_LINE_REFINE_INLIER_PX = 3.0            # çizgiye "oturdu" sayılma mesafesi (1080p pikseli)
PITCH_LINE_REFINE_MIN_INLIER_RATIO = 0.50    # kabul için çizgiye oturan örnek oranı alt sınırı (yanlış tablolar <= 0,47 ölçüldü)
PITCH_LINE_REFINE_MAX_SHIFT_FRAC = 0.10      # örneklerin ortanca yer değiştirmesi <= kare köşegeni x bu oran
PITCH_LINE_REFINE_MIN_INLIER_SPREAD = 0.03   # çizgiye oturan noktaların baskın doğrultuya dik yayılımı >= kare yüksekliği x bu oran (tek çizgiye yığılma: 0,005; iyi tablolar >= 0,078 ölçüldü)
PITCH_LINE_REFINE_VERIFY_MAX_POINTS = 40      # oturtulan tabloyu doğrularken kullanılan en fazla çizgi örneği (hız)

# A2-3: Model–optical flow uyuşmazlığına göre kademeli kabul (metre, 3x3 referans ızgarasının ortancası)
PITCH_CAL_DEADBAND_M = 0.5          # bu farkın altında tablo değiştirilmez (gürültü titremesini önler)
PITCH_CAL_SOFT_M = 1.0              # bu farka kadar yumuşak geçişle hemen kabul
PITCH_CAL_HARD_M = 3.0              # bunun üstü doğrulandıktan sonra sert geçiş + calib_reset
PITCH_CAL_CONFIRM_REFRESHES = 2     # SOFT üstü farkta kabul için gereken ek tutarlı yenileme sayısı
PITCH_CAL_BLEND_MAX_STEP_M = 0.05   # yumuşak geçişte referans noktaların kare başına en fazla kayması
# Yumuşak geçişin saniyedeki en fazla kayması (video hızından bağımsız). Küçük düzeltmelerde
# sahanın bir anda sıçramasını önler; büyük düzeltmeler ise PITCH_CAL_BLEND_MAX_SEC içinde biter
# ve geçişin saha kayması (blend_dx_m, blend_dy_m) hız/mesafe hesabından düşülür.
PITCH_CAL_BLEND_MAX_SPEED_MPS = 0.25
PITCH_CAL_BLEND_MAX_SEC = 1.0       # büyük düzeltmeler en fazla bu sürede biter (0 = süre sınırı yok)

# A2-5: Görüntü profili ("auto" | "fixed" | "broadcast")
FOOTAGE_PROFILE = "auto"
PROFILE_DETECT_SEC = 5.0                    # otomatik algılama penceresi
PROFILE_FIXED_MAX_PAN_RATIO = 0.05          # pencerede görüntü merkezinin toplam yolu / kare genişliği
PROFILE_FIXED_MAX_SCALE_CHANGE = 0.03       # pencerede en büyük ölçek (zoom) değişimi
PITCH_CAL_FIXED_CANDIDATES = 10             # sabit kamerada kilit için toplanan en fazla aday tablo
PITCH_CAL_FIXED_HEALTH_SEC = 10.0           # sabit kamerada sağlık kontrolü aralığı

# A2-2: Kare bazında homografi kaydı
EXPORT_HOMOGRAPHY_LOG_FILENAME = "homography_log.csv"
EXPORT_CALIBRATION_SUMMARY_FILENAME = "calibration_summary.json"
EXPORT_MATCH_REPORT_FILENAME = "match_report.html"
EXPORT_MANUAL_EVENTS_FILENAME = "manual_events.csv"
# utils/tv_pass_analysis.py çıktısı (summary.json + pass_moments.csv) bu alt klasörde aranır
EXPORT_TV_PASS_DIRNAME = "tv_passes"
EXPORT_MODEL_MANIFEST_FILENAME = "model_manifest.json"
# Gol ve önemli an listesi (modules/key_moments): maç bitince sahayı arka plandan oturtur, liste ve klip çıkarır.
# Yalnız tribünde sabit duran, dönen kamera; uzun sürer. Varsayılan KAPALI. CLI: --key-moments
# Görülmemiş 2 maçta (10 dakikada 5 klip): 17 golün 16'sı, 27 önemli anın 23'ü listede.
KEY_MOMENTS_ENABLED = False
KEY_MOMENTS_PER_10MIN = 5
KEY_MOMENTS_MODEL_PATH = os.path.join(MODELS_DIR, "football_key_moments_v7.joblib")
KEY_MOMENTS_MODEL_SHA256 = "16dc55e17a6f6fa3563a53fda8b3234f4380881bc156085125fcd7fe4371882a"

# P5-2: Olay bazli video klip kesimi ve toplanti klibi ayarlari
EXPORT_CLIPS_DIRNAME = "clips"
CLIP_PRE_SEC = 5.0              # Olay anindan kac saniye once kesime baslanacagi
CLIP_POST_SEC = 5.0             # Olay anindan kac saniye sonra kesimin bitecegi
CLIP_OVERLAY_BANNER = True      # Kesilen klipte sol ustte kisa olay bilgisi bandi goster

# Roboflow football-field-detection 32-keypoint köşe sırası (0..31),
# 105.0m x 68.0m IFAB standart saha koordinatlarına hizalı.
PITCH_KEYPOINT_NAMES_32 = (
    "top_left_corner",                      # 0  (#1)
    "left_penalty_box_top_left",            # 1  (#2)
    "left_six_yard_box_top_left",           # 2  (#3)
    "left_six_yard_box_bottom_left",        # 3  (#4)
    "left_penalty_box_bottom_left",         # 4  (#5)
    "bottom_left_corner",                   # 5  (#6)
    "left_six_yard_box_top_right",          # 6  (#7)
    "left_six_yard_box_bottom_right",       # 7  (#8)
    "left_penalty_spot",                    # 8  (#9)
    "left_penalty_box_top_right",           # 9  (#10)
    "left_penalty_arc_top",                 # 10 (#11) ceza yayı x ceza sahası çizgisi
    "left_penalty_arc_bottom",              # 11 (#12)
    "left_penalty_box_bottom_right",        # 12 (#13)
    "halfway_top",                          # 13 (#14)
    "center_circle_top",                    # 14 (#15)
    "center_circle_bottom",                 # 15 (#16)
    "halfway_bottom",                       # 16 (#17)
    "right_penalty_box_top_left",           # 17 (#18)
    "right_penalty_arc_top",                # 18 (#19) ceza yayı x ceza sahası çizgisi
    "right_penalty_arc_bottom",             # 19 (#20)
    "right_penalty_box_bottom_left",        # 20 (#21)
    "right_penalty_spot",                   # 21 (#22)
    "right_six_yard_box_top_left",          # 22 (#23)
    "right_six_yard_box_bottom_left",       # 23 (#24)
    "top_right_corner",                     # 24 (#25)
    "right_penalty_box_top_right",          # 25 (#26)
    "right_six_yard_box_top_right",         # 26 (#27)
    "right_six_yard_box_bottom_right",      # 27 (#28)
    "right_penalty_box_bottom_right",       # 28 (#29)
    "bottom_right_corner",                  # 29 (#30)
    "center_circle_left",                   # 30 (#31)
    "center_circle_right",                  # 31 (#32)
)

# 10/11/18/19: Roboflow etiketleri ceza yayının ceza sahası çizgisini kestiği noktadadır
# (y = 34 ± sqrt(9.15² - 5.5²) = 34 ± 7.3125), kale alanı hizasında (24.84/43.16) DEĞİL.
# Veri setinden ölçüldü (A2-7 nokta sırası kontrolü, ~115 etiket/nokta, ~1.85 m sistematik fark).
_PENALTY_ARC_HALF_CHORD_M = (CENTER_CIRCLE_RADIUS_M ** 2 - 5.5 ** 2) ** 0.5  # 7.3125

PITCH_KEYPOINTS_32_METERS = (
    (0.0, 0.0),                                         # 0: top_left_corner
    (0.0, 13.84),                                       # 1: left_penalty_box_top_left
    (0.0, 24.84),                                       # 2: left_six_yard_box_top_left
    (0.0, 43.16),                                       # 3: left_six_yard_box_bottom_left
    (0.0, 54.16),                                       # 4: left_penalty_box_bottom_left
    (0.0, 68.0),                                        # 5: bottom_left_corner
    (5.5, 24.84),                                       # 6: left_six_yard_box_top_right
    (5.5, 43.16),                                       # 7: left_six_yard_box_bottom_right
    (11.0, 34.0),                                       # 8: left_penalty_spot
    (16.5, 13.84),                                      # 9: left_penalty_box_top_right
    (16.5, 34.0 - _PENALTY_ARC_HALF_CHORD_M),           # 10: left_penalty_arc_top
    (16.5, 34.0 + _PENALTY_ARC_HALF_CHORD_M),           # 11: left_penalty_arc_bottom
    (16.5, 54.16),                                      # 12: left_penalty_box_bottom_right
    (52.5, 0.0),                                        # 13: halfway_top
    (52.5, 34.0 - CENTER_CIRCLE_RADIUS_M),              # 14: center_circle_top (52.5, 24.85)
    (52.5, 34.0 + CENTER_CIRCLE_RADIUS_M),              # 15: center_circle_bottom (52.5, 43.15)
    (52.5, 68.0),                                       # 16: halfway_bottom
    (88.5, 13.84),                                      # 17: right_penalty_box_top_left
    (88.5, 34.0 - _PENALTY_ARC_HALF_CHORD_M),           # 18: right_penalty_arc_top
    (88.5, 34.0 + _PENALTY_ARC_HALF_CHORD_M),           # 19: right_penalty_arc_bottom
    (88.5, 54.16),                                      # 20: right_penalty_box_bottom_left
    (94.0, 34.0),                                       # 21: right_penalty_spot
    (99.5, 24.84),                                      # 22: right_six_yard_box_top_left
    (99.5, 43.16),                                      # 23: right_six_yard_box_bottom_left
    (105.0, 0.0),                                       # 24: top_right_corner
    (105.0, 13.84),                                     # 25: right_penalty_box_top_right
    (105.0, 24.84),                                     # 26: right_six_yard_box_top_right
    (105.0, 43.16),                                     # 27: right_six_yard_box_bottom_right
    (105.0, 54.16),                                     # 28: right_penalty_box_bottom_right
    (105.0, 68.0),                                      # 29: bottom_right_corner
    (52.5 - CENTER_CIRCLE_RADIUS_M, 34.0),              # 30: center_circle_left (43.35, 34.0)
    (52.5 + CENTER_CIRCLE_RADIUS_M, 34.0),              # 31: center_circle_right (61.65, 34.0)
)

# RF-DETR 19-nokta yarı saha şablonu (0..18).
# Şablon koordinatları: (x: 0..68 m kale genişliği, y: 0..52.5 m kale çizgisinden orta çizgiye).
# Tam saha (0..105 x 0..68 m) dönüşümü:
#   sol yarı ("L"): (y, 68 - x)
#   sağ yarı ("R"): (105 - y, x)
PITCH_KEYPOINT_NAMES_19 = (
    "corner_left",               # 0
    "box_goalline_left",         # 1
    "goalarea_goalline_left",    # 2
    "goalarea_goalline_right",   # 3
    "box_goalline_right",        # 4
    "corner_right",              # 5
    "goalarea_front_left",       # 6
    "goalarea_front_right",      # 7
    "penalty_spot",              # 8
    "box_front_left",            # 9
    "arc_left",                  # 10
    "arc_right",                 # 11
    "box_front_right",           # 12
    "circle_near",               # 13
    "halfway_end_left",          # 14
    "circle_halfway_left",       # 15
    "center_spot",               # 16
    "circle_halfway_right",      # 17
    "halfway_end_right",         # 18
)

PITCH_KEYPOINTS_19_HALF_METERS = (
    (0.0, 0.0),                                         # 0: corner_left
    (13.84, 0.0),                                       # 1: box_goalline_left
    (24.84, 0.0),                                       # 2: goalarea_goalline_left
    (43.16, 0.0),                                       # 3: goalarea_goalline_right
    (54.16, 0.0),                                       # 4: box_goalline_right
    (68.0, 0.0),                                        # 5: corner_right
    (24.84, 5.5),                                       # 6: goalarea_front_left
    (43.16, 5.5),                                       # 7: goalarea_front_right
    (34.0, 11.0),                                       # 8: penalty_spot
    (13.84, 16.5),                                      # 9: box_front_left
    (34.0 - _PENALTY_ARC_HALF_CHORD_M, 16.5),           # 10: arc_left (26.6875, 16.5)
    (34.0 + _PENALTY_ARC_HALF_CHORD_M, 16.5),           # 11: arc_right (41.3125, 16.5)
    (54.16, 16.5),                                      # 12: box_front_right
    (34.0, 52.5 - CENTER_CIRCLE_RADIUS_M),              # 13: circle_near (34.0, 43.35)
    (0.0, 52.5),                                        # 14: halfway_end_left
    (34.0 - CENTER_CIRCLE_RADIUS_M, 52.5),              # 15: circle_halfway_left (24.85, 52.5)
    (34.0, 52.5),                                       # 16: center_spot
    (34.0 + CENTER_CIRCLE_RADIUS_M, 52.5),              # 17: circle_halfway_right (43.15, 52.5)
    (68.0, 52.5),                                       # 18: halfway_end_right
)

# Kuş bakışı 2D saha görselleştirmesi (minimap) boyutları (piksel).
# Saha oranını (105:68) koruyacak şekilde otomatik hesaplanır.
PITCH_MINIMAP_WIDTH_PX = 600
PITCH_MINIMAP_HEIGHT_PX = int(PITCH_MINIMAP_WIDTH_PX * (PITCH_WIDTH_M / PITCH_LENGTH_M))
PITCH_MINIMAP_MARGIN_PX = 20

# ------------------------------------------------------------------
# TAKTİK GÖRÜNÜM (MİNİMAP) -- ÇIKTI VİDEOSUNA GÖMME AYARLARI
# ------------------------------------------------------------------
# NOT: draw_pitch_minimap() daha önce main.py'ye hiç bağlanmamıştı -- sadece
# perspective_transformer.py'nin kendi test bloğunda kullanılıyordu. Şimdi
# main.py, kalibrasyon yapılmışsa (transformer.is_calibrated=True) her karede
# bu minimap'i üretip video_processor.py'nin overlay_minimap() metoduyla
# çıktı videosunun bir köşesine gömüyor (resim-içinde-resim / "tactical cam" tarzı).
# Kalibrasyon yapılmamışsa minimap hiç üretilmez/gösterilmez (saha koordinatı
# olmadan anlamlı bir minimap çizilemez).
SHOW_TACTICAL_MINIMAP = True
MINIMAP_OVERLAY_SCALE = 0.3          # video genişliğinin bu oranı kadar küçültülüp yerleştirilir
MINIMAP_OVERLAY_MARGIN_PX = 20       # video kenarından boşluk (piksel)
MINIMAP_OVERLAY_POSITION = "bottom_right"  # "bottom_right" | "bottom_left" | "top_right" | "top_left"

# ------------------------------------------------------------------
# VİDEO İŞLEME / ÇİZİM AYARLARI
# ------------------------------------------------------------------
BBOX_COLOR_DEFAULT = (0, 255, 0)      # BGR formatında yeşil (henüz takımı bilinmeyen nesneler için)
BBOX_COLOR_BALL = (0, 165, 255)       # BGR formatında turuncu (top için)
BBOX_COLOR_TEAM_A = (255, 191, 0)     # canlı mavi
BBOX_COLOR_TEAM_B = (0, 0, 255)       # kırmızı
BBOX_COLOR_REFEREE = (0, 255, 255)    # sarı
BBOX_COLOR_GOALKEEPER = (255, 0, 255) # mor/magenta (kaleci için)
BBOX_THICKNESS = 2
ID_FONT_SCALE = 0.6
ID_FONT_THICKNESS = 2

# Çıkış videosunun codec'i. 'mp4v' çoğu platformda .mp4 için uyumludur.
VIDEO_CODEC = "mp4v"

# ------------------------------------------------------------------
# TAKTİK ANALİZ VE ISI HARİTASI (ADIM 7) AYARLARI
# ------------------------------------------------------------------
GENERATE_ANALYTICS_REPORT = True
ALLOW_PIXEL_FALLBACK_METRICS = False
# Metre moduna geçmek için hem top hem oyuncu satırlarının en az bu oranında saha (metre)
# koordinatı olmalı. Metre modu koordinatsız satırları atar; çoğunluk metresizse maçın çoğu
# kaybolur, o yüzden piksel modunda kalınır.
CALIBRATION_MIN_COORD_RATIO = 0.5
POSSESSION_MAX_PLAYER_BALL_DIST_M = 2.5
POSSESSION_MAX_PLAYER_BALL_DIST_PX = 80.0
POSSESSION_SMOOTHING_FRAMES = 5
POSSESSION_MIN_CONTROL_SEC = 0.08
POSSESSION_MIN_CONTROL_FRAMES = 2
POSSESSION_MAX_BALL_CONTROL_SPEED_MPS = 15.0
# Kapsama etiketi: takım metriği, o takımdan karede ortanca kaç oyuncu göründüğüyle etiketlenir.
# TV yakın çekiminde 3-4 oyuncuyla hesaplanan "takım genişliği" tüm takımı temsil etmez.
TEAM_COVERAGE_HIGH_MIN_PLAYERS = 9     # ortanca >= 9 görünür oyuncu: "high"
TEAM_COVERAGE_MEDIUM_MIN_PLAYERS = 5   # ortanca >= 5: "medium", altı "low"
BALL_AERIAL_DIRECTION_CHANGE_MIN_DEG = 25.0
BALL_AERIAL_DECEL_MIN_RATIO = 0.35
# Dedektörün sahte bir noktaya kısa sıçraması: iki uyumlu parça arasındaki, en fazla bu
# kadar süren ve bu mesafeden büyük sıçramayla girilen parça sahte top sayılıp atılır.
BALL_OUTLIER_MAX_SEC = 1.0
BALL_OUTLIER_MIN_JUMP_M = 8.0
# Aynı takımın iki periyodu arasındaki en fazla bu kadar süren tek rakip periyodu pas
# sırasındaki gürültü sayılır (0 = kapalı).
PASS_SANDWICH_MAX_SEC = 0.6
PASS_MIN_DURATION_SEC = 0.08
PASS_MAX_GAP_SEC = 4.0
PASS_MAX_SPEED_MPS = 42.0
PASS_MIN_BALL_MOVE_M = 2.0
PASS_MIN_BALL_MOVE_PX = 35.0
# Pasın başlangıcı: kapalıyken pasör-top yakınlığının son görüldüğü kare. Açıkken topun oradan
# gerçekten ayrıldığı an (uçuş hızından geriye hesap). Duran top pas değildir: pasörün kutusu
# kaybolsa da top yerinde duruyorsa pas henüz başlamamıştır. VARSAYILAN AÇIK (pas sınavı: BALL_PATH_RFDETR_ENABLED yanında).
PASS_START_FROM_BALL_DEPARTURE = True
# Tek dokunuş (yön kırılması) kuralı: top bir oyuncunun yakınında yön değiştirirse, 5 karelik
# sahiplik yumuşatmasını beklemeden o oyuncuya "dokunuş" yazılır ve A->B->C pas zincirine girer.
# VARSAYILAN AÇIK: 10 dk'lık maçta 32 aday insan etiketiyle ölçüldü; direction_break adaylarının 9/10'u gerçek pas
# (kural kapalı F1 0,42 -> açık 0,76). Ölçüm: `python utils/export_pass_candidates.py --evaluate <etiketli csv>`.
PASS_DIRECTION_BREAK_ENABLED = True
PASS_DIRECTION_BREAK_MAX_DIST_M = 2.0           # Dokunuş anında top-oyuncu en çok bu kadar yakın (m)
PASS_DIRECTION_BREAK_MIN_ANGLE_DEG = 25.0       # Gelen/giden top yönü arasındaki en az kırılma (derece)
PASS_DIRECTION_BREAK_MIN_BALL_SPEED_MPS = 2.5   # Kırılmadan önce ve sonra topun en az hızı (m/sn)
PASS_DIRECTION_BREAK_WINDOW_SEC = 0.2           # Yön, apeksin bu kadar önce/sonrasındaki gerçek tespitten ölçülür (fps'ten bağımsız)
PASS_DIRECTION_BREAK_MIN_SPEED_CHANGE_RATIO = 0.0  # >0 ise hız değişimi (|v_out-v_in|/max) de dokunuş sayılır; 0 = yalnız yön
HALFTIME_MIN_GAP_SEC = 60.0
HALFTIME_MIN_FRAMES_FOR_SWAP = 60
# Pres metrikleri (P4-2): top sahibine yaklasma mesafesi, sonuc penceresi, karsi pres ve PPDA bolgesi
PRESS_RADIUS_M = 3.0            # Rakip oyuncunun top sahibine bu mesafeden (m) yakinlasmasi pres baslatir
PRESS_OUTCOME_SEC = 3.0         # Pres baslangicindan sonra sonucun (won/lost/none) izlenecegi pencere (sn)
COUNTERPRESS_SEC = 5.0          # Top kaybi sonrasinda karsi pres ve geri kazanim penceresi (sn)
PPDA_DEFENSIVE_ZONE_RATIO = 0.60  # PPDA proxy icin rakibin kendi sahasinin ilk %60'i (0..63 m)

# ------------------------------------------------------------------
# TAKTİK VE SCOUTING MAKİNE ÖĞRENMESİ MOTORU (ADIM 8) AYARLARI
# ------------------------------------------------------------------
GENERATE_ML_REPORT = True
EXPORT_ML_DIR = os.path.join(EXPORT_DIR, "ml_reports")
EXPORT_ML_SUMMARY_FILENAME = "ml_analysis_summary.json"
EXPORT_ML_REPORT_FILENAME = "ml_analysis_report.md"
EXPORT_ML_PLAYER_PROFILES_FILENAME = "ml_player_profiles.csv"
EXPORT_ML_TEMPO_WINDOWS_FILENAME = "ml_tempo_windows.csv"
EXPORT_ML_ANOMALIES_FILENAME = "ml_anomalies.csv"
EXPORT_ML_PASS_PREDICTIONS_FILENAME = "ml_pass_predictions.csv"

ML_RANDOM_STATE = 42
ML_TRAIN_RATIO = 0.60
ML_VAL_RATIO = 0.20
ML_TEST_RATIO = 0.20
ML_MIN_SUPERVISED_EVENTS = 30
ML_ALLOW_SYNTHETIC_FALLBACK = False
ML_SYNTHETIC_MATCH_EVENTS = 1500
ML_XT_GRID_COLS = 12
ML_XT_GRID_ROWS = 8
ML_XT_GRID_PATH = os.path.join(BASE_DIR, "data", "reference", "xt_grid_karun_singh_12x8.json")
ML_MIN_TRACK_FRAMES = 30
ML_CLUSTER_K_MIN = 2
ML_CLUSTER_K_MAX = 6
ML_TEMPO_WINDOW_SEC = 4.0
ML_TEMPO_MIN_SAMPLES_PER_WINDOW = 15
ML_TEMPO_DROP_Z_THRESHOLD = -1.5
ML_TEMPO_DROP_PCT_THRESHOLD = 0.25
ML_ANOMALY_CONTAMINATION = 0.08
ML_ANOMALY_MAD_Z_THRESHOLD = 3.5
ML_PIXEL_MAX_SPEED_PX_PER_SEC = 800.0

# ------------------------------------------------------------------
# GÜVENLİK VE ÜRETİM (PRODUCTION API) AYARLARI
# ------------------------------------------------------------------
# Yüklenen video dosyaları için kaynak tükenmesi (DoS) ve sahte dosya sınırları
SECURITY_MAX_VIDEO_SIZE_MB = 4096
SECURITY_MAX_VIDEO_WIDTH = 4096
SECURITY_MAX_VIDEO_HEIGHT = 2304
SECURITY_MAX_VIDEO_DURATION_SEC = 7500.0
SECURITY_MAX_VIDEO_FPS = 120.0
SECURITY_MIN_VIDEO_FPS = 1.0
SECURITY_ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mkv"}

# YOLO ağırlık (Pickle / RCE) güvenliği ve bütünlük doğrulaması
SECURITY_ENFORCE_MODEL_DIR_WHITELIST = True
SECURITY_MODEL_SHA256 = os.environ.get("FOOTBALL_MODEL_SHA256") or None
SECURITY_PITCH_MODEL_SHA256 = os.environ.get("FOOTBALL_PITCH_MODEL_SHA256") or None
SECURITY_RFDETR_PITCH_MODEL_SHA256 = os.environ.get("FOOTBALL_RFDETR_PITCH_MODEL_SHA256") or None
SECURITY_RFDETR_PLAYER_MODEL_SHA256 = os.environ.get("FOOTBALL_RFDETR_PLAYER_MODEL_SHA256") or None
SECURITY_RFDETR_BALL_MODEL_SHA256 = os.environ.get("FOOTBALL_RFDETR_BALL_MODEL_SHA256") or None
SECURITY_ALLOWED_OFFICIAL_YOLO_BASENAMES = {
    "yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt",
    "yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "yolo11l.pt", "yolo11x.pt",
    "yolo11n-pose.pt", "yolo11s-pose.pt", "yolo11m-pose.pt", "yolo11l-pose.pt", "yolo11x-pose.pt",
}

# API iş kuyruğu, hız sınırı ve kimlik doğrulama ayarları (gizli anahtarlar YALNIZCA env'den okunur)
API_JOBS_DIR = os.environ.get("FOOTBALL_JOBS_DIR") or os.path.join(BASE_DIR, "data", "jobs")
API_MAX_CONCURRENT_GPU_JOBS = 1
API_MAX_QUEUED_JOBS = 16
API_RATE_LIMIT_REQUESTS_PER_MIN = 30
API_UPLOAD_RATE_LIMIT_PER_MIN = 5
API_JWT_TTL_SECONDS = 3600
# Biten işlerin kaydı ve data/jobs/<uuid> klasörü bu süre sonunda silinir (0 = silme)
API_JOB_TTL_SECONDS = 24 * 3600
API_ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.environ.get(
        "FOOTBALL_ALLOWED_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000",
    ).split(",")
    if origin.strip()
]

# ------------------------------------------------------------------
# GELİŞMİŞ PAS METRİKLERİ (ORTA, PROGRESİF PAS, BÖLGE GİRİŞLERİ)
# ------------------------------------------------------------------
# IFAB standart ceza sahası ölçüleri (105x68 m sahada x: 88.5..105.0 m, y: 13.84..54.16 m)
PENALTY_BOX_LENGTH_M = 16.5
PENALTY_BOX_WIDTH_M = 40.32
# Hücum son üçte birinin başlangıç oranı (saha uzunluğunun son 1/3'ü -> 70.0 m)
ADVANCED_FINAL_THIRD_START_RATIO = 2.0 / 3.0
# Progresif pas eşiği: tamamlanmış pasın rakip kale merkezine olan mesafeyi
# azaltma oranı (0.25 = en az %25 yaklaşma)
PROGRESSIVE_PASS_GOAL_DIST_REDUCTION_RATIO = 0.25


# ------------------------------------------------------------------
# TOP TAŞIMA (BALL CARRY — YAKLAŞIK) EŞİKLERİ
# ------------------------------------------------------------------
# Taşıma: oyuncunun topu kontrol ettiği kesintisiz süre içinde topun başlangıç ve bitiş
# konumu arasındaki net ilerleme. Top verisi gürültülü olduğundan aşağıdaki filtreler
# olanaksız "taşımaları" (topun 1-3 karede onlarca metre sıçraması) eler.
# Bir taşımanın sayılması için topun en az bu kadar (metre) ilerlemesi gerekir.
CARRY_MIN_DISTANCE_M = 3.0
# Taşımanın en az süresi (sn); daha kısa temas bir taşıma değil, tek dokunuş sayılır.
CARRY_MIN_DURATION_SEC = 0.5
# Oyuncu koşu hızı tavanı (m/sn); net mesafe/süre bunu aşarsa top sıçraması sayılıp elenir.
CARRY_MAX_SPEED_MPS = 10.0
# Aynı oyuncunun kontrol kareleri arasında bu süreyi (sn) aşan boşluk taşımayı böler
# (topun oyuncudan koptuğu an; sonraki temas yeni taşımadır).
CARRY_MAX_CONTROL_GAP_SEC = 0.5
# Kontrol kareleri arasında tek adımda bu kadar (m) veya fazla sıçrayan ve hız tavanını
# aşan top konumu taşımanın içinde sahte nokta sayılır; taşıma sıçrama olarak elenir.
CARRY_JUMP_MIN_STEP_M = 5.0
# Progresif taşıma: rakip kale merkezine olan mesafeyi en az bu oranda azaltan taşıma.
# Progresif pas ile tutarlı olması için aynı sabite bağlanır.
CARRY_PROGRESSIVE_GOAL_DIST_REDUCTION_RATIO = PROGRESSIVE_PASS_GOAL_DIST_REDUCTION_RATIO
# Rapor tablosu kapalı: 2026-12-12 insan etiketinde 30 adayın yalnız 1'i gerçek taşıma çıktı
# (tek dokunuş + pas, top boşta). Yeni tanım etiketle doğrulanınca True yapılacak.
CARRY_REPORT_ENABLED = False


# ------------------------------------------------------------------
# YERDEN İKİLİ MÜCADELE (GROUND DUEL — YAKLAŞIK) EŞİKLERİ
# ------------------------------------------------------------------
# Kural dört kapıdan oluşur (tümü birlikte sağlanmalı): temas mesafesi, yakınlık bölgesinde
# kalma süresi, top sahibine kapanma hızı ve teğet (yanından geçme) hız sınırı.
# Eşikler 10 dakikalık maçta insan etiketine (3 pozitif / 27 aday) göre ölçülerek seçildi.
# Rakibin top sahibine (veya kontrol altındaki topa) en az bu kadar (metre) yaklaşması gerekir.
GROUND_DUEL_RADIUS_M = 1.4
# Yakınlık bölgesi yarıçapı (metre): süre bu bölgede geçen kareler üzerinden sayılır.
# Temas mesafesi (1,4 m) kapısından geniştir; ayak sokma gibi kısa temaslarda rakip çoğu zaman
# yalnız birkaç kare 1,4 m içinde kalır ama bölge içinde daha uzun süre bulunur.
GROUND_DUEL_PROXIMITY_RADIUS_M = 2.5
# Rakibin yakınlık bölgesinde geçirmesi gereken en az aktif süre (sn).
GROUND_DUEL_MIN_DURATION_SEC = 0.50
# Aynı oyuncu çifti arasındaki kısa kopmaları tek mücadelede birleştirme toleransı (sn).
GROUND_DUEL_MERGE_GAP_SEC = 0.50
# Yakınlık bitince (veya uzun mücadelede pencere dolunca) kazananı belirleme penceresi (sn).
GROUND_DUEL_OUTCOME_WINDOW_SEC = 2.5
# Sahiplik periyodu içinde kontrolsüz boşluk bu süreyi (sn) aşarsa periyot bölünür.
GROUND_DUEL_SPELL_MAX_GAP_SEC = 0.50
# Yakınlık sonrası pas olmadan topu koruma sayılması için gereken en az kontrol süresi (sn).
GROUND_DUEL_MIN_RETAIN_SEC = 0.16

# Niyet (kapanma / teğet hız) eşikleri
# Konum yumuşatma penceresi (sn); en az SPEED_SMOOTHING_WINDOW_FRAMES kadar kare kullanılır.
GROUND_DUEL_SMOOTH_WINDOW_SEC = 0.16
# Hız vektörü sonlu fark yarı-adımı (sn) ve kesinti bölme eşiği (sn).
GROUND_DUEL_VEL_DIFF_HALF_SEC = 0.08
GROUND_DUEL_VEL_MAX_GAP_SEC = 0.25
# Kapanma hızı (closing speed) ölçümünün yakınlık başlangıcından ne kadar öncesine bakacağı (sn).
GROUND_DUEL_APPROACH_WINDOW_SEC = 0.60
# Rakibin top sahibine göre en az bağıl kapanma hızı (m/sn; yaklaşma + yakınlık 80. yüzdelik).
GROUND_DUEL_MIN_CLOSING_SPEED_MPS = 1.00
# Yakınlık sırasında ortanca bağıl teğet hız bu eşiği (m/sn) aşarsa yanından geçme (fly-by) sayılır.
GROUND_DUEL_MAX_TANGENTIAL_SPEED_MPS = 1.40


