## 1. Özet
<!-- Ne değişti ve neden? (1–3 madde) -->
- 
- 

## 2. Değişen dosyalar
<!-- Değişen dosya yolları ve kısa açıklaması -->
- 

## 3. Test
Repo kökünde aşağıdaki komutu çalıştırıp son çıktı satırını yapıştırın:

```powershell
$env:YOLO_CONFIG_DIR="$env:TEMP\ultralytics_cfg"; python -m pytest -q
```

```text
<!-- pytest son satırını buraya yapıştırın -->
```

## 4. Benchmark (önce / sonra) — zorunlu
Kod, model veya algoritma değişikliği içeren tüm PR'larda doldurulması zorunludur. Çıktıları `data/exports/` yerine `$env:TEMP` altına yazın.

```powershell
# A2 + Faz V ölçümü (--baseline: önceki çalıştırmanın ürettiği benchmark.json dosya yolu)
python utils/benchmark_validation.py --run-dir $env:TEMP\run_yeni --baseline $env:TEMP\run_eski\benchmark.json

# İşleme hızı (kare/sn) ölçümü için
python utils/profile_pipeline.py --input <video_dosyası> --max-frames 500
```

> Not: `utils/benchmark_validation.py` varsayılan olarak `data/validation/tactical_10min` etiketlerini (`--labels-dir`) kullanır; isteğe bağlı `--video` ile duran nokta hızı ve `--json-out` ile çıktı yolu verilebilir.

| Ölçüt | Önce | Sonra | Hedef |
|---|---|---|---|
| A2 ortanca hata (m) | | | < 0,5 m (geniş/sabit) / < 1 m (TV) |
| A2 geçerli tablo oranı | | | ≥ %90 |
| Pas F1 (0–120 sn) | | | |
| Pas F1 (120–240 sn) | | | |
| Top kaybı F1 (0–120 sn) | | | |
| Top kaybı F1 (120–240 sn) | | | |
| Sahiplik uyumu (0–120 sn) | | | |
| Sahiplik uyumu (120–240 sn) | | | |
| İşleme hızı (kare/sn) | | | |

Benchmark gerekmiyor çünkü: <!-- Yalnızca belge veya test içeren PR'larda gerekçeyi yazın; diğer PR'larda bu satırı silin -->

## 5. Kontrol listesi
- [ ] **AGENTS.md — Git kimliği:** Commit'lerde yalnızca kullanıcı kimliği (`ismail kanal <ismailkqqnalq@gmail.com>`) kullanıldı; commit mesajında veya dosya başlıklarında `Co-Authored-By:` ya da yapay zekâ/asistan imzası yok.
- [ ] **AGENTS.md — Örnek veri güvenliği:** `data/exports/tracking_data.csv` ve `data/exports/tracking_data.db` dosyaları değiştirilmedi / üzerine yazılmadı.
- [ ] **AGENTS.md — Çıktı dizini:** Test ve doğrulama çıktıları `$env:TEMP` veya `tmp_path` altına yazıldı.
- [ ] **Veri yok ilkesi:** Yeni veya güncellenen metriklerde bilinmeyen/ölçülemeyen değere sayı uydurulmadı (`None` / `-` / "veri yok" olarak bırakıldı).
- [ ] **Yapılandırma sabitleri:** Yeni eklenen tüm eşik ve sınır değerleri `config/config.py` içinde isimli sabit olarak tanımlandı.
