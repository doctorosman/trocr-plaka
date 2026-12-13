# TrOCR-Plaka

**Akıllı şehir ulaşım sistemleri için bozulmaya dayanıklı ve hafif Türk plakası tanıma: TrOCR modelinin karakter düzeyinde uyarlanması**

Sakarya Uygulamalı Bilimler Üniversitesi, Görüntü İşleme dersi, Ödev 2 (deneyler ve çalışan prototip).
Osman Yasir İNAN, Kerim Batuhan ATEŞTEPE. Danışman: Dr. Öğr. Üyesi Emin GÜNEY.

Temel makale: Li vd. (2023). *TrOCR: Transformer-based Optical Character Recognition with Pre-trained Models*. AAAI 37(11), 13094–13102.

## Bu depoda ne var?

| Aşama | Ne yapılıyor | Dosya |
|---|---|---|
| 1. Tekrarlama | Kamuya açık TrOCR ağırlıkları IAM test setinde değerlendirilir (CER). Ayrıca INT8 ile hafifletilmiş sürüm ölçülür. | `scripts/reproduce_iam.py` |
| 2. Geliştirme | TrOCR-Plaka bileşenleri: karakter düzeyinde plaka sözlüğü, en-boy oranını koruyan girdi, bozulma farkındalıklı veri artırma, LoRA, format kısıtlı ışın araması, INT8 | `src/plaka/`, `scripts/train.py` |
| Veri | Kural tabanlı sentetik Türk plakası üreticisi. Test seti, eğitimde görülmeyen yazı tipleri ve plaka metinleriyle üretilir. Ayrıca 5 bozulmuş eşli alt küme vardır. | `scripts/make_synth.py`, `src/plaka/synth.py`, `src/plaka/degrade.py` |
| 3. Karşılaştırma | Makale, bizim tekrarımız ve geliştirilmiş yöntem aynı ölçütlerle; McNemar testi ve önyükleme güven aralığı | `scripts/evaluate.py`, `scripts/make_report.py` |
| 4. Ablation | A0 → A6: her bileşen sırayla eklenir | `run_all.sh` |
| 5. Prototip | Gradio: görüntü, video (çoklu kare oylama) ve canlı kamera. Kayıtlarda KVKK uyumlu özet tutulur. | `app/app.py` |

## Kurulum

Python 3.10–3.12 ve NVIDIA GPU (≥ 6 GB) önerilir. Prototip CPU'da da çalışır.

```bash
git clone https://github.com/KULLANICI/trocr-plaka.git && cd trocr-plaka
conda create -n trocr-plaka python=3.11 -y && conda activate trocr-plaka
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # CUDA sürümünüze göre
pip install -r requirements.txt
```

## Tüm deneyleri çalıştırma (tek komut)

```bash
bash run_all.sh
```

Sırasıyla şunları yapar:
1. Sentetik veriyi üretir: 20.000 eğitim, 1.000 doğrulama ve 1.000 test görüntüsü, ayrıca 5 bozulmuş alt küme.
2. IAM'de yeniden üretimi çalıştırır (TrOCR-Small/Base, ışın 10) ve CPU'da INT8 ölçümü yapar.
3. A0–A4 eğitimlerini yapar. Her biri varsayılan olarak 3.000 adım, toplu iş 32.
4. Tüm test alt kümelerinde değerlendirme ve hız ölçümü yapar (A5: kısıtlı kod çözme, A6: INT8).
5. `results/Deney_Raporu.docx`, `results/summary.md`, `paper/figures/`, `paper/tables/` ve `paper/results_macros.tex` dosyalarını üretir.

**Windows (PowerShell):** bash gerekmez; `python run_all.py` aynı işi yapar (ör. `python run_all.py --steps 1500 --bs 16`).

Kesilirse aynı komutu tekrar çalıştırın; tamamlanan adımlar atlanır. Ayarlar ortam değişkenleriyle yapılır:

```bash
STEPS=1500 bash run_all.sh              # daha kısa eğitim (zaman darsa)
SEEDS="42 1 2" bash run_all.sh          # ana karşılaştırmayı (A0 ve A5) 3 tohumla tekrarla, ort ± ss
BS=16 bash run_all.sh                   # GPU belleği yetmezse
IAM_MODELS=small IAM_BEAMS=5 bash run_all.sh
```

Rapor ve makaledeki bağlantıların doğru çıkması için:

```bash
GITHUB_URL=https://github.com/<kullanici>/trocr-plaka VIDEO_URL=https://youtu.be/<id> python scripts/make_report.py \
  --github "$GITHUB_URL" --video "$VIDEO_URL"
```

### Makale (elsarticle, TR ve EN)

`paper/tr/main.tex` ve `paper/en/main.tex` bağımsız klasörlerdir. Tablolar (`tables/`), şekiller (`figures/`) ve sayılar (`results_macros.tex`) `make_report.py` tarafından otomatik doldurulur. `run_all.sh` sonunda `results/latex_kaynak.zip` oluşur. Bu dosyayı Overleaf'e yükleyip derleyebilirsiniz (Overleaf'te elsarticle hazır gelir). Yerelde derlemek için:
`cd paper/tr && pdflatex main && bibtex main && pdflatex main && pdflatex main`. Bunun için TeX Live'da `texlive-publishers` ve `texlive-lang-european` paketleri gerekir.

### Ablation zinciri

| Koşu | Yapılandırma |
|---|---|
| A0 | Temel TrOCR: makale yöntemi (BPE sözlüğü, 384×384'e germe, tam ince ayar) |
| A1 | + karakter düzeyinde plaka sözlüğü (37 belirteç; gömmeler BPE'deki tek karakterlik belirteçlerden başlatılır) |
| A2 | + en-boy oranını koruyan girdi (ölçekle ve doldur) |
| A3 | + bozulma farkındalıklı veri artırma (bulanıklık, düşük çözünürlük, JPEG, gece/parlama, eğiklik, kapatma) |
| A4 | + LoRA (r=16, kodlayıcı ve kod çözücü dikkat katmanları) |
| A5 | + format kısıtlı ışın araması (il kodu 01–81, harf ve rakam kombinasyonları) → **TrOCR-Plaka** |
| A6 | + INT8 dinamik nicemleme (CPU / uç cihaz) |

Tek tek çalıştırmak için:

```bash
python scripts/make_synth.py --n_train 20000
python scripts/train.py --run A4_lora --vocab char --input pad --aug --lora
python scripts/evaluate.py --ckpt checkpoints/A4_lora --name A5_constrained --constrained --cpu_speed
python scripts/make_report.py --github https://github.com/... --video https://youtu.be/...
```

## Çalışan prototip (Gradio)

```bash
python app/app.py --ckpt checkpoints/A4_lora            # GPU varsa GPU'da
python app/app.py --ckpt checkpoints/A4_lora --int8     # CPU, INT8 (uç cihaz senaryosu)
```

Tarayıcıda `http://localhost:7860` adresini açın. Üç sekme vardır:

- **Görüntü:** Fotoğraf yüklenir; çıktı olarak tespit kutusu, okunan plaka, güven, format geçerliliği ve süre gösterilir.
- **Video:** Her k'inci karede tanıma yapılır. Çoklu kare oylama ve araç izleme uygulanır, her aracın görünme süresi hesaplanır (otopark giriş-çıkış senaryosu).
- **Canlı kamera:** Web kamerasından gerçek zamanlı tanıma yapılır ve FPS gösterilir.

**Plaka tespiti:** `weights/plate_yolo.pt` varsa YOLO kullanılır. Yoksa OpenCV tabanlı yedek tespitçi devreye girer. Yakın çekim plaka görüntülerinde tespit yapılmaz, görüntünün tamamı okunur. Hazır bir YOLOv8 plaka tespit ağırlığı indirip `weights/plate_yolo.pt` olarak kaydedebilirsiniz (ör. Hugging Face'teki `keremberke/license-plate-object-detection` veri setiyle eğitilmiş YOLOv8 modelleri). Ağırlığın lisansını kontrol edin.

**Gizlilik (KVKK):** Ham görüntüler saklanmaz. `logs/otopark_kayit.csv` dosyasına yalnızca tuzlanmış SHA-256 plaka özeti yazılır. Tuzu değiştirmek için `PLAKA_SALT` ortam değişkenini kullanın. "Gizlilik modu" plakayı ekranda bulanıklaştırır.

## Klasör yapısı

```
src/plaka/   vocab.py (sözlük + format kuralları) · synth.py · degrade.py · model.py · data.py
             metrics.py · detect.py · vote.py · tiny.py (internetsiz duman testi)
scripts/     make_synth.py · reproduce_iam.py · train.py · evaluate.py · make_report.py
app/app.py   Gradio prototipi
paper/       tr/ ve en/ elsarticle makaleleri, figures/, tables/, results_macros.tex
fonts/       DejaVu (Bitstream Vera lisansı) ve Liberation (SIL OFL) yazı tipleri
```

## İnternetsiz duman testi

Model ağırlığı indirmeden tüm hattı CPU'da birkaç dakikada test etmek için:

```bash
BASE=tiny STEPS=80 BS=8 N_TRAIN=300 N_TEST=40 bash run_all.sh   # (IAM adımı için önce results/repro_iam.json gerekir)
```

## Sınırlılıklar

- Plaka sonuçları sentetik test setinden elde edilmiştir. Gerçek Türk plakası verisiyle (UFPR-ALPR ve RodoSol lisansları ile yerel veri) doğrulama sonraki adımdır.
- Tekrarlama yalnızca IAM ile sınırlı kalmıştır. SROIE ve sahne metni setleri zaman nedeniyle gelecek çalışmaya bırakılmıştır.

## Lisans

Kod MIT lisanslıdır. TrOCR ağırlıkları Microsoft'a aittir; lisansları ilgili model kartlarındadır.
