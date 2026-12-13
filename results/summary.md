## Karşılaştırma

| Ölçüt | Makalenin sonucu | Bizim tekrarladığımız sonuç | Geliştirilmiş yöntemin sonucu |
|---|---|---|---|
| IAM CER (%) ↓, TrOCR-Small | 4.22 | 5.99 | — |
| IAM CER (%) ↓, TrOCR-Base | 3.42 | — | — |
| IAM CER (%) ↓, Small, CPU, 200 satır, ışın=1 | — | 6.65 | 20.04 |
| IAM ms/satır ↓, CPU | — | 205.2 | 99.1 |
| Model boyutu (MB) ↓ | — | 235 | 108 |
| Plaka doğruluğu (%) ↑, temiz | makalede yok | 99.60 | 99.10 |
| Plaka CER (%) ↓, temiz | makalede yok | 0.05 | 0.12 |
| Plaka doğruluğu (%) ↑, bozulmuş ort. | makalede yok | 71.14 | 79.14 |
| Dayanıklılık düşüşü (puan) ↓ | makalede yok | 28.46 | 19.96 |
| CPU ms/plaka ↓ (INT8: son sütunda parantez içinde) | makalede yok | 284.4 | 276.9 (127.6) |
| GPU ms/plaka ↓ | makalede yok | 42.9 | 51.9 |
| Eğitilen parametre (M) ↓ | makalede yok | 61.60 | 0.52 |

## Ablation

| # | Yapılandırma | Doğr. temiz | CER | Doğr. bozulmuş | Düşüş | Δ temiz | Δ bozulmuş | Eğit. par. (M) | Süre (dk) |
|---|---|---|---|---|---|---|---|---|---|
| A0 | Temel TrOCR (makale yöntemi: BPE, 384×384 germe, tam ince ayar) | 99.60 | 0.05 | 71.14 | 28.46 | — | — | 61.60 | 5.0 |
| A1 | + karakter düzeyinde plaka sözlüğü | 100.00 | 0.00 | 68.70 | 31.30 | +0.40 | -2.44 | 28.83 | 3.8 |
| A2 | + en-boy oranını koruyan girdi | 99.70 | 0.04 | 61.34 | 38.36 | -0.30 | -7.36 | 28.83 | 3.5 |
| A3 | + bozulma farkındalıklı veri artırma | 99.40 | 0.08 | 91.18 | 8.22 | -0.30 | +29.84 | 28.83 | 3.5 |
| A4 | + LoRA (tam ince ayar yerine) | 99.00 | 0.13 | 78.56 | 20.44 | -0.40 | -12.62 | 0.52 | 3.5 |
| A5 | + format kısıtlı kod çözme (TrOCR-Plaka) | 99.10 | 0.12 | 79.14 | 19.96 | +0.10 | +0.58 | 0.52 | 3.5 |
| A6 | + INT8 nicemleme (CPU, uç cihaz)* | 84.67 | — | 64.40 | — | -14.00 | -15.67 | 0.52 | 3.5 |

## Alt kümeler

| # | Temiz | Bulanık | Düşük çöz. | Gece | Eğik | JPEG |
|---|---|---|---|---|---|---|
| A0 | 99.60 | 97.50 | 95.20 | 18.00 | 45.40 | 99.60 |
| A1 | 100.00 | 95.00 | 94.10 | 9.60 | 44.80 | 100.00 |
| A2 | 99.70 | 94.10 | 78.40 | 26.90 | 8.10 | 99.20 |
| A3 | 99.40 | 99.60 | 97.90 | 83.40 | 75.50 | 99.50 |
| A4 | 99.00 | 99.50 | 95.40 | 44.40 | 54.80 | 98.70 |
| A5 | 99.10 | 99.60 | 95.60 | 45.60 | 56.10 | 98.80 |

## Yorum

Yeniden üretim: TrOCR-Small için IAM test setinde CER 5.99 (makale 4.22). Farklar; Teklia/IAM-line bölmesinin makaledeki bölmeden farklı olabilmesi, fp16 çıkarım ve metin normalizasyonu (boşluk, noktalama) farklarıyla açıklanabilir.

Hafifletme: INT8 dinamik nicemleme, model boyutunu 235 MB'tan 108 MB'a indirdi; CPU gecikmesi 205 → 99 ms/satır, CER 6.65 → 20.04 oldu.

Plaka tanıma: TrOCR-Plaka, temel TrOCR'a göre temiz test setinde plaka doğruluğunu 99.60%'den 99.10%'ye (-0.50 puan) azalttı; bozulmuş alt kümelerin ortalamasında 71.14% → 79.14% (+8.00 puan) oldu. McNemar testi p (temiz) = 0.267, p (bozulmuş) = < 0,001.

Temizden bozulmuşa doğruluk düşüşü 28.46 puandan 19.96 puana indi (göreli 29.9% azalma).

Ablation: temiz doğruluğa en büyük katkıyı '+ karakter düzeyinde plaka sözlüğü' (+0.40 puan), bozulmuş doğruluğa en büyük katkıyı '+ bozulma farkındalıklı veri artırma' (+29.84 puan) sağladı.

Uç cihaz: INT8 model, aynı 300 örneklik alt kümelerde FP32'ye göre 15.39 puan doğruluk kaybıyla CPU'da 2.17 kat hızlandı.

Hipotezler: H1 desteklenmedi, H2 desteklenmedi, H3 test edilemedi, H4 desteklenmedi (H3 gerçek plaka verisi gerektirdiği için bu aşamada test edilmedi).

Sınırlılık: Plaka sonuçları sentetik test setinden (eğitimde görülmeyen yazı tipleri ve plaka metinleri) elde edilmiştir; bozulma türleri eğitim artırmasıyla aynı ailedendir. Gerçek saha verisiyle doğrulama sonraki adımdır.
