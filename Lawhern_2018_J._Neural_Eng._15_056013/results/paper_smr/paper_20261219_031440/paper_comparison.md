# Makale ve deney karşılaştırması

## Sonuç grafikleri

- [Doğruluk karşılaştırma grafiği](figures/accuracy_comparison.png)
- [Protokol aşamaları uyum tablosu](figures/protocol_alignment.png)
- [Makale tahmini ve deney skorları CSV](paper_comparison.csv)

Deney klasörü: `paper_20261219_031440`. Durum: **complete**.
Bu koşu denek-içi analizde 9 denek, 4 fold ve 5 modelden oluşur.

## Sonuçlar

Makalenin Şekil 3'ünde sayısal sonuç tablosu yoktur; makale değerleri grafikten
yaklaşık görsel okumalardır. Bu yüzden `~` ile gösterilmiştir ve puan farkları
kesin replikasyon farkı olarak yorumlanmamalıdır.

| Model | Makale Şekil 3 yaklaşık doğruluk | Bizim doğruluk | Bizim - makale | Fold |
|---|---:|---:|---:|---:|
| EEGNet-4,2 | ~0.63 | 0.598 | -3.2 puan | 36 |
| EEGNet-8,2 | ~0.68 | 0.628 | -5.2 puan | 36 |
| DeepConvNet | ~0.51 | 0.387 | -12.3 puan | 36 |
| ShallowConvNet | ~0.70 | 0.646 | -5.4 puan | 36 |
| FBCSP | ~0.68 | 0.695 | +1.5 puan | 36 |

Grafikteki deney hata çubukları, her deneğin dört fold doğruluğu önce
ortalandıktan sonra dokuz denek üzerinden hesaplanan 2 standart hatayı (2SE)
gösterir. Makaledeki şeklin hata çubukları da 2SE olarak tanımlanmıştır;
ancak özgün fold sınırları bilinmediğinden birebir istatistiksel eşdeğerlik
iddiası yapmıyoruz. Bu rapor anlamlılık testi sonucu değildir.

## Hangi aşamalar aynı, hangileri bizim seçimimiz?

| Aşama | Makaledeki yöntem | Bu çalışmadaki uygulama | Durum |
|---|---|---|---|
| Dataset | BCI Competition IV-2a SMR; 9 subjects, 22 EEG channels, 4 classes | Same dataset and class setup | **SAME** |
| Resampling | 250 Hz data resampled to 128 Hz | 250 -> 128 Hz before filtering | **SAME** |
| SMR filtering | Causal 3rd-order Butterworth, 4-40 Hz | Same filter family, order, band, and causal direction | **SAME** |
| Standardization | Exponential moving standardization, decay 0.999 | Same decay; epsilon 1e-4 is an undocumented implementation choice | **PARTIAL** |
| Epoch | 0.5-2.5 s after cue | Same cue-relative interval | **SAME** |
| EEGNet | EEGNet-4,2 and EEGNet-8,2; SMR temporal kernel 32 | Both variants, 32-sample kernel, within-subject dropout 0.5 | **SAME** |
| CNN training | Adam, categorical cross-entropy, 500 epochs; minimum validation loss | Same; batch size 16 and CPU/framework versions differ | **PARTIAL** |
| Within-subject CV | 4 blocks: 2 train, 1 validation, 1 test | Same fold sizes; four consecutive 72-trial block boundaries chosen here | **PARTIAL** |
| Reported metric | SMR accuracy; figure error bars are 2 standard errors | Four folds averaged per subject; 2SE across 9 subject means | **SAME** |
| Reference models | DeepConvNet, ShallowConvNet, FBCSP | Implemented; FBCSP grid and filtering of already-epoched samples are choices | **PARTIAL** |
| Cross-subject | 5 train subjects, 3 validation subjects, target official test set; 10 repeats | Implemented in runner, but not included in this completed run | **NOT RUN** |

## Önemli yorum

- En yakın sonuç FBCSP'de; EEGNet ve ShallowConvNet sonuçları makale grafiğine
  birkaç yüzde puan uzakta. DeepConvNet belirgin düşük ve ayrıca incelenmeye
  değer.
- Dört bloğun sınırları makalede tanımlanmamış. Bu deney, 288 denemeyi kayıt
  sırasıyla dört ardışık 72'lik bloğa bölüyor; başka sınırlar başka skor
  üretebilir.
- EMA epsilonu (`1e-4`), batch size (`16`), rastgele tohum ve FBCSP
  regularizasyon aralığı makalede belirtilmediği için açık uygulama
  tercihleridir.
- FBCSP kodu dokuz alt-bant filtresini çıkarılmış epoch'lara uygular; sürekli
  kayıt üzerinde filtreleme ile filtre kenar davranışı farklı olabilir.
- Denekler-arası 90 tekrar protokolü çalıştırıcıda uygulanmıştır fakat bu
  tamamlanmış denek-içi koşunun sonuçlarına dahil değildir.
- Paylaşılan `src/data.py` eski proje-özel hattır; bu sonuçları üreten kaynak
  `src/paper_smr.py` olmuştur.

## Kaynak

Lawhern et al., *EEGNet: a compact convolutional neural network for EEG-based
brain-computer interfaces*, J. Neural Eng. 15 (2018) 056013. SMR preprocessing
and EEGNet are described in journal pages 4-5; analysis protocol and Figure 3
in journal pages 7-8.
