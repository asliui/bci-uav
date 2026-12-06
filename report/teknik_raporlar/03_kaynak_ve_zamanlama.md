# Kaynak tutarlılığı ve zamanlama tanı testi

Bu not, onaylanan 3.4–3.6 adımından sonraki iki kontrolün sonucudur. Sınıflandırıcı eğitimi yapılmadı; hiçbir deneme silinmedi. Oturum E, tanı testinde ve ERD figüründe kullanılmadı.

## Kontrol A — MOABB hangi dosyayı okuyor?

`BNCI2014_001.get_data`, yüklemeden önce NEMAR `sourcedata` deposunu doldurmaya çalışır ve yüklemeyi `active_sourcedata_store` içinde yapar. Dosyayı seçen çağrı `moabb.datasets.download.data_dl` içindedir. Hedef dosya diskte varsa depodan kopyalanmaz; `loadmat` yoluna bu hedef gider.

Sağlayıcı (`provider`) bu çalıştırmada `auto` idi. Depo yolu `data/mne_data/NEMAR/nm000139/sourcedata` olarak duruyordu. Buna rağmen 9 deneğin T ve E oturumlarının 18'i de şu BNCI kopyasından çözüldü:

`data/mne_data/MNE-bnci-data/~bci/database/001-2014/A{denek:02d}{T|E}.mat`

Hiçbir oturum NEMAR kopyasından okunmadı. Yükleyici kodu değiştirilmedi.

Diskte ayrıca dört NEMAR kopyası vardı (`A01T`, `A01E`, `A04T`, `A04E`). Okuma yolu olmadıkları için zorunlu karşılaştırma değildi; yine de BNCI kopyalarıyla karşılaştırıldılar. Dört dosyada da şekil, örnekleme hızı, ilk/son deneme indeksleri, sınıf sayıları, artefakt bayrakları ve ilk 22 sütunun (EEG) SHA-256 özeti aynıydı.

BNCI kopyasına sabitlemek, kodu değiştirmeden, süreç ortamında ve `get_data` çağrısından önce yapılabilir:

```python
import os
os.environ["MOABB_DOWNLOAD_PROVIDER"] = "upstream"
```

Bu değişken MNE yapılandırmasının önüne geçer, NEMAR ön-indirmesini kapatır ve depoyu devre dışı bırakır. `moabb.set_download_provider("upstream")` aynı işi görür fakat kullanıcı genelindeki MNE yapılandırma dosyasına yazar; bu çalışmada o çağrı yapılmadı. Mevcut dosyalar dururken `auto` da BNCI dosyasını okur. `upstream` ek olarak, eksik NEMAR kopyası indirilmesini engeller.

## Kontrol B — ipucu öncesi ve sonrası

Yöntem, oturum T, 22 EEG kanalı. EOG ve STI öznitelik değildir. Sürekli kayda 8–30 Hz sıfır fazlı FIR (`phase="zero"`, `firwin`) uygulandı, sonra STI'ye göre epoklandı. Çekirdek 413 örnektir (1,648 s); sıfır faz, yaklaşık 0,82 s ileri ve geri bakar. Pencereler: ipucu öncesi [0,0, 2,0] s, ipucu sonrası [2,5, 4,5] s. Katmanlı 5 katlı çapraz doğrulama, her eğitim katında yeniden uydurulan CSP (6 bileşen, `log=True`, `reg=None`) ve LDA. Artefaktlı denemeler duruyor. 288 epok, deneme düşmedi. Şans: 4 sınıf %25, sol/sağ %50. Ipucu öncesi için 50 etiket permütasyonu. p = (1 + gözlenen kadar veya daha yüksek permütasyon sayısı) / 51. Std, beş katın örneklem standart sapmasıdır.

Doğruluk, ortalama ± std. Permütasyon yalnız ipucu öncesi sütunundadır.

| Denek | 4 sınıf öncesi | p | 4 sınıf sonrası | Sol/sağ öncesi | p | Sol/sağ sonrası |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 27,5 ± 9,2 | 0,22 | 78,8 ± 2,7 | 54,1 ± 7,4 | 0,24 | 88,9 ± 5,1 |
| 2 | 21,9 ± 5,2 | 0,84 | 48,6 ± 5,1 | 43,7 ± 12,7 | 0,92 | 59,1 ± 5,2 |
| 3 | 27,4 ± 7,6 | 0,16 | 86,5 ± 5,5 | 58,3 ± 7,7 | 0,059 | 97,2 ± 2,9 |
| 4 | 25,7 ± 7,2 | 0,47 | 51,0 ± 5,2 | 46,5 ± 5,7 | 0,61 | 69,4 ± 11,1 |
| 5 | 26,1 ± 4,9 | 0,33 | 41,3 ± 5,6 | 48,6 ± 4,0 | 0,55 | 56,8 ± 12,0 |
| 6 | 25,4 ± 4,4 | 0,29 | 47,2 ± 5,9 | 44,4 ± 4,3 | 0,88 | 63,1 ± 12,0 |
| 7 | 30,5 ± 2,4 | 0,039 | 73,6 ± 6,8 | 46,5 ± 7,1 | 0,82 | 71,5 ± 6,8 |
| 8 | 26,4 ± 7,4 | 0,39 | 80,6 ± 2,8 | 56,9 ± 9,3 | 0,059 | 96,5 ± 4,4 |
| 9 | 31,3 ± 4,5 | 0,039 | 75,0 ± 6,0 | 55,6 ± 8,2 | 0,12 | 93,7 ± 3,0 |

Ipucu sonrası, her denekte ve her iki görevde şansın üstündedir. Ipucu öncesi çoğu denekte permütasyon dağılımıyla uyumludur. İki sonuç bu 50 permütasyon eşiğinin üstündedir: denek 7 ve denek 9, 4 sınıf, yaklaşık 5–6 puan. İki sol/sağ sonucu eşiğin hemen dışındadır: denek 3 ve 8, p=0,059. Bu küçük fark gizlenmemelidir.

Olası nedenler, kanıtlanmış bir hata olarak değil:

1. Sıfır fazlı filtrenin yaklaşık 0,82 s'lik geriye bakışı, ipucundan sonraki gücü [0, 2] s penceresinin sonuna taşıyabilir. Ipucu sonrası en yüksek denekler, ipucu öncesi de hafif yükselen deneklerdir.
2. Pencere t=2,0 örneğini, yani ipucu anını, içerir.
3. On sekiz ipucu öncesi testi vardır. p=0,039 iki kez, çoklu test altında tek başına güçlü bir keşif değildir. 50 permütasyon p'yi yaklaşık 0,02 adımlarla verir.
4. Çapraz doğrulama sızıntısı bu deseni açıklamaz: CSP ve LDA yalnız eğitim katında uydurulur. STI öznitelik değildir. Oturum E kullanılmadı.
5. Genel bir etiket sırası hatası her deneğin ipucu öncesini yükseltirdi. Denek 2 ve 6 şansta veya altındadır.

### Dipnot — denek 7 ve 9, pencere [0,0, 1,0] s

Aynı sıfır fazlı 8–30 Hz CSP(6)+LDA hattı, oturum T, artefaktlı denemeler duruyor. Permütasyon sayısı 200. p = (1 + gözlenen kadar veya daha yüksek permütasyon sayısı) / 201. Bu pencere ipucu anını içermez.

| Denek | Görev | Doğruluk | Permütasyon ort. | n_ge | p |
|---:|---|---:|---:|---:|---:|
| 7 | 4 sınıf | 24,6 ± 4,5 | 25,1 | 116 | 0,58 |
| 7 | sol/sağ | 48,7 ± 7,4 | 50,6 | 136 | 0,68 |
| 9 | 4 sınıf | 28,1 ± 3,7 | 25,1 | 30 | 0,15 |
| 9 | sol/sağ | 55,0 ± 8,0 | 50,9 | 36 | 0,18 |

[0, 2] s penceresinde eşiğin üstünde olan iki 4-sınıf sonucu (denek 7: %30,5, p=0,039; denek 9: %31,3, p=0,039) bu pencerede eşiğin altında kalır. Ipucu öncesi doğruluk şansa iner. Denek 9'un 4-sınıf nokta tahmini %28,1'dir; 200 permütasyonun 30'u bunu karşılar, yani permütasyon dağılımından ayrı değildir. Kısa pencerenin şansa düşmesi, [0, 2] s yükselişinin ipucuna yakın son saniyeyle, dolayısıyla sıfır fazlı filtrenin geriye bakışıyla uyumludur. Kod: `notebooks/06_precue_short_window.py`.

Tablo `results/timing_diagnostic.csv` dosyasındadır. Kod `notebooks/05_timing_diagnostic.py` içindedir.

## ERD/ERS figürü

`figures/erd_lateralization_subject1.png`. Denek 1, oturum T, C3 ve C4, sol ve sağ el, 8–30 Hz. Güç, karesi alınmış sinyalin deneme ortalamasıdır. Yüzde değişim, [0,5, 1,5] s taban çizgisine göredir. Görüntü için 0,25 s hareketli ortalama kullanılmıştır. Artefaktlı denemeler durur. Yanal eğri: (C4−C3)_sağ − (C4−C3)_sol.

Figürde 0–0,5 s arasında her iki kanalda da büyük pozitif sapma vardır. Ipucundan sonra sağ el, C3'te yaklaşık −%20'ye iner; sol el C3'te sıfıra yakın veya hafif pozitif kalır. C4'te iki sınıf birbirine yakındır. Yanal eğri ipucundan sonra çoğunlukla pozitiftir ve [2, 6] boyunca düz bir basamak değildir.

## Öğrenme soruları

1. `data_dl` hedef dosya varken neden NEMAR kopyasını açmaz?
2. Sıfır fazlı filtrenin ipucu öncesi doğruluğu nasıl yükseltebilir?
3. Permütasyon p değeri 0,039 iken neden “ipucu öncesi bilgi vardır” denmez?
4. CSP neden test katında değil, yalnız eğitim katında uydurulur?
5. Yanal eğrideki pozitif değer, C3'teki sağ-el ERD'si ile nasıl ilişkilidir?
