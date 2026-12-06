# Adım 4.3–4.4 — metrikler ve kayıt-tekrarlı İHA komutu

Sınıflandırıcı, adım 4.2'de oturum T üzerinde dondurulan ayardır. Bu adımda yeni bir bant, pencere, bileşen sayısı veya ceza parametresi aranmadı. Oturum E skorları eşik seçimine girmedi.

Yeniden uydurulan (refit) doğruluklar `results/final_T_to_E.csv` ile dört ondalığa kadar aynıdır. Fark 0,001'i aşan denek yoktur.

## T üzerinde seçilen

Dondurulmuş modeller:

- 4 sınıf: CSP(6) + LDA, 8–30 Hz, STI'ye göre 2,5–5,5 s, Ledoit-Wolf. Güven skoru, LDA sınıf olasılıklarının en büyüğüdür (`predict_proba`).
- Sol/sağ: FBCSP + doğrusal SVM, 6 bileşen, deneysel kovaryans, aynı pencere. Güven skoru, karar fonksiyonunun mutlak değeridir. SVM'de olasılık yoktur; kalibrasyon yapılmadı.

Eşik kuralı, E açılmadan `src/uav.py` içindeki `THRESHOLD_RULE` metnidir ve `results/threshold_rule.txt` dosyasına yazılmıştır. Her denek ve her görev için skorlar, yalnız oturum T üzerinde katmanlı 5 katlı çapraz doğrulamadan gelir (`StratifiedKFold`, `shuffle=True`, `random_state=42`). Adaylar bu skorların 50, 60, 70, 80 ve 90. yüzdelikleridir. T denemelerinin en az yarısını kabul eden adaylar arasından, kabul edilen denemelerdeki doğruluğu en yüksek olan seçilir. Beraberlikte daha yüksek eşik durur.

Bu veri kümesinde 60. ve daha yüksek yüzdelikler, denemelerin yarısından azını kabul eder. Kural onları eler. Dokuz deneğin dokuzunda da seçilen eşik, T skorlarının 50. yüzdeliğidir. Kabul oranı her satırda 0,500'tür. Bu, E'ye bakılarak yapılmış bir arama değildir; kuralın bu adım genişliğindeki sonucudur.

Temsilci denekler yalnız 4 sınıf T kappasına göre kilitlendi (`results/ablation_T_cv.csv`): en iyi denek 3 (0,810), ortanca denek 9 (0,607), en kötü denek 5 (0,171). Sol/sağ T kappası bu seçimde kullanılmadı.

Aranmayan sabitler: oy uzunluğu 3; ileri hız 2,0 m/s; dönüş hızı 25 derece/s; kapı yarıçapı 8,0 m; ipucundan karara 3,5 s; komutlar arası duraklama 1,0 s.

## E üzerinde ölçülen sınıflandırma

Test kümesi değişmedi. 4 sınıfta 288, sol/sağda 144 deneme duruyor. Artefakt bayraklı denemeler testte kaldı. Sayılar 9 deneğin eşit ortalaması ± örneklem standart sapmasıdır (ddof=1).

| Görev | Doğruluk | Kappa | Makro F1 | ITR, 3,0 s | ITR, 4,5 s | Holm |
| --- | --- | --- | --- | --- | --- | --- |
| 4 sınıf | 0,637 ± 0,146 | 0,515 ± 0,195 | 0,613 ± 0,164 | 10,78 ± 6,92 | 7,18 ± 4,61 | 9/9 |
| sol/sağ | 0,827 ± 0,163 | 0,654 ± 0,325 | 0,822 ± 0,170 | 9,02 ± 6,41 | 6,02 ± 4,27 | 9/9 |

ITR, Wolpaw bit/dakikadır. Tablo, denek başına ITR'nin ortalamasıdır. Ortalama doğruluktan tek bir ITR hesaplanırsa sayılar daha düşüktür, çünkü fonksiyon doğrusal değildir: 4 sınıfta 3,0 s için 9,57 bit/dk, 4,5 s için 6,38; sol/sağda 6,72 ve 4,48. İki zaman varsayımı:

- 3,0 s yalnız pencere uzunluğudur (STI'ye göre 2,5–5,5 s).
- 4,5 s, ipucundan pencerenin sonuna kadar 3,5 s artı yazılı 1,0 s duraklamadır. Ölçülen işlem süresi bu iki kolonda yoktur.

Ölçülen tek-deneme `predict` süresi yaklaşık 0,47 ms (4 sınıf) ve 2,3 ms (sol/sağ) olduğundan, İHA döngüsüne eklenince çevrim 4,5005 s ve 4,502 s olur. ITR'yi değiştirmez.

Ortalama sınıf duyarlılığı (recall): 4 sınıfta sol el 0,478, sağ el 0,713, ayak 0,625, dil 0,730. Sol/sağda sol 0,769, sağ 0,886. Denek 2'de sol el duyarlılığı 0,069'dur; model o sınıfa neredeyse hiç gitmez.

Şansa karşı tek yönlü binom testi, doğru sayısı üzerindedir. Holm düzeltmesi her görevde ayrıdır; aile büyüklüğü 9'dur, 18 değildir. En zayıf 4 sınıf sonucu denek 5'tir: 127/288, ham ve Holm p = 1,43×10⁻¹². En zayıf sol/sağ sonucu denek 2'dir: 84/144, ham ve Holm p = 0,0275. Diğer 16 p değeri bunlardan küçüktür. Dokuz deneğin dokuzu, iki görevde de Holm sonrası 0,05'in altındadır.

İki görevin kappaları, 9 denek üzerinde eşleştirilmiş Wilcoxon işaretli sıra testiyle karşılaştırıldı. İstatistik 11, iki yönlü p = 0,203. Bu test keşif amaçlıdır (exploratory). Seçimde kullanılmadı. Dokuz çift, kappa farkını göstermek için küçüktür.

## İkincil artefakt deneyi

Bayraklı denemeler yalnız eğitimden çıkarıldı. Test aynı kaldı. Hiperparametre yeniden seçilmedi. Fark = ikincil − birincil. Pozitif fark, bayraklı eğitimi atmanın işe yaradığı anlamına gelir.

4 sınıfta ortalama doğruluk farkı −0,030 ± 0,049, kappa farkı −0,040 ± 0,066. Sol/sağda doğruluk −0,018 ± 0,046, kappa −0,035 ± 0,092. Ortalama olarak atmak iyileştirmedi. En büyük düşüş denek 9, 4 sınıftır: eğitimden 51 deneme çıktı, doğruluk 0,795'ten 0,653'e indi. En büyük artış denek 4, sol/sağdır: doğruluk +0,056. Hiçbir eğitim katı bir sınıfı tamamen kaybetmedi; kod bu durumda duracak şekilde yazıldı.

## İHA tekrarları

Bağlantı yoktur. `MavsdkAdapter.connected` yanlıştır. Sınıf, gövde çerçevesinde `forward_m_s`, `right_m_s`, `down_m_s`, `yaw_rate_rad_s` ve `duration_s` döndürür. 4 sınıfta dönüş yerinde yapılır (`constant_forward=False`). Sol/sağ dümeninde dönüş, sabit ileri hızla birlikte gider (`constant_forward=True`). Soket açılmadı. PX4 ve Gazebo başlatılmadı.

Komut eşlemesi: sol el = sola dönüş, sağ el = sağa dönüş, ayak = ileri, dil = havada tutuş (hover). Sol/sağ görevde kabul edilen dönüş, sabit ileri hızla birlikte gider. Ret ve oy beklerken komut hover'dır; konum ve yön değişmez.

Üç politika ayrıdır, üst üste bindirilmez:

1. Doğrudan karar.
2. Güven reddi. Skor, o deneğin T eşiğinin altındaysa hover. Ret, yanlış dönüş sayılmaz; doğru komutla da eşleşmez, doğru komut zaten hover değilse.
3. Son 3 ham tahminin çoğunluğu. Eşik kullanılmaz. İlk iki deneme tampon dolana kadar hover'dır (`waiting`); bu bir ret değildir. Üç sınıfın üçü de farklıysa hover'dır (`tie`). Karar, iki ekstra çevrim bekler. Karar gecikmesi yaklaşık 13,5 s'dir. Kinematik adım yine bir çevrimdir; araç her komutta üç kat uzağa gitmez.

Tekrar sırası her denekte `RandomState(42)` ile karılır. Aynı uzunluktaki oturumlar aynı indeks sırasını kullanır. Gecikme günlüğü: 3,5 s + ölçülen işlem + 1,0 s.

Kapılar, doğru etiket rotasının yay uzunluğunun yüzde 25, 50 ve 75 noktalarıdır. Üs, bu rotanın son noktasıdır; coğrafi başlangıç değildir. Yarıçap 8 m'dir. Konum, her komutun sonunda örneklenir. İleri adım 2,0 m/s × 4,5 s = 9,0 m'dir. Bir komuttaki dönüş 25 derece/s × 4,5 s = 112,5 derecedir. Yarıçap bir adımdan kısadır. Kapı, ancak bir örnek nokta topun içindeyse sayılır. Doğru etiket rotası kapıların üstünden geçtiği için referans uçuşu tamamlar. Bu sayılar E yollarına uydurulmadı.

4 sınıf referans yay uzunluğu 648 m'dir (yalnız 72 ileri komut yer değiştirir). Sol/sağ referans yay uzunluğu 1297 m'dir (kabul edilen her dönüş de ilerler).

Görev tamamlama, üç kapı ve üs sırayla ziyaret edilirse 1'dir. Üç temsilci denekte ve 100 Monte Carlo uçuşunda çözülen komutlarla tamamlama 0'dır. Referans uçuşların tamamı biter. Zaman aşımı, E akışının kendisidir: 4 sınıfta yaklaşık 1296 s, sol/sağda yaklaşık 648 s.

Kapıya varış (4 üzerinden), tamamlama 0 olsa da şunu gösterir:

| Denek | Görev | Doğrudan | Ret | Oy |
| --- | --- | --- | --- | --- |
| 3 | 4 sınıf | 0 | 0 | 0 |
| 9 | 4 sınıf | 0 | 0 | 0 |
| 5 | 4 sınıf | 0 | 0 | 0 |
| 3 | sol/sağ | 0 | 0 | 3 |
| 9 | sol/sağ | 3 | 3 | 3 |
| 5 | sol/sağ | 1 | 3 | 2 |

4 sınıfta ilk kapıya 8 m'den yaklaşılamadı. Sol/sağda bazı politikalar üç kapıya geldi, üsse 8 m kala bitiremedi.

Komut başarısı, çıkan komutun doğru etiketin komutuna eşit olmasıdır. Ret, doğru komut hover değilse başarı değildir.

| Denek | Görev | Politika | Komut başarısı | Ret oranı | Yol hatası (m) | Yanlış dönüş |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | 4 sınıf | doğrudan | 0,747 | 0 | 54,1 | 15 |
| 3 | 4 sınıf | ret | 0,611 | 0,479 | 48,0 | 2 |
| 3 | 4 sınıf | oy | 0,424 | 0 | 59,4 | 29 |
| 9 | 4 sınıf | doğrudan | 0,795 | 0 | 95,9 | 25 |
| 9 | 4 sınıf | ret | 0,583 | 0,451 | 55,7 | 5 |
| 9 | 4 sınıf | oy | 0,458 | 0 | 100,2 | 32 |
| 5 | 4 sınıf | doğrudan | 0,441 | 0 | 84,0 | 97 |
| 5 | 4 sınıf | ret | 0,372 | 0,410 | 72,8 | 56 |
| 5 | 4 sınıf | oy | 0,313 | 0 | 73,2 | 100 |
| 3 | sol/sağ | doğrudan | 0,924 | 0 | 61,1 | 11 |
| 3 | sol/sağ | ret | 0,472 | 0,528 | 34,1 | 0 |
| 3 | sol/sağ | oy | 0,674 | 0 | 28,4 | 45 |
| 9 | sol/sağ | doğrudan | 0,917 | 0 | 35,0 | 12 |
| 9 | sol/sağ | ret | 0,639 | 0,340 | 31,0 | 3 |
| 9 | sol/sağ | oy | 0,674 | 0 | 31,7 | 45 |
| 5 | sol/sağ | doğrudan | 0,896 | 0 | 47,1 | 15 |
| 5 | sol/sağ | ret | 0,472 | 0,521 | 32,3 | 1 |
| 5 | sol/sağ | oy | 0,715 | 0 | 36,5 | 39 |

Ret, yanlış dönüşü ve yol hatasını düşürür, komut başarısını da düşürür. Oy, karışık bir ipucu sırasında komut başarısını düşürür: son üç deneme çoğu zaman aynı sınıf değildir. 4 sınıfta beraberlik (tie) denek 3, 9 ve 5 için 94, 91 ve 70 denemedir. İki sınıfta üç oyluk bir beraberlik çıkmaz; iki sınıftan biri her zaman çoğunluktadır.

Monte Carlo gürültü modeli, E'nin ortalama satır-normalize karışıklık matrisidir. Her denek eşit ağırlıklıdır. Gerçek dizi, her sınıftan 72 denemenin `RandomState(42)` ile karılmış halidir; bir deneğin E dosyası değildir. Tahmin, o satırdan çekilir. Çekilişin güven skoru, aynı (doğru, tahmin) hücresindeki E skorlarından denekler birleştirilerek yeniden örneklenir. Eşik, dokuz T eşiğinin ortancasıdır ve bu uçuşlara göre değiştirilmedi: 4 sınıfta 0,818 (olasılık), sol/sağda 1,158 (mutlak karar değeri). İki eşik aynı ölçekte değildir. Çekilişler `RandomState(43)` ile 100 kez yinelenir. Tamamlama 100 uçuşun 100'ünde de 0'dır.

| Görev | Politika | Komut başarısı | Ret | Yol hatası (m) | Yanlış dönüş |
| --- | --- | --- | --- | --- | --- |
| 4 sınıf | doğrudan | 0,638 ± 0,030 | 0 | 68,6 ± 24,7 | 41,3 ± 5,8 |
| 4 sınıf | ret | 0,489 ± 0,025 | 0,570 ± 0,030 | 51,3 ± 12,7 | 7,1 ± 2,7 |
| 4 sınıf | oy | 0,385 ± 0,024 | 0 | 81,5 ± 25,9 | 37,8 ± 6,2 |
| sol/sağ | doğrudan | 0,827 ± 0,030 | 0 | 61,0 ± 19,5 | 25,0 ± 4,3 |
| sol/sağ | ret | 0,403 ± 0,039 | 0,571 ± 0,040 | 56,9 ± 17,3 | 3,7 ± 2,0 |
| sol/sağ | oy | 0,623 ± 0,027 | 0 | 62,2 ± 15,1 | 52,3 ± 3,8 |

## Sınırlar

Eşik adayları 10 puan aralıklıdır ve yarı-deneme kuralı yalnız ortancayı bırakır. Daha sıkı bir ret, bu kuralın dışındadır; E'ye bakılarak sıkılaştırılmadı.

Görev, 9 m'lik adım ve 8 m'lik yarıçapla zordur. Tamamlama oranının 0 olması, sınıflandırmanın şansta olduğu anlamına gelmez. Binom testleri şansın üstündedir. Araç, bir yanlış dönüşten sonra kapı örneğinin 8 m yakınına inemez.

Oy politikası, komutun birkaç deneme boyunca sabit kaldığı bir görev için düşünülmüştür. Buradaki ipucu sırası karışıktır.

Monte Carlo, E karışıklık matrisini gürültü modeli olarak kullanır. Eşik seçmez. Yine de E'nin hata örüntüsünü taşır; yeni bir denekmiş gibi okunmamalıdır.

`MavsdkAdapter` bağlanmamıştır. Gerçek zamanlı EEG akışı yoktur.

## Dosyalar

- `notebooks/08_metrics_uav.py`: T eşiği, E metrikleri, ikincil eğitim, tekrar ve Monte Carlo.
- `src/uav.py`: kinematik, politikalar, eşik kuralı, bağlı olmayan adaptör.
- `results/metrics_summary.csv`, `results/metrics_summary.tex`, `results/e_predictions.csv`, `results/confusion_counts.csv`
- `results/uav_simulation_summary.csv`, `results/uav_decision_log.csv`, `results/uav_monte_carlo_runs.csv`
- `figures/metrics_per_subject.png`, `figures/uav_trajectories_4class.png`, `figures/uav_trajectories_2class.png`, `figures/uav_command_timeline.png`

## Öğrenme soruları

1. Yüzdelik adaylar 50, 60, 70, 80, 90 iken "denemelerin en az yarısını kabul et" kuralı neden pratikte yalnız 50. yüzdeliği bırakır?
2. Denek ITR'lerinin ortalaması, ortalama doğruluktan hesaplanan ITR'den neden büyüktür?
3. Denek 2 sol/sağda Holm p = 0,027 ile şansın üstündeyken, aynı deneğin 4 sınıf sol-el duyarlılığı neden 0,069 kalabilir?
4. Karışık bir ipucu sırasında üçlü oy, tek deneme doğruluğu yüksek olsa bile komut başarısını neden düşürür?
5. Ret yolu hatasını azaltırken görev tamamlama neden 0 kalır? 9 m'lik adım ile 8 m'lik yarıçap bu sonuçta ne işe yarar?
