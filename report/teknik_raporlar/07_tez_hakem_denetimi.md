# Tez taslağı hakem denetimi

Denetlenen belge: `Proje_Taslagi_v4_Duzenlenmis.docx`  
Denetlenen proje: `bci-uav`  
Tarih: 19 Aralık 2026

Bu denetimde deneyler yeniden çalıştırılmadı. Ham EEG’den doğruluk, kappa veya uçuş sonucu üretilmedi. Mevcut CSV satırlarından ortalama ve standart sapma yeniden hesaplandı. Lawhern (2018) iddiaları, proje klasöründeki kod ve sonuç dosyalarıyla karşılaştırıldı. Kanıtı bulunmayan sayı doğrulanmış kabul edilmedi.

## Genel hüküm

Proje-özel T→E sınıflandırma sayıları ve iki sınıflı kapalı döngü Tablo 3.3 sayıları, mevcut CSV dosyalarıyla yuvarlama farkı dışında uyumludur. Lawhern-uyumlu denek-içi deneyin tamamlandığı ve Tablo 3.2’deki doğrulukların ölçüldüğü iddiası, denetlenen klasörlerde kod veya sonuç dosyasıyla desteklenmemektedir. Yöntem bölümündeki bazı CSP denklemleri ve çok sınıflı CSP ifadesi, çalışan kodla aynı işlemi tarif etmemektedir.

## Bulgular

### B1. Lawhern-uyumlu deneyin tamamlandığı iddiası

- Tezdeki bölüm ve ifade: Özet, “Lawhern ve ark. [9] tarafından tanımlanan SMR ön işleme ve EEGNet yaklaşımı uygulanmış”; Bölüm 3.1, “beş model için toplam 180 model-kat değerlendirmesi tamamlanmıştır”; Bölüm 4, “beş sınıflandırıcıyla dokuz denekli denek-içi analiz tamamlanmıştır”; Tablo A.1, “Denek içi tamamlandı”.
- İlgili kod: `bci-uav` içinde EEGNet, Butterworth, 128 Hz yeniden örnekleme, EMA veya `paper_smr` üreten bir betik yoktur. `src/` ve `notebooks/` taramasında bu adlar geçmemektedir.
- Tutarsızlık: Tez, beş modelin dört katlı denek-içi karşılaştırmasını yapılmış bir deney olarak sunar. Denetlenen proje klasöründe bu deneyi üreten kod bulunamadı.
- Önem: Kritik
- Önerilen düzeltme: Deney gerçekten başka bir klasörde yapıldıysa kod, kat skorları ve ortam kaydı tez ekine konmalıdır. Bu dosyalar yoksa “tamamlandı” ifadesi ve Tablo 3.2 kaldırılmalı veya “planlandı, sonuç dosyası yok” diye düzeltilmelidir.

### B2. Tablo 3.2 doğrulukları

- Tezdeki bölüm ve ifade: Özet ve Tablo 3.2: EEGNet-4,2 %59,8 ± 12,0; EEGNet-8,2 %62,8 ± 11,4; DeepConvNet %38,7 ± 9,7; ShallowConvNet %64,6 ± 10,6; FBCSP %69,5 ± 11,3. Şekil 3.1 aynı değerleri gösterir.
- İlgili kod: Ek-A’daki yol `Lawhern_2018_J._Neural_Eng._15_056013/results/paper_smr/paper_20261219_031440/` (`summary.csv`, `fold_scores.csv`, `paper_comparison.csv`). Bu yol `bci-uav` içinde ve `bitirme kaynaklar` altında bulunamadı.
- Tutarsızlık: Tablo 3.2 ile Şekil 3.1 birbirleriyle aynı sayıları taşır. Bu sayıları üreten kat skorları denetlenen dosyalarda yoktur. ±2 standart hata da kat skorları olmadan doğrulanamaz.
- Önem: Kritik
- Önerilen düzeltme: Kat bazlı skor dosyası eklenmeden bu ortalamalar sonuç olarak yazılmamalıdır. Şekil 3’ten yaklaşık okunan karşılaştırma değerleri de bu denetimde grafikten yeniden ölçülmedi; tez bunları zaten yaklaşık diye işaretlemektedir.

### B3. Kayıp ve kat kayıtları

- Tezdeki bölüm ve ifade: Bölüm 2.2.3, “Eğitim ve doğrulama kaybı her kat için kaydedildi.”
- İlgili kod: Proje `results/` klasöründe kayıp eğrisi veya kat skor dosyası yoktur.
- Tutarsızlık: Kaydedildiği söylenen eğitim/doğrulama kayıpları denetlenen çıktılarda yoktur.
- Önem: Kritik
- Önerilen düzeltme: Kayıp dosyaları eklenmeli, yoksa bu cümle çıkarılmalıdır.

### B4. Ek-A çıktı yolu ve denekler-arası protokol

- Tezdeki bölüm ve ifade: Ek-A, Lawhern çıktı yolunu verir. Bölüm 3.2, “Denekler arası 90 tekrarlı Lawhern protokolü çalışma klasöründe tanımlanmış olmakla birlikte tamamlanmış sonuç kümesine dahil değildir.”
- İlgili kod: `bci-uav` içinde 90 tekrarlı denekler-arası protokol tanımı bulunamadı. Ek-A yolu da bulunamadı.
- Tutarsızlık: Tamamlanmadığı söylenen protokolün “tanımlanmış” olduğu iddiası, denetlenen çalışma klasöründe karşılıksızdır. Tamamlandığı söylenen denek-içi çıktının yolu da boştur.
- Önem: Kritik
- Önerilen düzeltme: Protokol dosyası ve çıktı klasörü gerçek konumlarıyla verilmeli; yoksa bu cümleler düzeltilmelidir. Tezdeki GitHub adresi bu denetimde açılmadı; uzak depo içeriği doğrulanmış sayılmadı.

### B5. Lawhern ön işleme metni ile makale

- Tezdeki bölüm ve ifade: Bölüm 2.1, 250→128 Hz, nedensel üçüncü derece Butterworth 4–40 Hz, EMA sönümü 0,999, ipucundan 0,5–2,5 s epok.
- İlgili kaynak: Lawhern ve ark. (2018) Bölüm 2.1, PDF satırları 337–349. Makale metni bu adımları aynı şekilde yazar.
- Tutarsızlık: Tez metni makale metniyle uyumludur. Bu adımların yerelde uygulandığını gösteren kod yoktur. Uyum, uygulamanın kanıtı değildir.
- Önem: Orta (uygulama kanıtı B1’de Kritik)
- Önerilen düzeltme: Ön işleme kodu ve ara çıktı eklenmeden “uygulandı” denmemelidir.

### B6. 144/72/72 bölmesi ve makaledeki 192 deneme

- Tezdeki bölüm ve ifade: Bölüm 2.1 ve 3.4, 288 denemenin dört ardışık 72’lik bloğa ayrıldığı; tartışmada Lawhern’in 192 eğitim denemesinden söz ettiği.
- İlgili kaynak: Lawhern Bölüm 2.3, PDF satırları 617–620: iki blok eğitim, bir blok doğrulama, bir blok test. Tartışma, PDF satırları 1048–1050: “SMR dataset has only 192 training trials”.
- Tutarsızlık: Tezin 192 aktarımı makale tartışmasıyla uyumludur. Makalenin yöntem cümlesi ile 192 sayısı, blok büyüklüğü açıklanmadan birbirine kilitlenemez. Tez bunu sınırlılık olarak yazmıştır. Yerel bölmenin gerçekten 144/72/72 olduğu kat dosyası olmadığı için doğrulanamadı.
- Önem: Orta
- Önerilen düzeltme: Blok indeksleri ve her kattaki deneme kimlikleri yayımlanmalıdır.

### B7. EEGNet mimari metni

- Tezdeki bölüm ve ifade: Bölüm 2.2.3 ve Tablo 2.1: SMR için 32 örneklik çekirdek; parametre sayıları 152.219, 40.644, 1.716 ve 796; “bu çalışmada yeniden sayılmış parametre ölçümü değildir.”
- İlgili kaynak: Lawhern Tablo 2 genel çekirdeği (1, 64) verir. Tablo 3 dipnotu ve Bölüm 2.3, PDF satırları 560 ve 657–659, SMR için çekirdek uzunluğunu 32 yapar. Tablo 3 SMR satırı tezdeki dört parametre sayısıyla aynıdır. Şekil 2.2, uzamsal katmanda max norm = 1 ve yoğun katmanda max norm = 0,25 gösterir.
- Tutarsızlık: Parametre sayıları ve 32 örneklik SMR çekirdeği makaleyle uyumludur. Bölüm 2.2.3 düz metni yalnız `max_norm = 0,25` der; uzamsal katmanın max norm = 1 kısıtını yazmaz. Bu mimarinin yerelde kurulduğunu gösteren kod yoktur.
- Önem: Düşük (metin eksikliği); uygulama kanıtı B1’de Kritik
- Önerilen düzeltme: Düz metne uzamsal katman kısıtı max norm = 1 eklenmelidir.

### B8. Proje hattında 128 Hz cümlesi

- Tezdeki bölüm ve ifade: Bölüm 2.1 ilk paragraf, “Veriler 250 Hz'den 128 Hz'e yeniden örneklendi.”
- İlgili kod: `src/mi.py` satır 43, `SFREQ = 250.0`. `load_band_epochs` satır 98–117, 250 Hz kayıt üzerinde FIR uygular. Yeniden örnekleme çağrısı yoktur.
- Tutarsızlık: İlk paragraf, yeniden örneklemeyi veri kümesinin genel işlemi gibi yazar. Proje-özel T→E hattı 250 Hz’de kalır. Sonraki paragraf iki hattı ayırır; ilk cümle yine de geneldir.
- Önem: Orta
- Önerilen düzeltme: 128 Hz cümlesi yalnız Lawhern hattına bağlanmalıdır.

### B9. Proje-özel filtre, bant ve pencere

- Tezdeki bölüm ve ifade: Bölüm 2.1, proje hattında nedensel minimum fazlı FIR; Bölüm 2.2.1, CSP(6)+LDA, 8–30 Hz, STI’ye göre 2,5–5,5 s, Ledoit–Wolf; Bölüm 2.2.2, sol/sağ hatta sekiz alt bant, 4–36 Hz, 4 Hz genişlik.
- İlgili kod: `src/protocol.py` satır 12–16 FIR ve minimum faz; satır 31, 8–30 Hz; satır 33–42, sekiz bant 4–8 … 32–36; satır 49–50, `EPOCH_TMIN = 2.5`, `EPOCH_TMAX = 5.5`. `src/mi.py` satır 110–117 sürekli kayda filtre; satır 125–129 epok. `results/final_T_to_E.csv` seçilen dört sınıf satırında `csp_lda`, `8-30`, `2.5`, `5.5`, `6`, `ledoit_wolf`; sol/sağ satırında `fbcsp_svm`, sekiz bant, `empirical`.
- Tutarsızlık: Bu seçilmiş ayarlar kod ve CSV ile uyumludur. Tez, FBCSP’de kat içi özellik seçiminin karşılıklı bilgi ile 6 öznitelik tuttuğunu, SVM’de `C = 1` olduğunu ve CAR’ın kapalı olduğunu yazmaz. `src/protocol.py` satır 19–20 ve satır 74–75; `src/mi.py` satır 233–241 ve 277.
- Önem: Düşük
- Önerilen düzeltme: Seçilen hattın eksik hiperparametreleri yöntem bölümüne eklenmelidir.

### B10. Dört sınıflı CSP’nin bire-karşı-tümü olduğu iddiası

- Tezdeki bölüm ve ifade: Bölüm 2.2.1, “CSP+LDA, dört sınıf için bire-karşı-tümü stratejisiyle değerlendirildi.”
- İlgili kod: `src/mi.py` satır 253–266, tek bir `mne.decoding.CSP` ve tek bir LDA kurar; OVR sarmalayıcı yoktur. MNE 1.13.2 `csp.py` satır 32–33, çok sınıflı çözümü Grosse-Wentrup ve Buss (2008) yöntemine bağlar. Aynı dosya satır 237–240, ikiden fazla sınıfta `component_order='alternate'` kullanımını reddeder. Proje `component_order="mutual_info"` kullanır (`src/mi.py` satır 262).
- Tutarsızlık: Kod, dört sınıf için ayrı bire-karşı-tümü CSP sınıflandırıcıları eğitmez. Tezdeki OVR ifadesi bu uygulamayı tarif etmez.
- Önem: Orta
- Önerilen düzeltme: Yöntem, kullanılan MNE çok sınıflı CSP ve karşılıklı bilgi sıralamasını yazmalıdır.

### B11. Denklem (2.1) ve iz normalizasyonu

- Tezdeki bölüm ve ifade: Denklem (2.1), Σ = XXᵀ / iz(XXᵀ). Sembol listesi X’i tek denemelik C × T matris olarak tanımlar.
- İlgili kod: `src/mi.py` satır 257–263, `CSP(...)` çağrısında `norm_trace` verilmez. MNE `csp.py` satır 130, varsayılan `norm_trace=False`.
- Tutarsızlık: Tez denklemi iz ile normalize edilmiş kovaryansı yazar. Kod bu normalizasyonu açmaz. Denklem ayrıca sınıf kovaryansının denemeler üzerinden ortalamasını göstermez.
- Önem: Orta
- Önerilen düzeltme: Denklem, kodun kullandığı kovaryans kestirimine, Ledoit–Wolf seçeneğine ve sınıf ortalamasına göre yeniden yazılmalıdır.

### B12. Denklem (2.2) ve log-varyans

- Tezdeki bölüm ve ifade: Denklem (2.2), fⱼ = log( var(Zⱼ) / Σₖ₌₁^{2m} var(Zₖ) ). Metin, ilk ve son m filtrenin seçildiğini söyler.
- İlgili kod: `src/mi.py` satır 261, `log=True`. MNE `csp.py` satır 299–303, özellik olarak `log(ortalama kare)` hesaplar; bileşen varyanslarının toplamına bölme yoktur. Bileşen seçimi `mutual_info` sırasıdır, “ilk ve son m” kuralı değildir (`src/mi.py` satır 262; MNE `csp.py` satır 92).
- Tutarsızlık: Yazılı öznitelik, kodun ürettiği log-güç özniteliği değildir. Dört sınıflı hatta “ilk ve son m” seçimi de kodla uyuşmaz. CSP(6) için 2m = 6 yorumu yalnız iki sınıflı klasik CSP seçimine aittir.
- Önem: Orta
- Önerilen düzeltme: Denklem (2.2), MNE’nin log ortalama güç tanımına çekilmeli; bileşen seçimi karşılıklı bilgi olarak yazılmalıdır.

### B13. T/E ayrımı

- Tezdeki bölüm ve ifade: Bölüm 2.1 ve 2.2.1, seçim yalnız T oturumunda, E bir kez test.
- İlgili kod: `src/config.py` satır 35–39. `src/protocol.py` satır 63–71, seçim kuralı E kullanmaz. `src/mi.py` satır 292–298, kat modeli yalnız eğitim indekslerine uyar. `notebooks/08_metrics_uav.py` satır 183–194, eşik T dışı kat skorlarından seçilir, E bir kez tahmin edilir.
- Tutarsızlık: Denetlenen kod yolu, seçimi T ile sınırlar. Bu denetimde ham veriden yeniden eğitim yapılmadığı için sızıntı yokluğu deney tekrarıyla kapatılmış değildir. Tez, seçim ölçütünün dokuz denek ortalama kappa olduğunu yazmaz (`src/protocol.py` satır 63–66).
- Önem: Düşük (ölçütün yazılmaması). Sızıntı iddiası için kod incelemesi olumsuz bir E kullanımı göstermedi.
- Önerilen düzeltme: Seçim ölçütü ve eşitlik bozma sırası yönteme eklenmelidir.

### B14. T→E doğruluk, kappa ve makro-F1

- Tezdeki bölüm ve ifade: Bölüm 3.2, dört sınıf %63,66 ± %14,64, kappa 0,515 ± 0,195, makro-F1 0,613 ± 0,164; sol/sağ %82,72 ± %16,25, kappa 0,654 ± 0,325, makro-F1 0,822 ± 0,170. Ortalama ± örneklem standart sapması.
- İlgili kod: `src/mi.py` satır 394–396, `accuracy_score`, `cohen_kappa_score`, `f1_score(..., average="macro")`. Satır 416, `std(ddof=1)`. `results/final_T_to_E.csv` ortalama satırları: dört sınıf 0,636574, 0,515432, 0,613222; sol/sağ 0,827160, 0,654321, 0,822351. Bu denetimde dokuz denek satırından ortalama ve `ddof=1` standart sapma yeniden hesaplandı; CSV ortalama satırlarıyla aynı çıktı.
- Tutarsızlık: Yuvarlanmış tez sayıları CSV ile uyumludur. “± %14,64” yazımı, yüzde puan cinsinden standart sapmayı göreli yüzde gibi okutabilir. Denklem (2.4) kappa formülü κ = (pₒ − pₑ)/(1 − pₑ) standart tanımdır. Aynı paragraftaki “dengeli dört sınıfta şans doğruluğu %25” ifadesi pₑ tanımı değildir; dengeli etiket için şans doğruluğudur.
- Önem: Düşük
- Önerilen düzeltme: Belirsizlik “yüzde puan” diye yazılmalı; şans doğruluğu ile pₑ ayrı cümlelerde verilmelidir.

### B15. SVM güven skoru ve eşik kuralı

- Tezdeki bölüm ve ifade: Bölüm 2.3 ve Denklem (2.3), g(x) = |f_SVM(x)|; skor olasılık değildir; τ, 0–1 ile sınırlı değildir; en az %50 kabul koşulu; eşik T’de seçilir, E’de değişmez.
- İlgili kod: `notebooks/08_metrics_uav.py` satır 77–81, sol/sağ güveni `abs(decision_function)`. `src/uav.py` satır 188–203, adaylar 50–90. yüzdelik; kabul oranı 0,50’nin altındaki aday elenir. `results/metrics_summary.csv` sol/sağ satırlarında `t_accept_rate` dokuz denekte 0,5’tir. `results/e_predictions.csv` sol/sağ güven değerleri 0,0015 ile 5,849 arasındadır.
- Tutarsızlık: Skor tanımı ve E’de eşiğin değiştirilmemesi kodla uyumludur. Kural metni doğrudur; fakat kayıtlı sonuçta her denekte seçilen eşik, T skorlarının 50. yüzdeliğidir. Tez, daha yüksek bir yüzdeliğin seçildiğini söylemez; yine de okur, kabul oranı yarıda kalan bir medyan eşiğin kullanıldığını tablodan göremez.
- Önem: Orta
- Önerilen düzeltme: Her deneğin seçilen yüzdeliği ve T kabul oranı sonuç bölümüne eklenmelidir.

### B16. Kapalı döngü kinematiği

- Tezdeki bölüm ve ifade: Bölüm 2.4, 15° dönüş ve 3 m ilerleme; hata 15° altındaysa yön korunur; 10 m yarıçap, 400 komut, 4,5 s, 100 tekrar; E tahminleri istenen sınıftan yerine koyarak örneklenir. Şekil 2.3, |Hata| < 15° ise yönü koru; ardından mevcut yönde 3 m ilerle.
- İlgili kod: `src/sim2d.py` satır 12–18 ve 46–66. Dönüş yalnız `error > 15°` veya `error < -15°` iken istenir. Adım önce sapma, sonra yeni baş yönünde 3 m’dir. `notebooks/09_closed_loop.py` satır 85–94, istenen sınıfın E havuzundan yerine koyarak örnekler; eşik açıksa `confidence < threshold` yönü korur.
- Tutarsızlık: 15°, 3 m, 10 m, 400 komut, 4,5 s ve yerine koyarak örnekleme kodla uyumludur. Tam 15° sınırında tez/şekil dönüş bekletirken kod yönü korur. Şekil 2.3’teki “mevcut yön” ifadesi, sapmadan sonraki baş yönünü açık yazmaz. Kod sırası sapma sonra ilerlemedir; Bölüm 2.4 metni “15° döndü ve 3 m ilerledi” diyerek bu sıraya daha yakındır.
- Önem: Düşük
- Önerilen düzeltme: Sınır kuralı “mutlak hata 15°’yi aşarsa dön” diye yazılmalı; ilerleme, komut uygulandıktan sonraki baş yönünde belirtilmelidir.

### B17. Denek seçimi

- Tezdeki bölüm ve ifade: Özet ve Bölüm 3.3, denekler T başarımına göre en iyi, ortanca ve en düşük diye seçilmiştir. Tablo 3.3 denek 7, 1 ve 2’yi verir.
- İlgili kod: `notebooks/09_closed_loop.py` satır 36–56, dondurulmuş sol/sağ FBCSP+SVM modelinin T çapraz doğrulama doğruluğuna göre sıralar. `results/ablation_T_cv.csv` bu ayarda doğruluk sırası: denek 7 (0,9724), 8, 3, 5, 1 (0,9372), 9, 4, 6, denek 2 (0,6039). Ortanca, dokuz kişilik sıranın beşincisi olan denek 1’dir.
- Tutarsızlık: Seçilen üç denek bu sıralamayla uyumludur. Tez, ölçütün T doğruluğu olduğunu ve ortancanın bu sıradan alındığını yazmaz. Dört sınıflı keşif simülasyonu ayrı bir ölçüt kullanır: `notebooks/08_metrics_uav.py` satır 143–163, dört sınıf T kappa ile denek 3, 9 ve 5. Tez bu keşif deneklerini adlandırmaz.
- Önem: Orta
- Önerilen düzeltme: Kapalı döngü denek seçim ölçütü ve sıralama tablosu verilmelidir.

### B18. Tablo 3.3 ve Şekil 3.2

- Tezdeki bölüm ve ifade: Tablo 3.3 ve Şekil 3.2 kapalı döngü sayıları.
- İlgili kod: `results/closed_loop_summary.csv`. Bu denetimde `results/closed_loop_runs.csv` üzerinden 100’lük gruplar yeniden özetlendi; özet CSV ile aynı değerler çıktı.
- Tutarsızlık: Tamamlama oranları, yanlış dönüş, red ve yol uzunlukları CSV ile uyumludur. Sürelerde yuvarlama vardır: rastgele 1789,02 ± 73,46 tezde 1.789 ± 73; denek 1 eşik kapalı 305,235 tezde 305,24; denek 2 eşik kapalı 1294,605 tezde 1.294,61; denek 2 eşik açık 1649,025 tezde 1.649,03. Şekil 3.2’deki 100, 100, 88, 48 ve 71,83, 55,19, 150,75 değerleri CSV ile uyumludur.
- Önem: Düşük
- Önerilen düzeltme: Süreler CSV’deki iki ondalıkla yazılabilir.

### B19. Şekil C.1

- Tezdeki bölüm ve ifade: Ek-C, tekrar 0; düz çizgi rotası 152 m; yarıçap 10 m; paneller mükemmel, rastgele, denek 7, 1 ve 2.
- İlgili kod: `src/sim2d.py` satır 40–43, düz çizgi uzunluğu. `optimal_length_m` CSV’de 151,9458 m’dir; şekil başlığı bunu 152 m diye yuvarlar (`notebooks/09_closed_loop.py` satır 171). `results/closed_loop_runs.csv` tekrar 0: mükemmel 60 komut ve tamamlandı; rastgele 400 komut ve zaman aşımı; denek 7, 61 komut; denek 1, 64 komut; denek 2, 362 komut ve tamamlandı. Tezdeki Şekil C.1, proje `figures/closed_loop_trajectories.png` ile aynı panel sonuçlarını gösterir.
- Tutarsızlık: Tekrar 0 panelleri CSV ile uyumludur. Denek 2’nin tekrar 0 uçuşu tamamlanmıştır; 100 tekrardaki tamamlama oranı %88’dir. Başlık tekrar 0 dediği için bu bir çelişki değildir. 152 m, 151,95 m’nin yuvarlamasıdır.
- Önem: Düşük
- Önerilen düzeltme: Düz çizgi uzunluğu 151,95 m diye de yazılabilir.

### B20. Dört sınıflı Monte Carlo cümlesi

- Tezdeki bölüm ve ifade: Bölüm 3.3, dört sınıflı Monte Carlo rotasında doğrudan komut, üçlü çoğunluk ve reddetme politikalarının 100’er tekrarında görev tamamlanmamış; gerçek etiketli tekil referans tamamlanmış; 9 m adım ve 8 m yarıçap.
- İlgili kod: `results/uav_simulation_summary.csv` satırları `confusion_monte_carlo`, görev `4class`, politikalar `direct`, `majority3`, `reject`: `mission_completed = 0.0`, `n_runs = 100`. Aynı dosyada denek `true_label` satırları `mission_completed = 1.0` ve `n_runs = 1`. `src/uav.py` satır 11–13, hız 2 m/s ve yarıçap 8 m. `cycle_seconds` satır 43–45, süreye ölçülen işlem süresini ekler; CSV `dt_s` yaklaşık 4,5005 s olduğu için adım yaklaşık 9,001 m’dir, tam 9 m değildir. Monte Carlo, `notebooks/08_metrics_uav.py` satır 424–457, deneklerin ortalama karışıklık matrisinden sınıf çeker; eşik, dokuz T eşiğinin medyanıdır (satır 649).
- Tutarsızlık: “100 tekrarda tamamlanmadı” ve “tekil gerçek etiket referansı tamamlandı” CSV ile uyumludur. Tez, Monte Carlo’nun denek tahmini dizisini değil ortalama karışıklık matrisini kullandığını yazmaz. 9 m, yaklaşık adımdır.
- Önem: Orta
- Önerilen düzeltme: Monte Carlo’nun örnekleme kaynağı ve eşik seçimi yöntemde yazılmalıdır.

### B21. İki simülasyonun komut anlamları

- Tezdeki bölüm ve ifade: Tablo 2.2 notu, iki sınıflı düşük güvenli tahminin yönü koruyup 3 m ilerlediğini; dört sınıflı dil sınıfının hover olduğunu söyler.
- İlgili kod: Kapalı döngü `src/sim2d.py` satır 57–66, `keep` komutunda da 3 m ilerler; hover yoktur. Keşif simülasyonu `src/uav.py` satır 19–24 ve 53–78: dört sınıf sapması yerinde dönüştür, dil `hover` konum ve yönü korur, red de hover üretir (satır 179–184).
- Tutarsızlık: Tablo notu iki davranışı ayırır ve bu ayrım kodla uyumludur. Tablo 2.2, dört sınıf sapmasının yerinde dönüş olduğunu ve keşif reddinin hover ürettiğini yazmaz.
- Önem: Düşük
- Önerilen düzeltme: Dört sınıflı keşif kinematiği tabloya bir satır olarak eklenmelidir.

### B22. Şekil 2.1, 2.2 ve 3.1

- Tezdeki bölüm ve ifade: Şekil 2.1 iki ayrı hattı, Şekil 2.2 EEGNet-8,2 mimarisini, Şekil 3.1 Tablo 3.2 karşılaştırmasını gösterir.
- İlgili dosya: Belgede görünen şekiller sırasıyla iki hat şeması, EEGNet şeması, kapalı döngü akışı, Lawhern karşılaştırma çubukları, eşik çubukları ve tekrar 0 yörüngeleridir. Şekil 2.1, Lawhern hattını 144/72/72 ve model başına 36 kat olarak çizer; proje hattını T→E ve SVM eşiği olarak ayırır. Bu çizim, B1’deki kanıt eksikliği nedeniyle yapılmış deney kanıtı değildir. Şekil 2.2 tensörleri 128 Hz ve 2 s için 256 örnek, havuzlardan sonra 128 özellik ve 4 çıkış gösterir; bu, yazılan mimariyle uyumludur, eğitimin kanıtı değildir. Şekil 3.1 değerleri Tablo 3.2 ile aynıdır ve B2 nedeniyle doğrulanamamıştır.
- Tutarsızlık: Görünen şekiller kendi içlerinde tablo metniyle büyük ölçüde aynıdır. Lawhern sonuç şekli, yerel skor dosyası olmadan ölçülmüş sonuç gibi durmaktadır.
- Önem: Kritik (Şekil 3.1’in sonuç iddiası); Şekil 2.2 için Düşük
- Önerilen düzeltme: Şekil 3.1, kat skorları eklenene kadar sonuç şekli olarak kullanılmamalıdır.

### B23. Literatür tabloları

- Tezdeki bölüm ve ifade: Tablo 1.1 ve Tablo 3.1’deki Barachant, Ang, Schirrmeister, Doud, LaFleur ve Dumitrescu sayıları.
- İlgili kod: Bu sayılar proje CSV’lerinden gelmez.
- Tutarsızlık: Bu denetimde Lawhern dışındaki kaynak makalelerin tabloları tek tek açılmadı. Bu sayılar doğrulanmış kabul edilmedi. Lawhern Tablo 3 parametre sayıları ve SMR ön işleme cümleleri makale PDF’inden kontrol edildi.
- Önem: Orta
- Önerilen düzeltme: Her literatür sayısı kaynak sayfa veya tablo numarasıyla yeniden kontrol edilmelidir.

### B24. Belge paketindeki kullanılmayan görseller

- Tezdeki bölüm ve ifade: Görünen şekil listesi Şekil 2.1–2.3, 3.1–3.2 ve C.1’dir.
- İlgili dosya: Docx `word/media` içinde görünen altı görsele ek olarak kullanılmayan görseller vardır. Bunlardan biri dört sınıflı `p_max` eşiği, τ ∈ [0, 1] ve red = DUR/BEKLE çizer; bir diğeri 0,5–2,5 s epok, CSP+LDA, EEGNet ve dört sınıf komutunu tek akışta birleştirir. Belge gövdesindeki çizim sırası bu iki görseli göstermez.
- Tutarsızlık: Görünen tez şekilleri bu eski çizimler değildir. Dosya paketinde kalan çizimler, yöntem metniyle çelişen bir akışı taşır.
- Önem: Düşük
- Önerilen düzeltme: Kullanılmayan görseller belge paketinden çıkarılmalıdır.

## Bu denetimde uyumlu bulunan proje sonuçları

Aşağıdakiler mevcut kod ve CSV ile karşılaştırıldı; deney yeniden koşulmadı.

- Seçilen dört sınıf hattı: CSP(6)+LDA, 8–30 Hz, STI 2,5–5,5 s, Ledoit–Wolf.
- Seçilen sol/sağ hattı: FBCSP+doğrusal SVM, sekiz bant, ampirik kovaryans.
- T→E ortalama ve örneklem standart sapması, `final_T_to_E.csv` ile uyumlu.
- Kapalı döngü özeti, `closed_loop_runs.csv` yeniden gruplanınca `closed_loop_summary.csv` ile uyumlu.
- Denklem (2.3) skor tanımı ve red kuralı, kapalı döngü koduyla uyumlu.
- Denklem (2.4) kappa formülü standart tanımdır; hesap `cohen_kappa_score` ile yapılmıştır.

## Öğrenme soruları

1. Bir CSP denkleminde iz normalizasyonu yazıldığı halde kod `norm_trace=False` kullanıyorsa, raporlanan doğruluk hangi tanıma aittir?
2. `log(var_j / Σ var_k)` ile `log(ortalama kare)` aynı öznitelik midir? LDA kararı neden değişebilir?
3. Dört sınıflı CSP’de bire-karşı-tümü ile Grosse-Wentrup ortak köşegenleştirmesi hangi noktada ayrılır?
4. T kabul oranı her denekte 0,50 ise, “en az %50 kabul” kuralı hangi adayı seçmiş olur?
5. Lawhern tartışmasındaki 192 eğitim denemesi, iki eğitim bloğu + bir doğrulama bloğu + bir test bloğu bölmesiyle hangi ek varsayım altında bağdaşır?
6. Kapalı döngüde E denemesinin istenen sınıfa göre örneklenmesi, canlı bir BCI kararından hangi bilgiyi önceden kullanır?
