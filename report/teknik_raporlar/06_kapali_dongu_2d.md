# Adım 4.4 güncellemesi — kapalı döngü 2B gösterim

PX4, Gazebo, üç boyut ve MAVSDK bu dönem kapsam dışıdır. `MavsdkAdapter` ana koddan çıkarıldı; `legacy/mavsdk_adapter.py` içindedir, bağlanmaz ve simülasyon onu içe aktarmaz.

Sınıflandırıcı yeniden eğitilmedi ve ayar seçilmedi. Oturum E yalnız kayıtlı tahmin havuzudur.

## Hangi model

Sol/sağ görev için oturum T'de dondurulan model FBCSP + doğrusal SVM'dir (6 bileşen, deneysel kovaryans, STI'ye göre 2,5–5,5 s). CSP+LDA, 4 sınıf görevinde dondurulmuştu. 4 sınıf bu dönem kapsam dışıdır. CSP+LDA'yı sol/sağ için yeniden uydurmak yeni bir eğitim olurdu; yapılmadı. Demo, `results/e_predictions.csv` içindeki sol/sağ satırlarını kullanır.

Denek sırası yalnız bu modelin oturum T doğruluğudur: en iyi denek 7 (0,972), ortanca denek 1 (0,937), en kötü denek 2 (0,604). Dokuz denek sıralanınca beşinci sıra ortancadır.

## Kinematik (sonuçlara bakılmadan)

Her komut 4,5 s'dir. İstenen dönüş, yönü 15 derece değiştirir ve araç yeni yönde 3 m gider. Yön hatası 15 dereceden küçükse yön korunur ve yine 3 m gidilir; bu adımda deneme çekilmez, çünkü korunacak yöne ait bir sınıf yoktur. Tolerans bir yaw adımına eşittir: daha küçük bir hata bir komutla düzeltilemez.

Zaman aşımı 30 dakikadır (400 komut). Kapı yarıçapı 10 m'dir. Üç kapı, sonra üs. Üs, başlangıç noktasıdır.

İlk denenen kare yalnız sola dönüş istiyordu. Sağ el sınıfı hiç çekilmezdi. Rota, mükemmel çözücünün yolunda her iki dönüş de bulunsun diye değiştirildi: (40, 24), (8, 24), (8, −24) metre, sonra (0, 0). Bu yolda 18 sol ve 16 sağ dönüş vardır. Koordinatlar oturum E skoruna uydurulmadı.

Merkezden merkeze doğru çizgi 151,9 m'dir. Mükemmel ayrık politika 180 m uçar (60 komut, 270 s), çünkü 15 derecelik adımlar düz çizgiyi izleyemez. Oran 1,18'dir.

## Kapalı döngü

Navigasyon amaçlanan komutu seçer. Amaç bir dönüşse, o gerçek sınıftan bir oturum E denemesi tohumlu olarak ve yerine koyarak çekilir (sınıf başına 72 deneme). Kayıtlı tahmin uygulanır. Yanlış tahmin aracı ters çevirir; sonraki komutlar düzeltebilir. Tohum `RandomState(42 + 1000 × denek + tekrar)`dır. Mükemmel ve rastgele çözücü denek numarası kullanmaz.

Rastgele çözücü, istenen her dönüşte doğru sınıfı 1/2 olasılıkla seçer.

Güven eşiği varsayılan olarak kapalıdır. Açılırsa, skor oturum T eşiğinin altındayken dönüş yerine yön korunur. Eşik yeniden seçilmedi.

100 tekrar:

| Çözücü | Tamamlama | Süre (s) | Komut | Yanlış dönüş | Yol (m) | Yol / 151,9 m |
| --- | --- | --- | --- | --- | --- | --- |
| Mükemmel | 100/100 | 270 | 60 | 0 | 180 | 1,18 |
| Rastgele | 3/100 | 1789 ± 73 | 398 | 161 | 1193 | 7,85 |
| Denek 7 | 100/100 | 287 ± 18 | 63,8 | 1,39 | 191 | 1,26 |
| Denek 1 | 100/100 | 305 ± 31 | 67,8 | 2,49 | 203 | 1,34 |
| Denek 2 | 88/100 | 1295 ± 340 | 288 | 81,1 | 863 | 5,68 |

Süre, bitmeyen uçuşlarda 1800 s'dir. Denek 2'nin biten 88 uçuşunun ortalama süresi 1226 s'dir. Rastgele çözücünün biten 3 uçuşu ortalama 1434 s sürmüştür.

İkincil eşik (açık): denek 7 hâlâ 100/100 biter, fakat ortalama 154 komut ve 72 reddedilmiş dönüş vardır; süre 694 s'ye çıkar. Denek 1 de 100/100 biter, süre 613 s. Denek 2'de tamamlama 48/100'e iner. Eşik, yanlış dönüşü azaltır ve doğru dönüşlerin bir kısmını da siler. Ana tablo eşiği kapalıyken hesaplanmıştır.

## Dosyalar

- `src/sim2d.py`: kinematik, navigasyon, Pygame penceresi.
- `notebooks/09_closed_loop.py`: 100 tekrar, şekil, isteğe bağlı pencere (`--show`).
- `results/closed_loop_summary.csv`, `results/closed_loop_runs.csv`
- `figures/closed_loop_trajectories.png`: tekrar 0. Her panel kendi ölçeğindedir; rastgele uçuş uzaklaştığı için ortak eksen başarılı rotaları nokta gibi gösteriyordu.

## Öğrenme soruları

1. Neden yalnız kuzeye giden bir kare, sol/sağ çözücüyü eksik ölçer?
2. Merkezden merkeze 151,9 m iken mükemmel politikanın 180 m uçması neyin sonucudur?
3. Güven eşiği yanlış dönüşü sıfıra indirirken görev süresini neden uzatır?
4. Denek 2'nin oturum E doğruluğu yaklaşık 0,58 iken tamamlama neden 0 değil, 0,88'dir?
