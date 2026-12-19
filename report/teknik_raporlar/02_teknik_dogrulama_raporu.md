# 3.3.1 Teknik doğrulama

Tarih: 6 Aralık 2026. Mevcut Python kodu, `results/subject1_summary.csv` ve `.mat` dosyaları değiştirilmedi. Epok kesilmedi, süzgeç uygulanmadı, model eğitilmedi. Yeni dosyalar yalnızca bu rapor ve `report/subject_integrity_table.csv` dir.

NEMAR README’si yükleme yolunda yoktur. `src/`, `notebooks/` ve `README.md` içinde `NEMAR` geçmez. İndirme, MOABB’nin `BNCI_URL` adresiyle `data/mne_data/MNE-bnci-data/` altına gider. Kütüphanedeki NEMAR yedeği ancak hedef dosya yoksa devreye girer. 18 dosya durduğu için bu yedek çalışmadı. O README kaynak gösterilmez.

## 1. Olay zamanı

Canlı nesne, EEG yüklemeden:

```text
interval [2, 6]
event_id {'left_hand': 1, 'right_hand': 2, 'feet': 3, 'tongue': 4}
```

Kaynak koddan doğrulanan dönüşüm (`moabb/datasets/bnci/base.py` ve `bnci_2014.py`):

- `dataset.interval` kurucuda `[2, 6]` olarak sabitlenir (`bnci_2014.py`, satır 521).
- STI, MATLAB `trial` indeksinin bir eksiğine yazılır: `trigger[run.trial - 1, 0] = run.y` (`base.py`, satır 470). İndeks 1 tabanlıdır, Python örneği 0 tabanlıdır. STI değeri `y` dir, GDF kodu 769 değildir.
- Artefakt notunun başlangıcı `(trial - 1) / sfreq + 2` saniyedir, süresi 4 saniyedir (`base.py`, satır 425; `bnci_2014.py`, satır 88, `artifact_interval=(2, 6)`).
- MOABB paradigma penceresi, kullanıcının `tmin`/`tmax` değerine bu aralığın başını ekler (`paradigms/base.py`, satır 627-631):

```text
mne_tmin = paradigm.tmin + interval[0]
mne_tmax = interval[1]                  eğer paradigm.tmax is None
mne_tmax = paradigm.tmax + interval[0]  aksi halde
```

Varsayılan `tmin=0`, `tmax=None` bu yüzden MNE’de `[2, 6]` saniye üretir. Bu süre, STI örneğine göredir.

Resmi zaman çizelgesi sınıfın kendi metnindedir: sabitleme haçı t = 0 s, ipucu t = 2 s, imgeleme t = 6 s’ye kadar. `interval=[2, 6]` bu çizelgeyle ancak STI örneği t = 0 (deneme başı) ise örtüşür. O zaman ipucu STI + 2 s, imgeleme STI + 2 s ile STI + 6 s arasındadır. Artefakt notu da tam bu aralığı kaplar.

Bu örtüşme kaynaktan çıkan bir uyumdur. `trial` alanının metin olarak “deneme başı” veya “ipucu” diye tanımlandığı bir satır yoktur. MOABB testindeki bir yorum (`test_paradigms.py`, satır 273-274) sentetik olayı “cue” diye adlandırır ve görevi `[2, 6]` sayar. O yorum, sınıf metniyle birebir okunursa çelişir. Yorum, MAT dosyasını açan bir ölçüm değildir.

Katılımcı 1, oturum T, ilk imgeleme run’ı dosyada run 4’tür. `fs` 250’dir. Komut çıktısı:

```text
FIRST_MI_RUN 4 fs 250.0 classes ['left hand', 'right hand', 'feet', 'tongue']
trial_index_matlab, sample_0based, sti_time_s, if_trial_is_t0_cue_s, if_trial_is_t0_mi_end_s, y, class
251, 250, 1.000, 3.000, 7.000, 4, tongue
2254, 2253, 9.012, 11.012, 15.012, 3, feet
4172, 4171, 16.684, 18.684, 22.684, 2, right hand
6124, 6123, 24.492, 26.492, 30.492, 1, left hand
8132, 8131, 32.524, 34.524, 38.524, 1, left hand
first_5_gaps_s [8.012, 7.672, 7.808, 8.032]
lead_in_s 1.0
seconds_before_marker_minus_2s -1.0
```

| MATLAB `trial` | 0 tabanlı örnek | STI zamanı (s) | t = 0 ise ipucu (s) | t = 0 ise imgeleme sonu (s) | `y` | Sınıf |
| --- | --- | --- | --- | --- | --- | --- |
| 251 | 250 | 1.000 | 3.000 | 7.000 | 4 | tongue |
| 2254 | 2253 | 9.012 | 11.012 | 15.012 | 3 | feet |
| 4172 | 4171 | 16.684 | 18.684 | 22.684 | 2 | right hand |
| 6124 | 6123 | 24.492 | 26.492 | 30.492 | 1 | left hand |
| 8132 | 8131 | 32.524 | 34.524 | 38.524 | 1 | left hand |

İlk işaret run’ın tam 1.000. saniyesindedir. İşaret ipucu olsaydı, iki saniyelik sabitleme −1.000 saniyede, yani bu run’ın dışında başlardı. Bu, ipucu okumasını zayıflatır. Denemeler arası 7.672-8.032 saniye ise iki okumayı ayırmaz. Kesin ayrım, MAT `trial` örneği ile GDF olayı 768 (deneme başı) ve 769-772 (ipucu) karşılaştırılınca kapanır. GDF dosyası depoda yok. Varsa gönderin. O zamana kadar “STI = ipucu” denmez.

Önceki rapordaki 1.004 saniye, 1 tabanlı 251 indeksinin frekansa bölünmesiydi. Doğru STI zamanı `(251 - 1) / 250 = 1.000` saniyedir.

İpucuna göre pencere, STI’nin deneme başı olduğu kabulüyle şöyle kurulur. Bu kabul yukarıdaki çıkarımdır, GDF kanıtı değildir.

Doğrudan MNE, olaylar `find_events(..., stim_channel="STI")` ile alınmışsa `tmin`/`tmax` STI örneğine göredir. İpucu STI + 2 s’dedir.

| İstenen pencere | MNE `tmin`, `tmax` | MOABB `MotorImagery(tmin, tmax)` |
| --- | --- | --- |
| İpucundan 0.5-2.5 s | 2.5, 4.5 | 0.5, 2.5 |
| İpucundan 0.5-3.5 s | 2.5, 5.5 | 0.5, 3.5 |
| İpucundan imgeleme sonuna, yani t = 2 ile t = 6 | 2.0, 6.0 | 0.0, None (varsayılan) |

MOABB’de `tmin=0.5` “olaydan 0.5 saniye” demek değildir. Aralık başı olan 2 saniyeye eklenir ve MNE’de 2.5 saniye olur. Doğrudan MNE’de `tmin=0.5, tmax=2.5` yazılırsa pencere ipucudan önce kalır. GDF, STI’nin ipucu olduğunu gösterirse bu tablo ters döner ve varsayılan `[2, 6]` ipucudan 2 saniye sonra başlar.

## 2. CSV kanal sayıları

Uygulanmadı. Mevcut hata şuradadır: `notebooks/03_dataset_inspection.py` satır 97-103, oturumun ilk MOABB run’ının 26 kanalını alır. Satır 125 bunu `build_summary_table` ile dosyadaki 9 run’ın hepsine yazar. `src/data_loading.py` satır 314-334, `n_eeg`, `n_eog`, `channel_names` ve `channel_types` alanlarını her satıra kopyalar. Run 1-3 MOABB’ye girmez (`base.py`, satır 469-472: `trial` boşsa `None`). MATLAB genişliği `n_channels_in_file` ile 25 olarak doğru durur. Yanındaki ad listesi STI içerir.

Yapılacak ayrım, yüklenmeyen run’a MOABB kanalı yazmamaktır. `build_summary_table` döngüsünde, `has_trials` doğruysa MOABB sayacı artar. Bu veri setinde boş `trial` ile “MOABB yüklemedi” aynı kapıdır. A04T’te bu sayaç kayar: tek etiketsiz run vardır, MOABB `'0'` dosya run’ı 2’dir, 4 değildir. Eşleme kişiye göre hesaplanmalıdır.

Önerilen sütunlar:

| Sütun | Yüklenen imgeleme run’ı | Yüklenmeyen run |
| --- | --- | --- |
| `original_run` | dosya sırası, 1’den | aynı |
| `moabb_run` | `'0'`… sırayla | boş |
| `loaded_by_moabb` | True | False |
| `mat_channel_count` | 25 | 25 |
| `moabb_channel_count` | 26 | boş |
| `eeg_channel_count` | 22 | boş |
| `eog_channel_count` | 3 | boş |
| `stim_channel_count` | 1 | 0 |

Ad listeleri yalnızca `loaded_by_moabb` doğru olan satıra yazılır. `n_eeg` ve `n_eog` bu yeni sayaçların yerine kalkar. `results/subject1_summary.csv` bu değişiklik onaylanınca yeniden üretilir. Bu adımda üretilmedi.

## 3. Dokuz katılımcının bütünlüğü

Her dosya tek başına `scipy.io.loadmat` ile açıldı, sayıldı ve bellekten bırakıldı. `get_data` ile dokuz kişi birden yüklenmedi. Oturum E yalnızca yapı için okundu. Kanal, pencere veya katılımcı seçiminde kullanılmadı.

Komut özeti:

```text
A01T runs=9 mi=6 non=3 trials=288 art=15 nan=0 inf=0
A01E runs=9 mi=6 non=3 trials=288 art=7  nan=0 inf=0
A02T runs=9 mi=6 non=3 trials=288 art=18 nan=0 inf=0
A02E runs=9 mi=6 non=3 trials=288 art=5  nan=0 inf=0
A03T runs=9 mi=6 non=3 trials=288 art=18 nan=0 inf=0
A03E runs=9 mi=6 non=3 trials=288 art=15 nan=0 inf=0
A04T runs=7 mi=6 non=1 trials=288 art=26 nan=0 inf=0 non_dur=[79.62]
A04E runs=9 mi=6 non=3 trials=288 art=60 nan=0 inf=0
A05T runs=9 mi=6 non=3 trials=288 art=26 nan=0 inf=0
A05E runs=9 mi=6 non=3 trials=288 art=12 nan=0 inf=0
A06T runs=9 mi=6 non=3 trials=288 art=69 nan=0 inf=0
A06E runs=9 mi=6 non=3 trials=288 art=73 nan=0 inf=0
A07T runs=9 mi=6 non=3 trials=288 art=17 nan=0 inf=0
A07E runs=9 mi=6 non=3 trials=288 art=11 nan=0 inf=0
A08T runs=9 mi=6 non=3 trials=288 art=24 nan=0 inf=0
A08E runs=9 mi=6 non=3 trials=288 art=17 nan=0 inf=0
A09T runs=9 mi=6 non=3 trials=288 art=51 nan=0 inf=0
A09E runs=9 mi=6 non=3 trials=288 art=24 nan=0 inf=0
```

Tam tablo `report/subject_integrity_table.csv` içindedir. 18 satırın hepsinde dosya açıldı, `sfreq` 250, MATLAB kanal sayısı 25, NaN ve Inf sayısı 0, geçersiz `y` yok, beklenmedik `X` şekli yok. Her oturumda 6 imgeleme run’ı ve 288 deneme vardır. Dört sınıfın her biri 72’dir (6 × 12). Artefakt bayrağı sınıfı silmez. Sınıf bazındaki artefakt sayıları CSV’dedir. Bunlar eleme kararı değildir.

A04T bu kuralın tek yapısal istisnasıdır: 9 değil 7 run, etiketsiz run sayısı 3 değil 1, süresi 79.62 saniye. Yarışma metni bu dosyanın EOG bloğunun kısa olduğunu ve tek koşul içerdiğini söyler. Gözlenen tek etiketsiz run bu notla uyumludur. Bloğun göz hareketi olduğu GDF kodu 1072 olmadan söylenemez. İstisna imgeleme run’larına geçmemiştir: 6 run, her biri 48 deneme, 72’şer sınıf, 25 kanal, 250 Hz, NaN yok.

## Kapananlar, duranlar, 3.4

Bu doğrulamayla kapanan bilgi boşlukları: dokuz dosyanın yapısal içeriği, sınıf bazında artefakt sayıları, A04T’nin imgeleme kısmını bozmadığı, STI aritmetiği, MNE ile MOABB penceresinin nasıl toplandığı, NEMAR README’sinin kaynak olmadığı.

Kod olarak duranlar, onay gelmediği için dokunulmadı: CSV hâlâ yüklenmeyen run’a 26 kanal yazar. `standard_1005` uyarısı durur. Artefaktlı denemeler kayıttan çıkmaz. `requirements.txt` dolaylı sürümleri kilitlemez. Tohum bu adımda bir dizi karıştırmaz.

GDF olmadan kapanmayan tek bilimsel nokta, `trial` örneğinin deneme başı mı yoksa ipucu mu olduğudur. Ham zaman serisi bunu beklemek zorunda değildir. 3.4, katılımcı 1 ve oturum T için C3, Cz, C4 çizgisi olarak engelli değildir. Engelli olan, bir çizgiyi “ipucundan 0.5 saniye sonra” diye adlandırmak ve epok kesmektir. Oturum E ile kanal seçilmez. STI, mikrovot eksenine konmaz.

3.4’e onayınız olmadan geçilmedi.
