# EEG tabanlı motor imgeleme projesi: veri seti incelemesi teknik raporu

Bu rapor, projenin 3.1, 3.2 ve 3.3 aşamalarında yazılmış kodu, kurulu ortamı ve diskteki veri dosyalarını bir bilgisayar mühendisliği öğrencisine anlatmak için hazırlandı. Kapsam bilinçli olarak burada durur. Ham EEG grafiği (aşama 3.4) yazılmadı. Model eğitilmedi. Doğruluk (accuracy), F1 veya kappa üretilmedi.

Rapor tarihi: 6 Aralık 2026. İnceleme sırasında proje Python dosyaları ve `.mat` dosyaları değiştirilmedi. `results/subject1_summary.csv` yeniden üretilmedi. Sayılar, mevcut CSV ile bu rapor için yapılan salt okunur dosya okumasının karşılaştırılmasından gelir. Orijinal çalıştırma terminalinin tam dökümü depoda saklı değildir. Bu nedenle “terminalde şöyle yazdı” denilen yerler, ya README’de kayıtlı çıktıya ya da bu rapor sırasında yeniden okunan dosyaya dayanır.

Teknik terimler ilk geçtiği yerde parantez içinde İngilizce karşılığıyla verilir.

---

# 1. Projenin mevcut durumu

## Projenin amacı

Proje, bir lisans araştırma çalışmasıdır. Amaç, beyin-bilgisayar arayüzü (brain-computer interface, BCI) ile sanal bir insansız hava aracını (unmanned aerial vehicle, UAV) kontrol etmektir. Kontrol işareti, kişinin bir uzvu gerçekten hareket ettirmeden o hareketi zihninde canlandırması olan motor imgelemeden (motor imagery) gelir. Bu niyet, kafa derisinden kaydedilen elektroensefalografi (electroencephalography, EEG) sinyaliyle sınıflandırılacaktır.

Eğitim verisi, araştırmacıların kendi kaydettiği bir EEG değildir. Kamuya açık BCI Competition IV, veri seti 2a kullanılır. MOABB kütüphanesindeki adı `BNCI2014_001` dir. Dokuz katılımcı, iki oturum ve dört imgeleme sınıfı vardır: sol el, sağ el, ayaklar, dil.

Nihai yazılımda beklenen akış şudur: EEG’yi okumak, gürültüyü ve artefaktları ele almak, öznitelik çıkarmak, sınıf tahmin etmek, bu tahmini sanal İHA komutuna çevirmek. Şu anki kod bu zincirin yalnızca ilk halkasını kurar: ortam, veri dosyaları ve dosyanın içinde ne olduğunun sayımı.

## Tamamlanan ve başlanmayan aşamalar

| Aşama | Durum | Kanıt |
| --- | --- | --- |
| 3.1 Python çalışma ortamı | Tamamlandı | `requirements.txt`, `.venv`, README |
| 3.2 Veri setinin indirilmesi | Tamamlandı | `data/mne_data/MNE-bnci-data/~bci/database/001-2014/` altında 18 `.mat` dosyası |
| 3.3 Veri setinin yapısal incelenmesi | Kısmen tamamlandı | Katılımcı 1 için `results/subject1_summary.csv`. Katılımcı 2-9’un dosyaları duruyor; içerikleri bu kodla satır satır incelenmedi |
| 3.4 Ham EEG grafikleri | Başlanmadı | `figures/` altında grafik dosyası yok |
| Ön işleme, CSP, LDA, model değerlendirme, İHA simülasyonu | Başlanmadı | Bu adımlara ait kod yok |

README’nin 8. satırı da aynı sınırı koyar: “Steps 3.1-3.3 are implemented. Later steps are not in this tree yet.”

## Bu işlemler nihai amaca nasıl bağlanır

Sınıflandırıcı, ancak neyin bir deneme (trial), neyin etiket, neyin artefakt ve hangi kanalın EEG olduğu bilinirse doğru eğitilebilir. 3.1, aynı kodun başka bir bilgisayarda aynı kütüphane sürümleriyle açılmasını sağlar. 3.2, deneyin ham maddesini proje klasörüne indirir. 3.3, ilk katılımcının dosyasında kaç kanal, kaç deneme ve kaç artefakt olduğunu sayar. Bu sayım, sonraki grafiğin ve modelin yanlış nesneyi okumasını engellemek içindir. Örneğin uyaran kanalı (stimulus channel) sınıflandırıcıya verilirse model EEG’yi değil, etiketin kendisini öğrenir. Buna veri sızıntısı (data leakage) denir. 3.3 bu kanalın varlığını görünür kılar. Henüz onu eğitimden çıkaran bir model kodu yoktur, çünkü model yoktur.

## Klasör ağacı

Aşağıdaki ağaç, 6 Aralık 2026 tarihinde diskte görülen proje dosyalarıdır. `.venv` içindeki üçüncü parti kütüphane ağacı gösterilmez. O klasör, sanal ortamın kurulu paketleridir.

```text
bci-uav/
├── README.md
├── requirements.txt
├── .venv/
├── data/
│   └── mne_data/
│       ├── MNE-bnci-data/
│       │   └── ~bci/
│       │       └── database/
│       │           └── 001-2014/
│       │               ├── A01T.mat
│       │               ├── A01E.mat
│       │               └── ... A09T.mat, A09E.mat
│       └── NEMAR/
│           └── nm000139/
│               ├── README.md
│               ├── dataset_description.json
│               ├── participants.json
│               ├── participants.tsv
│               └── sourcedata/
│                   ├── A01T.mat
│                   ├── A01E.mat
│                   └── sourcedata_provenance.json
├── notebooks/
│   └── 03_dataset_inspection.py
├── src/
│   ├── __init__.py
│   ├── config.py
│   └── data_loading.py
├── results/
│   └── subject1_summary.csv
└── report/
    └── 01_veri_seti_inceleme_teknik_raporu.md
```

`src/__pycache__/` Python’un derlenmiş ara dosyalarıdır. Proje çıktısı değildir.

## Dosya ve klasör görevleri

| Yol | Görevi |
| --- | --- |
| `README.md` | Ortamın nasıl kurulacağını, hangi komutun çalıştırılacağını ve katılımcı 1’de gözlenen yapıyı yazar |
| `requirements.txt` | Doğrudan kurulan sekiz paketin sürümünü sabitler |
| `.venv/` | Bu projeye ait Python yorumlayıcısı ve kurulu paketler |
| `src/config.py` | Proje kökü, klasör yolları, rastgele tohum, veri seti adı, oturum harfleri ve indirme klasörünün ayarı |
| `src/data_loading.py` | İndirme, MATLAB okuma, MOABB oturum raporu ve CSV üretimi |
| `src/__init__.py` | `src` paketinin sürüm dizesi (`0.1.0`). Deney mantığı içermez |
| `notebooks/03_dataset_inspection.py` | 3.2 ve 3.3’ü komut satırından çalıştıran betik. Jupyter defteri değildir; düz bir Python betiğidir |
| `data/mne_data/MNE-bnci-data/...` | Betiğin kullandığı 18 MATLAB dosyası |
| `data/mne_data/NEMAR/nm000139/` | Eksik bir yan kopya ve otomatik üretilmiş metadata. İnceleme betiği bu klasörü okumaz. Ayrıntı 3. bölümde |
| `results/subject1_summary.csv` | Katılımcı 1’in 18 satırlık run tablosu |
| `figures/` | Grafik dosyası bulunmadı. `ensure_dirs()` bu klasörü betik çalışınca oluşturur. 3.4 burada duracaktır |
| `report/` | Bu öğrenme raporu |

---

# 2. Python çalışma ortamının kurulması (3.1)

## Neden Python 3.11.9

Kurulu yorumlayıcı, bu makinede çalıştırılarak doğrulandı:

```text
Python 3.11.9 (tags/v3.11.9:de54cf5, Apr  2 2024, 10:12:12) [MSC v.1938 64 bit (AMD64)]
```

README ve `.venv/pyvenv.cfg` aynı sürümü yazar. Depo, “3.12 yerine özellikle 3.11 seçildi” diye ayrı bir gerekçe saklamaz. Gerekçe, kurulu paketlerin kendi bildiriminden okunabilir:

- MOABB 1.7.2: `Requires-Python: >=3.11`. Sınıflayıcıları 3.11, 3.12, 3.13 ve 3.14 listeler.
- MNE-Python 1.13.2: `Requires-Python: >=3.11`.
- scikit-learn 1.9.1: `Requires-Python: >=3.11`.

Python 3.10 ile bu üç paket kurulum aşamasında reddedilir. 3.11.9 bu alt sınırı sağlar. 3.12 ve üzeri MOABB’nin sınıflayıcı listesinde durur, fakat bu proje o sürümlerde çalıştırılmadı. “Yalnızca 3.11.9 uyumludur” cümlesi bu depodan çıkarılamaz.

## Sürüm uyumluluğu neden önemlidir

Bir kütüphane, başka bir kütüphanenin belirli bir sürüm aralığına göre yazılır. Örnek: MOABB 1.7.2, MNE 1.10 ve üzerini ister ve bu ortamda MNE 1.13.2 kuruludur. MNE 1.13, `standard_1005` montaj adını kullanımdan kaldırmaya başlamıştır. Bu uyarı 12. bölümde ele alınır. Sürüm kaymazsa, bugün çalışan bir fonksiyon altı ay sonra aynı isimle farklı bir dizi şekli döndürebilir. Akademik sonuç, o zaman hangi kodun üretildiği bilinmeden tekrar edilemez.

## Sanal ortam nedir

Sanal ortam (virtual environment), işletim sisteminin genel Python’undan ayrı bir klasörde duran ikinci bir Python’dur. `pip install` paketleri bu klasöre yazar. Bilgisayardaki başka bir dersin NumPy sürümü bu projenin NumPy’sini değiştirmez. Aynı şekilde bu projenin kurulumu, sistem Python’unu da değiştirmez.

## `.venv` ne işe yarar

`.venv`, bu sanal ortamın klasör adıdır. İçinde şunlar vardır:

- `Scripts/python.exe`: ortamın yorumlayıcısı. `pyvenv.cfg` içindeki `home`, asıl Python 3.11 kurulumunu gösterir. Yorumlayıcı oradan standart kütüphaneyi bulur.
- `Lib/site-packages/`: MNE, MOABB ve diğer kurulu paketler.
- `Scripts/pip.exe`, `Scripts/mne.exe`: konsol komutları. Bunlar, oluşturuldukları andaki proje yolunu taşır.

Kaynak kod `.venv` içine yazılmaz. `.venv` silinip `requirements.txt` ile yeniden kurulabilir. İndirilen EEG dosyaları `.venv` içinde değildir. Onlar `data/` altındadır.

## Ortam nasıl oluşturuldu ve hangi komutlar kullanıldı

README’de kayıtlı kurulum komutları:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Bu rapor sırasında sanal ortam yeniden oluşturulmadı. `pyvenv.cfg` içindeki `command` satırı, ortamın `python -m venv` ile kurulduğunu gösterir. README, etkinleştirmeyi `Activate.ps1` ile değil, yorumlayıcıyı dosya yoluyla çağırarak belgeler. İkisi de geçerlidir:

- `.\.venv\Scripts\python.exe betik.py` ortamı ayrıca aktifleştirmeye gerek bırakmaz. Windows’ta bu, en az sürprize yol açan yoldur.
- `.\.venv\Scripts\Activate.ps1` geçerli PowerShell oturumunda `PATH` başına `.venv\Scripts` ekler. Bu betik, kendi klasöründen yolu hesaplar.
- `activate.bat` ve bash `activate`, `VIRTUAL_ENV` değişkenine mutlak yol yazar.

İndirme ve inceleme için README’deki komut:

```powershell
.\.venv\Scripts\python.exe notebooks\03_dataset_inspection.py
```

Komut, proje kökünden çalıştırılmak üzere yazılmıştır. Betik yine de kendi dosya konumundan köke çıkar. Ayrıntı 5. bölümde.

## `requirements.txt` nasıl oluştu

Dosyanın kendisi sekiz satırlık bir sürüm listesidir. Oluşturma anının `pip freeze` çıktısı depoda yoktur. Dosya, doğrudan bağımlılıkları (direct dependencies) elle sabitlenmiş haliyle durur. Yorum satırı yorumlayıcıyı da not eder:

```text
mne==1.13.2
moabb==1.7.2
scikit-learn==1.9.1
numpy==2.4.6
scipy==1.17.1
pandas==3.1.2
matplotlib==3.11.2
pyriemann==0.12
```

`==` operatörü, pip’e “bu sürümden ne eksik ne fazla” der. `>=` yazılsaydı, altı ay sonra `pip install` daha yeni bir MNE getirebilirdi.

## Sürüm sabitleme ve tekrarlanabilirlik

Tekrarlanabilirlik (reproducibility), başka bir kişinin aynı veriyle aynı işlemi yapınca aynı ara ürünü elde edebilmesidir. Akademik çalışmada bu, “sonuç şans eseri bir kütüphane sürümüne mi bağlı” sorusunun cevabıdır.

Bu depoda tekrarlanabilirliğin sağlandığı yerler:

- Doğrudan paket sürümleri `requirements.txt` içindedir.
- Rastgele tohum (random seed) `42` olarak `src/config.py` içine yazılmıştır. Bu inceleme adımında tohuma ihtiyaç duyan bir işlem yoktur. Ayrıntı 5. bölümde.
- İndirilen dosyalar proje içinde `data/mne_data` altına alınır. Kullanıcı genelindeki MNE yapılandırma dosyası değiştirilmez (`configure_data_path` açıklaması).

Sağlanmayan yer:

- `pip freeze` ile görülen dolaylı paketler (`pooch`, `mne-bids`, `h5py` ve diğerleri) `requirements.txt` içinde sabit değildir. MOABB’nin kendi bağımlılık aralıkları bir alt sınırı korur, tam sürümü kilitlemez. Birebir kurulum için ileride bir kilit dosyası (lock file) gerekir. Bu bir eksikliktir. Onaysız düzeltilmedi.

## Kurulu paketler

Sürümler, bu ortamdaki `pip freeze` çıktısıdır. “Projede nerede” sütunu, proje kaynak kodunda gerçekten geçen kullanımı anlatır. Henüz import edilmeyen paket, sonraki aşamanın adayı olarak işaretlenir.

| Kütüphane | Sürüm | Görevi | Projede nerede kullanılıyor veya kullanılacak |
| --- | --- | --- | --- |
| mne | 1.13.2 | EEG’yi `Raw` nesnesi olarak tutar, olay arar, montaj ve çizim sağlar | `src/data_loading.py` içinde `mne.find_events`. Çizim 3.4’te aday |
| moabb | 1.7.2 | BCI veri setlerini indirir ve MNE nesnesine çevirir | `BNCI2014_001` sınıfı, `data_loading.py` |
| numpy | 2.4.6 | Sayısal diziler | `config.py` tohumu, `data_loading.py` dizi işlemleri |
| scipy | 1.17.1 | Bilimsel okuma araçları | `scipy.io.loadmat` ile `.mat` okuma |
| pandas | 3.1.2 | Tablo | Doğrulama tablosu ve `subject1_summary.csv` |
| scikit-learn | 1.9.1 | Makine öğrenmesi | Proje kaynağında import yok. Sınıflandırma aşamasında aday |
| matplotlib | 3.11.2 | Grafik | Proje kaynağında import yok. 3.4 için aday |
| pyriemann | 0.12 | Riemann geometrisi ile EEG özniteliği | Proje kaynağında import yok. İleriki öznitelik aşaması için aday |

Henüz proje kodunda kullanılmayan doğrudan kütüphaneler: scikit-learn, Matplotlib, pyRiemann. Bunlar kuruludur. Import edilmemeleri bir hata değildir. Erken kurulum, sonraki aşamada sürümün şimdiden kilitlenmesini sağlar. Buna karşılık bugünkü inceleme onların davranışını test etmez.

Dolaylı paketler proje kodunda adıyla geçmez. MOABB ve MNE onları kullanır. Bu rapordaki tam liste, ortamın `pip freeze` çıktısıdır:

| Paket | Sürüm | Bu aşamadaki rolü |
| --- | --- | --- |
| pooch | 1.9.0 | MOABB indirme önbelleği |
| mne-bids | 0.20.0 | MOABB’nin BIDS yardımcıları. İnceleme betiği BIDS yazmaz |
| h5py | 3.16.0 | MOABB bağımlılığı. Bu veri seti HDF5 ile okunmuyor |
| joblib | 1.6.0 | scikit-learn bağımlılığı |
| decorator, jinja2, lazy-loader, packaging, tqdm | çeşitli | MNE/MOABB çalışma bağımlılıkları |
| nemar-py | 0.3.3 | MOABB’nin NEMAR aynası. Betiğin okuduğu dosya yolu bu ayna değil |
| boto3, botocore, s3transfer | 1.44.19 / 1.44.19 / 0.19.3 | Uzak depo istemcileri. Bu çalışmada S3’e yazılmadı |
| matplotlib çizim bağımlılıkları (contourpy, cycler, fonttools, kiwisolver, pillow, pyparsing) | çeşitli | Matplotlib kurulunca gelir. Grafik üretilmedi |
| coverage, memory-profiler, pytest benzeri araçlar değil | coverage 7.18.0, memory-profiler 0.61.0 | Ortamda duruyor. Proje testi çalıştırılmadı |

`pip freeze` çıktısının tamamı bu ortamda alındı. Yukarıda adı geçmeyen küçük paketler (`certifi`, `idna`, `urllib3`, `requests`, `rich`, `typer` ve benzerleri) HTTP ve konsol yardımcılarıdır. EEG hesabı yapmazlar.

---

# 3. BCI Competition IV-2a veri setinin elde edilmesi (3.2)

## Kaynak ve yöntem

İndirmeyi proje kodu satır satır yapmaz. `create_dataset()` bir `BNCI2014_001` nesnesi kurar. `download_all_subjects()` her katılımcı için `dataset.data_path(...)` çağırır. MOABB 1.7.2 bu çağrıyı `_load_data_001_2014` fonksiyonuna iletir. Fonksiyonun kurduğu adres şudur (`bnci_2014.py`, URL kalıbı):

```text
http://bnci-horizon-2020.eu/database/data-sets/001-2014/A01T.mat
```

Kalıp `A{katılımcı:02d}{T veya E}.mat` şeklindedir. Taban adres, `moabb/datasets/bnci/utils.py` içinde `BNCI_URL` olarak tanımlıdır. İndirici `moabb.datasets.download.data_dl` fonksiyonudur. Yorumu, dosyayı Pooch ile aldığını söyler.

Dosya diskte varsa ve `force_update` yanlışsa yeniden indirilmez. README bunu “cached on later runs” diye yazar. Betik `force_update` geçmez. Bu nedenle ikinci çalıştırma, 18 dosya duruyorsa ağı kullanmadan yolları döndürür.

`update_path=False` özellikle verilmiştir. MOABB’nin `data_path` açıklaması, `update_path=None` iken kullanıcının MNE yapılandırma dosyasına yol yazmak için soru sorulabileceğini söyler. `False`, bu soruyu ve kullanıcı genelindeki yapılandırma dosyasını devre dışı bırakır. İndirme klasörü yalnızca bu sürecin ortam değişkenleriyle `data/mne_data` yapılır. Bunu `src/config.py` içindeki `configure_data_path` yapar.

## MOABB nedir ve neden kullanıldı

MOABB, Mother of All BCI Benchmarks paketidir. Sürüm 1.7.2. Görevi, birçok BCI veri setini tek tip bir Python arayüzüne koymaktır. Proje açısından kazancı şudur: katılımcı listesi, dosya adı ve MNE’ye dönüşüm, her veri seti için yeniden yazılmaz. Bedeli de vardır: dosyanın iç düzeni MOABB’nin o sürümdeki koduna bağlıdır. Bu rapordaki dönüşüm iddiaları, bu sürümün kaynağından okundu. Başka bir MOABB sürümü aynı sınıf adıyla farklı bir dosya biçimi isteyebilir.

## MNE-Python nedir ve neden kullanıldı

MNE-Python, EEG ve ilgili sinyaller için standart bir bilimsel kütüphanedir. Sürüm 1.13.2. Ham kaydı `Raw` nesnesinde, kanal türlerini ve örnekleme hızını `Info` içinde, zaman damgalı etiketleri `Annotations` içinde tutar. Proje, 3.3’te MNE’yi dosyayı indirmek için değil, MOABB’nin ürettiği `Raw` üzerinden kanal türü ve uyaran olayını okumak için kullanır. Çizim fonksiyonları henüz çağrılmaz.

## MOABB ile MNE ilişkisi

MOABB veri setini bulur ve MNE nesnesine çevirir. MNE, sinyal işleme ve çizim katmanıdır. Bu projede akış şöyledir:

```text
BNCI Horizon .mat dosyası
    -> MOABB _convert_run (birim çevirisi, STI kanalı, montaj, artefakt notu)
    -> mne.io.RawArray
    -> proje kodu kanal türünü ve find_events sonucunu okur
```

MATLAB okuması iki kez yapılır. Birincisi MOABB’nin dönüşümü, ikincisi proje kodunun `scipy.io.loadmat` ile alanları doğrudan saymasıdır. İkisi de aynı dosyayı okur. Amaç, MOABB’nin özetinin dosyadaki ham alanlarla çelişip çelişmediğini görmektir.

## `BNCI2014_001` sınıfı ne işe yarar

Sınıf, BCI Competition IV veri seti 2a’nın MOABB karşılığıdır. Kurucu fonksiyon şunları sabitler (`bnci_2014.py`):

- katılımcılar 1’den 9’a kadar
- oturum sayısı 2
- olay sözlüğü `{"left_hand": 1, "right_hand": 2, "feet": 3, "tongue": 4}`
- kod adı `BNCI2014-001`
- paradigma aralığı `interval=[2, 6]`
- paradigma türü `imagery`

`interval=[2, 6]`, ileride bir epok (epoch) üretilirse olay anından 2 saniye sonra başlayıp 6 saniye sonra bitecek pencere anlamına gelir. 3.3 bu pencereyi uygulamaz. Hiçbir epok üretilmedi. Aralık yalnızca nesnenin üzerinde durur.

Proje, kurucuya ek olarak `artifact_handling="annotate"` verir. Varsayılan `"ignore"` olsaydı artefakt notu eklenmezdi. `"annotate"`, reddetmeyen `bnci_artifact` notu ekler. Ayrıntı 10. bölümde.

## Elle indirmek ile MOABB üzerinden indirmek

Elle indirme, yarışmanın kendi GDF arşivini (`bbci.de` üzerindeki GDF zip) veya BNCI sayfasındaki dosyayı tarayıcıyla alıp bir klasöre koymaktır. MOABB yolu, URL’yi ve hedef klasörü koddan kurar, dosya varsa atlar, sonra aynı dosyayı `Raw` nesnesine çevirir.

Bu projenin yaptığı, ikinci yoldur. Proje kodu GDF indirmez ve GDF okumaz.

## Neden GDF yerine MATLAB

Bu proje GDF dosyasını MATLAB’a çevirmedi. MOABB 1.7.2’nin `_load_data_001_2014` fonksiyonu doğrudan `.mat` URL’si ister. Diskte bulunan 18 dosyanın uzantısı da `.mat` tir. GDF dosyası depoda yoktur.

Yarışmanın özgün dağıtımı GDF’dir. Bu bilgi, Tangermann ve diğerleri 2012 makalesinden ve yarışma açıklaması `desc_2a.pdf` alıntısından gelir. Her ikisi de dosyaların General Data Format (GDF) olduğunu ve BioSig ile okunduğunu yazar. BNCI Horizon kopyasının bu GDF’lerden MATLAB ürettiği, MOABB’nin davranışından çıkarılır. Bu rapor, GDF ile MAT bayt bayt karşılaştırılmadığı için “dönüşüm kayıpsızdır” demez.

MOABB sınıfının metadata alanı `file_format="GDF"` yazar. Diskteki dosya ise `.mat` tir. Metadata ile gerçek dosya burada ayrılır. Metadata cümlesi, bu çalışma için dosya biçiminin kanıtı olarak kullanılmaz.

## MATLAB dosyası ile özgün GDF arasındaki gözlenen ve belgelenen farklar

Belgelenen, yani yarışma açıklamasından gelen GDF olay kodları (`desc_2a.pdf` ve Tangermann 2012 ek tablosu):

| Kod | Anlam |
| --- | --- |
| 276 | Gözler açık, boşta EEG |
| 277 | Gözler kapalı, boşta EEG |
| 768 | Denemenin başlaması |
| 769 | Sol el ipucunun belirmesi, sınıf 1 |
| 770 | Sağ el ipucu, sınıf 2 |
| 771 | Ayak ipucu, sınıf 3 |
| 772 | Dil ipucu, sınıf 4 |
| 783 | Bilinmeyen ipucu |
| 1023 | Reddedilen deneme |
| 1072 | Göz hareketleri |
| 32766 | Yeni bir run’ın başlaması |

Bu kodların hiçbiri MATLAB dosyasının sayısal alanı olarak durmaz. Katılımcı 1, `A01T.mat` 4. run için bu rapor sırasında okunan alanlar şunlardır: `X`, `trial`, `y`, `classes`, `artifacts`, `fs`, `gender`, `age`. Kanal adı alanı yoktur. GDF olay kodu alanı yoktur.

Dosyada görülen karşılıklar:

| MATLAB’da duran | Örnek, katılımcı 1, oturum T, run 4 |
| --- | --- |
| `classes` | `['left hand', 'right hand', 'feet', 'tongue']` |
| `y` | 1, 2, 3, 4 değerleri, uzunluk 48 |
| `artifacts` | 0 ve 1, 48 eleman, sıfır olmayan sayısı 2 |
| `trial` | 48 örnek indeksi. İlk üçü 251, 2254, 4172 |
| `fs` | 250 |
| `X` | şekil `(96735, 25)`, `float64` |

Proje kodu, sınıf adını GDF koduna ancak CSV sütununa yazarken eşler. Bu eşleme dosyadan okunmuş bir GDF kodu değildir. 9. bölüm bunu ayırır.

## Dosyaların kaydedildiği klasör

`configure_data_path`, `data/mne_data` klasörünü oluşturur ve şu ortam değişkenlerini yalnızca çalışan sürece yazar:

- `MNE_DATA`
- `MNE_DATASETS_BNCI_PATH`

MOABB, imza `BNCI` için alt klasör adını `MNE-bnci-data` yapar. URL’den türeyen yol, bu makinede şudur:

```text
data/mne_data/MNE-bnci-data/~bci/database/001-2014/
```

18 dosyanın tamamı bu klasördedir. Betiğin `data_path` çağrısı bu konumu kullanır.

## Önbellek nasıl çalışır

Önbellek (cache), bir daha gerekirse diye saklanan kopyadır. `data_dl` hedef dosya varsa ve `force_update` kapalıysa indirmeyi atlar. README’nin “re-running the script reuses those files” cümlesi bu davranışa uyar. Dosya boyları bu rapor sırasında yeniden ölçüldü. Eksik dosya olsaydı MOABB ağa giderdi. 18 dosya durduğu için içerik okuması ağ gerektirmedi.

Aynı fonksiyon, hedef yoksa önce NEMAR deposuna bakıp oradan kopyalamayı da dener. Bu projede NEMAR klasöründe yalnızca `A01T.mat` ve `A01E.mat` vardır. Asıl 18 dosya `MNE-bnci-data` altındadır. İnceleme betiği NEMAR yolunu açmaz.

## İndirmenin eksiksiz olduğu nasıl kontrol edildi

İki ayrı kontrol vardır.

1. Betiğin kendi kontrolü: `verify_subjects_and_sessions` katılımcı 1-9 için dosya adından `T` ve `E` harfini arar. İkisi de yoksa `RuntimeError` yükseltir. Bu kontrol dosyanın içini açmaz. Yalnızca ad ve varlık bakar. Orijinal çalıştırmanın tablo dökümü depoda yok. CSV yalnızca katılımcı 1’i içerir.
2. Bu raporun kontrolü: klasörde 18 dosya sayıldı. Adlar `A01T` … `A09E` aralığını kaplar. Boyutlar aşağıdadır. İçerik okuması yalnızca `A01T.mat` ve `A01E.mat` için yapıldı. Diğer 16 dosyanın açılıp 9 run içerdiği bu raporda doğrulanmadı.

Katılımcı 4 eğitim dosyası diğerlerinden küçüktür (37 150 377 bayt). Yarışma metni, teknik bir sorun nedeniyle `A04T` EOG bloğunun daha kısa olduğunu ve yalnızca göz hareketi koşulunu içerdiğini söyler. Bu rapor `A04T.mat` içeriğini açmadığı için dosya boyunu bu cümlenin kanıtı saymaz. Boy, “bakılması gereken bir fark” olarak durur.

## Dokuz katılımcının dosyaları

| Katılımcı | Eğitim dosyası | Bayt | Değerlendirme dosyası | Bayt |
| --- | --- | --- | --- | --- |
| 1 | A01T.mat | 42 806 453 | A01E.mat | 43 772 146 |
| 2 | A02T.mat | 43 068 077 | A02E.mat | 44 218 409 |
| 3 | A03T.mat | 44 057 065 | A03E.mat | 42 316 292 |
| 4 | A04T.mat | 37 150 377 | A04E.mat | 41 730 824 |
| 5 | A05T.mat | 42 452 392 | A05E.mat | 44 392 496 |
| 6 | A06T.mat | 44 581 256 | A06E.mat | 43 395 510 |
| 7 | A07T.mat | 42 809 746 | A07E.mat | 42 242 294 |
| 8 | A08T.mat | 45 032 065 | A08E.mat | 46 282 127 |
| 9 | A09T.mat | 44 785 478 | A09E.mat | 44 780 912 |

`T` harfi, projenin eğitim oturumu olarak ayırdığı kayıttır (`SESSION_TRAIN`). `E`, değerlendirme oturumudur (`SESSION_EVAL`). MOABB aynı dosyaları sözlükte `0train` ve `1test` anahtarlarıyla döndürür. Harf ile anahtar eşlemesi proje kodundadır: `0train -> T`, `1test -> E`.

## NEMAR klasörü hakkında doğrulanamayan ve çelişen bilgiler

`data/mne_data/NEMAR/nm000139/` bu inceleme betiğinin ürünü olarak belgelenmemiştir. `sourcedata_provenance.json` şunları yazar: alınma tarihi 2026-08-11, MOABB 1.5.0, kaynak yol bir küme bilgisayarındaki `/expanse/lustre/...` dizini, beklenen dosya sayısı 18. Diskte bu klasörde yalnızca katılımcı 1’in iki dosyası vardır. `dataset_description.json` üretici olarak MOABB 1.4.3 yazar. Proje ise MOABB 1.7.2 kullanır.

Aynı klasörün `README.md` dosyası, gözlenen MATLAB içeriğiyle ve sınıfın kendi docstring’iyle çelişir. Örnekler: “iki sınıflı” ifadesi (dosyada dört sınıf adı vardır), “asynchronous” ifadesi, çevrimiçi süzgeç olarak 0.05-200 Hz (sınıf metni 0.5-100 Hz der). Bu README, deney protokolünün kaynağı olarak kullanılmaz.

Doğrulanamayanlar, kesin gerçek diye yazılmayanlar:

- GDF’den MAT’e dönüşümün hangi yazılım sürümüyle ve kayıpsız yapıldığı.
- BNCI Horizon sayfasının bu rapor sırasında HTML olarak açılması. Sayfa isteği zaman aşımına uğradı. URL, MOABB kaynağındaki dizeden bilinir.
- Katılımcı 2-9 dosyalarının iç alanlarının katılımcı 1 ile aynı olduğu.
- `A04T` içeriğinin yarışma metnindeki kısa EOG bloğuyla birebir olduğu.

---

# 4. EEG veri setinin temel kavramları

Bu bölüm, terimleri bu veri setindeki karşılıklarıyla ayırır.

## EEG

EEG, kafa derisine yerleştirilen elektrotlarla ölçülen, beyindeki sinir hücrelerinin toplu elektriksel etkisidir. Bu veri setinde 22 EEG kanalı vardır. Yarışma metni, elektrotların Ag/AgCl olduğunu, kaydın monopol olduğunu, referansın sol mastoid ve topraklamanın sağ mastoid olduğunu söyler. Örnekleme 250 Hz, bant geçiren süzgeç yaklaşık 0.5-100 Hz ve 50 Hz çentik süzgeci belgelerde yer alır. Bu süzgeçler kayıt sırasında uygulanmıştır. Proje kodu yeni bir süzgeç uygulamaz.

## EOG

Elektrookülografi (electrooculography, EOG), göz hareketinin ve göz kırpmanın ürettiği elektriksel işarettir. Bu veri setinde üç monopol EOG kanalı vardır: `EOG1`, `EOG2`, `EOG3`. Yarışma metni, bu kanalların artefakt işlemi için verildiğini ve sınıflandırmada kullanılmaması gerektiğini söyler. Göz hareketi, alın ve şakak elektrotlarına da karışır. EOG kanalı, bu karışmayı sonradan fark etmek için tutulur. Kendisi bir motor imgeleme sınıfı değildir.

## Subject

Katılımcı (subject), kaydın alındığı kişidir. Bu sette 9 kişi vardır. Dosya adının ilk sayısı katılımcıdır: `A01T` birinci kişidir. Kişiler arası sinyal farklıdır. Bu yüzden bir kişinin modeli, başka bir kişide doğrudan aynı başarıyı vermeyebilir. Proje şimdilik kişi 1’in içeriğini incelemiştir.

## Session

Oturum (session), aynı kişinin ayrı bir günde yapılan kayıt bloğudur. Her kişide iki oturum vardır. `T` eğitim, `E` değerlendirmedir. Aynı kişi olsa bile elektrot yerleşimi ve uyanıklık günler arasında değişir. Bu yüzden `E`, model seçmek için kullanılmamalıdır. `config.py` bu kuralı yorum olarak yazar. İnceleme betiği `E` dosyasını okur. Okumak, o oturumla model ayarlamak değildir. Model henüz yoktur.

## Run

Run, oturumun içindeki kesintisiz kayıt parçasıdır. MATLAB dosyasında katılımcı 1 için 9 run vardır. Yarışma metni, motor imgeleme kısmını “6 run” diye anlatır ve oturumun başında yaklaşık 5 dakikalık bir EOG kaydı olduğunu söyler. MOABB, denemesi olmayan run’ı `Raw` listesine koymaz. Katılımcı 1’de bu, ilk üç run’dır. Kalan altı run, `0` … `5` adlarıyla döner.

## Trial

Deneme (trial), tek bir ipucunun verildiği ve kişinin bir sınıfı imglediği kısa aralıktır. İmgeleme run’larında `y` dizisinin uzunluğu 48’dir. Dört sınıfın her birinden 12 deneme vardır. İlk üç run’da `trial` ve `y` uzunluğu 0’dır. Yani o run’lar deneme içermez.

## Sample

Örnek (sample), bir kanalın zaman eksenindeki tek bir ölçümüdür. 250 Hz’de ardışık iki örnek arasında 4 milisaniye vardır. `X` matrisinin bir satırı, 25 kanalın aynı andaki örnekleridir.

## Channel

Kanal (channel), bir elektrotun zaman serisidir. MATLAB `X` matrisinde 25 sütun vardır. MOABB buna `STI` adında 26. bir kanal ekler. `STI` ölçülmüş bir elektrot değildir.

## Sampling frequency

Örnekleme frekansı (sampling frequency) `fs` alanındadır ve 250 Hz’dir. Anlamı: her kanal, her saniye 250 kez ölçülür.

Sayısal örnekler:

- 1 saniye = 250 örnek.
- 1 örnek = 1/250 saniye = 0.004 saniye = 4 ms.
- 4 saniyelik bir imgeleme penceresi = 1000 örnek.
- Katılımcı 1, run 4: 96 735 örnek / 250 = 386.94 saniye = 6 dakika 26.94 saniye.

Run süreleri 7. bölümün tablolarındadır.

## Event

Olay (event), zaman ekseninde “burada bir şey oldu” bilgisidir. MNE’de bir olay üç sayıdan oluşur: örnek indeksi, bir önceki uyaran değeri, olay kodu. Katılımcı 1, eğitim oturumunun MOABB’deki ilk imgeleme run’ında ilk olay `[250, 0, 4]` olarak okundu. Anlamı: 0 tabanlı örnek 250’de uyaran 0’dan 4’e geçmiştir. MATLAB’daki `trial` ilk değeri 251’dir. MOABB, 1 tabanlı indeksi 0 tabanlıya çevirir: 251 − 1 = 250. Kod 4, dosyadaki dördüncü sınıf olan dildir (`classes` sırası).

## Event ID

Olay kimliği (event id), sınıf adı ile tamsayı kodun eşleşmesidir. İki ayrı eşleşme vardır ve karıştırılmamalıdır.

- MOABB nesnesinin `event_id` alanı, kurucuda verilen sözlüktür: `left_hand=1`, `right_hand=2`, `feet=3`, `tongue=4`. Taban sınıf bunu `self.event_id = events` ile saklar.
- MATLAB `y` değeri, `classes` listesine 1 tabanlı indekstir. Katılımcı 1’de sıra aynı olduğu için sayılar çakışır. Bu çakışma dosyanın her katılımcıda aynı sırayı taşıdığının kanıtı değildir. Yalnızca kişi 1 okundu.

GDF kodları 769-772 bu `event_id` değildir. Proje onları CSV’de etiket olarak üretir.

## Annotation

Not (annotation), bir başlangıç zamanı, bir süre ve bir yazıdan oluşur. Katılımcı 1’in ilk imgeleme run’ında 2 not vardır. Yazıların hepsi `bnci_artifact` tir. Süre 4.0 saniyedir. İlk notun başlangıcı 171.072 saniyedir. MOABB, artefaktlı denemenin `trial` örneğinden 2 saniye sonrasına bu notu koyar ve 6 saniyede bitirir. Aralık `(2, 6)`, `_load_data_001_2014` içinde `artifact_interval` olarak geçilir. 4 saniye, 6 − 2 farkıdır. Sınıf adları bu `Raw` nesnesinin notlarına yazılmaz. Sınıf, `STI` kanalındaki sayıdır.

## Stimulus channel

Uyaran kanalı (stimulus channel), ölçülmüş voltaj değildir. MOABB’nin deneme anına sınıf numarasını yazdığı yapay kanaldır. Adı `STI`, türü `stim` dir. Değeri deneme anında 1, 2, 3 veya 4 olur, diğer örneklerde 0’dır. Bu rapor sırasında ilk imgeleme run’ında `STI` benzersiz değerleri 0, 1, 2, 3 ve 4 olarak görüldü.

## Artifact

Artefakt (artifact), beyin aktivitesi olmayan elektriksel bozulmadır. Göz kırpma, yutkunma, çene kasılması ve elektrotun oynaması sık kaynaklardır. Bu dosyada artefakt, uzmanların veya yarışma düzeninin denemeyi bozuk saydığını gösteren bir bayraktır. Bayrak, sinyalin kendiliğinden “temiz” olduğunu kanıtlamaz. Bayrağı 0 olan bir denemede de küçük bir göz hareketi kalmış olabilir. Dosya bunu ayrıca söylemez.

## Raw EEG

Ham EEG (raw EEG), denemelere kesilmemiş, sürekli kayıttır. MNE’de karşılığı `RawArray` dir. Şekli kanal sayısı × örnek sayısıdır. İlk imgeleme run’ı `(26, 96735)` olarak okundu. MATLAB’daki aynı run `(96735, 25)` dir. Fark 6. bölümde açıklanır.

## Epoch

Epok (epoch), sürekli kayıttan bir olaya göre kesilmiş kısa parçadır. Örneğin olaydan 2 saniye sonra başlayıp 6 saniye sonra biten 4 saniyelik pencere. Bu projede `mne.Epochs` çağrılmaz. Epok yoktur. `interval=[2, 6]` yalnızca ilerisi için MOABB nesnesinde durur.

## Hiyerarşi

```text
Veri seti BNCI2014_001
└── Katılımcı (subject) 1..9
    └── Oturum (session) T = 0train , E = 1test
        └── Run
            ├── MATLAB dosyasında 9 run
            └── MOABB Raw listesinde, denemesi olan 6 run
                └── Deneme (trial)  imgeleme run'ında 48 tane
                    └── Örnek (sample)  250 tanesi = 1 saniye
                        └── Kanal (channel)  MATLAB'da 25, MNE'de 26
```

Katılımcı 1, eğitim oturumu, run 4 örneği:

```text
A01T.mat
  run 4
    96735 örnek  x  25 kanal
    48 deneme
    her deneme bir y etiketi ve bir artifacts bayrağı taşır
    denemeler arası ilk aralık: 2254 - 251 = 2003 örnek = 8.012 saniye
```

Bu 8.012 saniye, ardışık iki `trial` indeksi arasındaki süredir. Yarışma metnindeki “6 saniye imgeleme, sonra kısa ara” anlatısıyla çelişmez, fakat bu rapor o aralığın kaç saniyesinin imgeleme, kaç saniyesinin mola olduğunu dosyadan ayırmaz. GDF’deki 768 ve 769 olaylarının örnek numaraları MAT dosyasında ayrı ayrı durmaz.

---

# 5. Yazılan Python kodlarının ayrıntılı analizi (3.3)

İncelenen kaynaklar:

- `notebooks/03_dataset_inspection.py` (135 satır)
- `src/data_loading.py` (357 satır)
- `src/config.py` (96 satır)
- `src/__init__.py` (3 satır)

Aşağıdaki bloklar dosya sırasını izler. Satır numaraları bu raporun yazıldığı andaki dosyalara aittir.

## 5.1 Betiğin başlığı ve yolu

**Dosya ve satır numaraları:** `notebooks/03_dataset_inspection.py`, satır 1-18.

**Kaynak kod:**

```python
"""Steps 3.2 and 3.3: download BNCI2014_001 and inspect subject 1.

Run from the project root:

    python notebooks/03_dataset_inspection.py

Raw class names, y codes, and artifact flags are printed before they are
mapped to the BCI Competition IV-2a GDF codes (769, 770, 771, 772, 1023).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
```

**Amacı:** Betik `notebooks/` içindedir. `src` paketi ise bir üst klasördedir. Python, betiği dosya yoluyla çalıştırınca `sys.path` içine betiğin klasörünü koyar, proje kökünü koymaz. Bu blok kökü arama yoluna ekler. Böylece `from src.config import ...` çalışır.

**Satır satır açıklama:**

- `from __future__ import annotations`, tip ipuçlarını hemen değerlendirmek yerine dize olarak saklar. Python 3.11’de davranış farkı bu betikte görünmez. İleriye dönük bir yazım tercihidir.
- `ROOT = Path(__file__).resolve().parents[1]`: `__file__` bu betiğin yoludur. `resolve()` mutlak yol yapar. `parents[0]` `notebooks/`, `parents[1]` proje köküdür. Klasör adı `bci-uav` olsa da `EEG...` olsa da aynı satır çalışır. Mutlak yol yazılmamıştır.
- `sys.path.insert(0, str(ROOT))` kökü arama listesinin başına koyar. Aynı yol zaten varsa ikinci kez eklemez.

**Kullanılan fonksiyonlar:** `Path.resolve` sembolik bağlantıları çözer ve mutlak yol döndürür. `parents` bir dizidir. Dönüş değeri `Path` olur.

**Girdi:** İşletim sisteminin verdiği dosya yolu.

**Çıktı:** `ROOT` adlı bir `Path`. Bu makinede proje kökü `C:\Users\sezer\OneDrive\Desktop\bci-uav` dizinine çözülür.

**Veri tipi:** `ROOT` bir `pathlib.Path` dir.

**Alternatif:** Paketi `pip install -e .` ile kurmak, `sys.path` eklemeye gerek bırakır. Bu depoda `pyproject.toml` yoktur. Ortam değişkeni `PYTHONPATH` de kullanılabilirdi. O, kullanıcının kabuğuna bağlıdır ve unutulursa import bozulur. Dosyadan hesaplanan kök, bu ikisinden daha taşınabilirdir.

**Olası hata:** Betik başka bir klasöre kopyalanır da `src` bir üstte olmazsa import kırılır. `parents[1]` iki seviye varsayar.

**Projedeki önemi:** Sonraki bütün göreli yollar bu köke bağlıdır. Klasör adı değişince kaynak kodun bozulmamasının nedeni budur.

## 5.2 İçe aktarmalar

**Dosya ve satır numaraları:** `notebooks/03_dataset_inspection.py`, satır 20-33.

**Kaynak kod:**

```python
import pandas as pd

from src.config import DATASET_NAME, RANDOM_SEED, SUBJECTS, set_seed
from src.data_loading import (
    GDF_MEANING,
    build_summary_table,
    create_dataset,
    download_all_subjects,
    inspect_mat_runs,
    moabb_session_report,
    save_subject_summary,
    session_letter_from_path,
    verify_subjects_and_sessions,
)
```

**Amacı:** Betik, hesabı kendisi yapmaz. Hesabı `src` içine koyup burada sıraya dizer. Bu, 3.4’te aynı indirme fonksiyonunun yeniden yazılmaması içindir.

**Satır satır açıklama:** `pandas` tablo birleştirmek için gelir. `DATASET_NAME` metin olarak `BNCI2014_001` dir. `SUBJECTS` 1’den 9’a kadar listedir. Diğer isimler 5. bölümün devamında açılır.

**Kullanılan fonksiyonlar:** Bu satırlar fonksiyon çağırmaz. İsim bağlar.

**Girdi ve çıktı:** Yok. İçe aktarma sırasında `config.py` ve `data_loading.py` yüklenir. `data_loading.py` üst düzeyde MOABB’yi import etmez. MOABB importu `load_dataset_class` içindedir ve ilk `create_dataset()` çağrısına kadar ertelenir.

**Veri tipi:** `SUBJECTS` `list[int]`, uzunluk 9. `GDF_MEANING` `dict[str, str]`.

**Alternatif:** Her şeyi tek dosyada yazmak mümkündü. Ayrım, inceleme betiği ile yeniden kullanılacak fonksiyonları ayırır.

**Olası hata:** `src` yol eklenmeden import edilirse `ModuleNotFoundError` olur. Blok 5.1 bunu önler.

**Projedeki önemi:** Betiğin hangi işlevleri kullandığının listesidir. Listede `mne.events_from_annotations` yoktur. O fonksiyon bu projede çağrılmaz.

## 5.3 `_print_mat_run`

**Dosya ve satır numaraları:** `notebooks/03_dataset_inspection.py`, satır 35-45.

**Kaynak kod:**

```python
def _print_mat_run(run: dict) -> None:
    print(f"  run {run['run']}:")
    print(f"    sampling rate: {run['sfreq_hz']} Hz")
    print(f"    X shape: {run['n_samples']} samples x {run['n_channels_in_file']} channels")
    print(f"    raw classes: {run['raw_classes']}")
    print(f"    raw y values: {run['raw_y_values']}")
    print(f"    raw artifact flag values: {run['raw_artifact_values']}")
    print(f"    trials per class (from y, before GDF mapping): {run['label_counts']}")
    print(f"    class trials: {run['n_class_trials']}")
    print(f"    rejected (nonzero artifact flag): {run['n_rejected']}")
```

**Amacı:** GDF koduna eşlemeden önce, dosyada gerçekten duran sınıf adını, `y` değerlerini ve artefakt bayrağını ekrana yazmak. Docstring’in vaadi budur. Fonksiyon dosyaya yazmaz.

**Satır satır açıklama:** Her `print` bir sözlük alanını yazar. `label_counts`, sınıf adından sayılmıştır. `n_rejected`, sıfır olmayan artefakt bayrağı sayısıdır. GDF kodu bu fonksiyonda basılmaz. GDF sözlüğü daha sonra, döngünün sonunda basılır.

**Girdi:** `inspect_mat_runs` fonksiyonunun ürettiği bir `dict`.

**Çıktı:** Standart çıktı. Dönüş değeri `None`.

**Veri tipi:** `run` bir sözlüktür. Sayısal alanlar `int` veya `float` olur. `raw_classes` bir `list[str]` dir.

**Alternatif:** `logging` modülü, çıktıyı seviyeye göre süzer. `print` bu aşama için yeterlidir. Kalıcı kayıt CSV’dedir. Ekran çıktısının tam kopyası depoda yoktur.

**Olası hata:** Anahtar eksikse `KeyError` olur. Anahtarlar `inspect_mat_runs` ile aynı dosyada üretildiği için bu betikte eksik anahtar beklenmez.

**Projedeki önemi:** Ekranda görülen “left hand” ile CSV’deki “769” sütununun aynı şey olmadığını öğrencinin görmesini sağlar. Biri dosyadadır, diğeri eşlemedir.

## 5.4 `main`: tohum, veri seti nesnesi, katılımcı listesi

**Dosya ve satır numaraları:** `notebooks/03_dataset_inspection.py`, satır 48-59. Tohum fonksiyonu `src/config.py`, satır 37-47.

**Kaynak kod:**

```python
def main() -> None:
    set_seed(RANDOM_SEED)
    print(f"Dataset: {DATASET_NAME}")
    print(f"Random seed: {RANDOM_SEED}")

    dataset = create_dataset()
    print(f"MOABB class: {type(dataset).__name__}")
    print(f"MOABB subject_list: {list(dataset.subject_list)}")
    print(f"MOABB dataset.event_id: {getattr(dataset, 'event_id', None)}")
    missing = [subject for subject in SUBJECTS if subject not in list(dataset.subject_list)]
    if missing:
        raise RuntimeError(f"MOABB subject list is missing {missing}")
```

`set_seed`:

```python
def set_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
```

**Amacı:** Çalışmanın hangi veri setinde ve hangi tohumla açıldığını yazmak. MOABB’nin döndürdüğü sınıf, katılımcı listesi ve `event_id` beklenenden saparsa durmak.

**Satır satır açıklama:**

- `set_seed(42)` Python `random` ve NumPy üreteçlerini 42 yapar.
- `PYTHONHASHSEED` ortam değişkeni, süreç başladıktan sonra yazılır. CPython, sözlük sırasını etkileyen hash tohumunu süreç açılırken okur. Bu satır, çalışan sürecin hash düzenini geriye dönük değiştirmez. Etkisi, bu süreçten sonra başlatılacak bir alt süreç içindir. Bu betik alt süreç başlatmaz.
- `create_dataset()` MOABB nesnesini kurar. Ayrıntı 5.10.
- `getattr(..., None)`, `event_id` yoksa çökmek yerine `None` basar. Taban sınıfta alan vardır: `self.event_id = events`. README’de kayıtlı basılan değer `{'left_hand': 1, 'right_hand': 2, 'feet': 3, 'tongue': 4}` dir. Kurucu da aynı sözlüğü geçirir. Bu rapor betiği yeniden çalıştırmadı. Sözlük, kaynak koddan ve README’den bilinir.
- Eksik katılımcı varsa `RuntimeError` çalışmayı keser. Sessizce 8 kişiyle devam etmez.

**Tohum gerçekten kullanılıyor mu:** Hayır, rastgele bir çekiliş yoktur. İndirme, dosya okuma ve sayım deterministiktir. README bunu açıkça yazar: tohum bu adımda kullanılmaz, sonraki bölme ve modeller oradan import etmelidir. `set_seed` çağrısı iz bırakır, fakat bu betikte hiçbir dizi karılmaz. Bunu “model 42 tohumuyla eğitildi” diye okumak yanlış olur.

**Girdi:** Sabitler.

**Çıktı:** Ekran yazısı ve bir `BNCI2014_001` nesnesi.

**Veri tipi:** `dataset.subject_list` 1..9 tamsayı listesidir. `event_id` bir sözlüktür.

**Alternatif:** Tohumu hiç çağırmamak daha dürüst bir 3.3 olurdu. Erken çağırmak, sonraki aşamanın import edeceği fonksiyonu şimdiden sınar. İkisi de savunulabilir. Mevcut seçim, çağırmak ve README’de “bu adımda kullanılmıyor” diye uyarmaktır.

**Olası hata:** Tohumun çağrılmış olması, öğrenciyi “sonuç rastgeleliğe karşı korunuyor” sanısına götürebilir. Bu adımda korunacak rastgelelik yoktur. `PYTHONHASHSEED` geç atandığı için hash sırası da kilitlenmez. Sözlük sırası Python 3.11’de ekleme sırasıdır. Bu betiğin doğruluğu hash sırasına bağlı değildir.

**Projedeki önemi:** Sonraki bölünmüş doğrulama (cross-validation) aynı sabitten tohum almalıdır. Sabit tek yerde durur: `RANDOM_SEED = 42`.

## 5.5 İndirme ve dosya kontrolü

**Dosya ve satır numaraları:** `notebooks/03_dataset_inspection.py`, satır 61-67.

**Kaynak kod:**

```python
print("Downloading session files for subjects 1-9 (cached on later runs)...")
files_by_subject = download_all_subjects(dataset)
inventory = verify_subjects_and_sessions(files_by_subject)
print(inventory.to_string(index=False))
if not bool(inventory["has_T"].all() and inventory["has_E"].all()):
    raise RuntimeError("Not every subject has both session T and session E.")
print("Verified: subjects 1-9 each have session T (train) and session E (eval).")
```

**Amacı:** Dokuz kişinin ikişer dosyasının yolunu almak ve T ile E’nin her kişide bulunduğunu zorlamak.

**Satır satır açıklama:** `download_all_subjects` sözlük döndürür. Anahtar katılımcı numarası, değer dosya yollarının listesidir. `verify_subjects_and_sessions` bu yollardan bir tablo kurar. `has_T` ve `has_E` mantıksal sütunlardır. `.all()` hepsi doğru mu diye bakar. Biri yanlışsa exception, kısmi bir CSV yazılmasını engeller. Bu kontrol, dosya indirildikten sonra ve katılımcı 1’in ayrıntılı okumasından önce gelir.

**Girdi:** MOABB veri seti nesnesi.

**Çıktı:** Ekranda 9 satırlık bir tablo. Bu tablonun metni depoda saklı değildir. Dosya varlığı bu rapor sırasında ayrıca sayıldı: 18 dosya.

**Veri tipi:** `files_by_subject` `dict[int, list[Path]]`. `inventory` bir `pandas.DataFrame`. Dokuz satır, sütunlar `subject`, `n_files`, `sessions`, `has_T`, `has_E`, `files`.

**Alternatif:** Dosyaları elle saymak. Kodun avantajı, bir dosya eksikse betiğin devam etmemesidir.

**Olası hata:** Dosya adı `T` veya `E` ile biter de içi boş veya bozuksa bu kontrol geçilir. Kontrol bir bütünlük sağlaması (checksum) karşılaştırmaz. İçerik bozulması burada yakalanmaz.

**Projedeki önemi:** “Dokuz kişi indirildi” cümlesinin kodda karşılığı dosya adı kontrolüdür. “Dokuz kişi incelendi” cümlesinin karşılığı değildir.

## 5.6 Katılımcı 1 dosya listesi ve MOABB yüklemesi

**Dosya ve satır numaraları:** `notebooks/03_dataset_inspection.py`, satır 69-75.

**Kaynak kod:**

```python
subject_files = files_by_subject[1]
print("Subject 1 files:")
for path in subject_files:
    print(f"  session {session_letter_from_path(path)}: {path}")

print("Loading subject 1 through MOABB to read channel types and event_id...")
moabb_report = moabb_session_report(dataset, subject=1)
```

**Amacı:** Önce ham dosya yolunu yazmak, sonra aynı kişinin kaydını MOABB’den `Raw` olarak yükleyip kanal türü ve olay raporu almak.

**Satır satır açıklama:** `files_by_subject[1]`, indirme sözlüğünden birinci kişiyi seçer. Sıralama `download_all_subjects` içindedir: T dosyası E’den önce gelir. `moabb_session_report` her iki oturumu da belleğe alır. Yalnızca ekrana basılacak bir ara yapıdır. CSV’ye olay kodları yazılmaz.

**Girdi:** Dosya yolları ve veri seti nesnesi.

**Çıktı:** `moabb_report` sözlüğü. Anahtarlar `subject` ve `sessions`. Oturum anahtarları bu rapor sırasında ayrıca çağrılan `_load_data_001_2014(artifact_handling="annotate")` ile `0train` ve `1test` olarak görüldü. Her birinde 6 run vardır. Run anahtarları `'0'` … `'5'` dir.

**Veri tipi:** İç içe `dict`. En dipte MNE alanlarından üretilmiş listeler ve tamsayılar durur. `Raw` nesnesinin kendisi rapora konmaz. Kanal adları kopyalanır.

**Alternatif:** Yalnızca MATLAB okumak, kanal türünü vermez. MOABB yüklemesi tür ve `STI` için gerekir. Yalnızca MOABB okumak da `classes` metnini ve ham `y` değerlerini bu betiğin istediği açıklıkta göstermez. İkisi birlikte kullanılır.

**Olası hata:** `moabb_session_report` bütün oturumları belleğe alır. Katılımcı 1 için bu, 12 `Raw` nesnesidir (2 oturum × 6 run). Bu boyutta bellek sorunu gözlenmedi. Dokuz kişi aynı anda yüklenmez.

**Projedeki önemi:** Kanal türü iddiasının kaynağı bu çağrıdır. MATLAB dosyası tür alanı taşımaz.

## 5.7 Oturum döngüsü ve MATLAB run’larının basılması

**Dosya ve satır numaraları:** `notebooks/03_dataset_inspection.py`, satır 77-89.

**Kaynak kod:**

```python
tables = []
for path in subject_files:
    letter = session_letter_from_path(path)
    print("=" * 72)
    print(f"Subject 1  session {letter}  file {path.name}")
    print("=" * 72)
    mat_runs = inspect_mat_runs(path)
    trial_runs = [run for run in mat_runs if run["has_trials"]]
    print(f"Runs in file: {len(mat_runs)}")
    print(f"Runs with class trials: {len(trial_runs)}")
    print("Raw run contents (printed before GDF code mapping):")
    for run in mat_runs:
        _print_mat_run(run)
```

**Amacı:** Her dosyayı (önce T, sonra E) açıp 9 run’ın ham içeriğini basmak.

**Satır satır açıklama:** `letter` dosya adından `T` veya `E` olur. `inspect_mat_runs` 9 sözlük döndürür. `has_trials`, hem `trial` hem `y` doluysa doğrudur. Katılımcı 1’de bu, run 4-9 için doğrudur. Run 1-3 için yanlıştır. `len(mat_runs)` 9, `len(trial_runs)` 6 olur. Bu sayılar CSV’deki `has_trials` sütunuyla uyumludur.

**Girdi:** `A01T.mat` ve `A01E.mat` yolları.

**Çıktı:** Ekran ve `mat_runs` listesi. Kalıcı tablo henüz yazılmaz.

**Veri tipi:** `mat_runs` `list[dict]`, uzunluk 9.

**Alternatif:** Yalnızca denemeli run’ları basmak, EOG bloklarını gizlerdi. Kod hepsini basar. Bu, “MOABB neden 6 run döndürüyor” sorusunun cevabını dosyada görünür kılar.

**Olası hata:** `has_trials` tanımı `trial` veya `y` boşsa yanlıştır. İkisi farklı uzunlukta olsaydı yine yanlış sayılırdı ve bu fark ayrıca raporlanmazdı. Katılımcı 1’de ikisi de 0 veya ikisi de 48’dir. Başka bir kişide sapma olsaydı bu bayrak onu ayırmazdı.

**Projedeki önemi:** 9 ile 6 run farkının kanıtı bu döngüdür.

## 5.8 Kanal türleri, STI olayları ve notlar

**Dosya ve satır numaraları:** `notebooks/03_dataset_inspection.py`, satır 91-120.

**Kaynak kod:**

```python
channel_info = None
for session_key, session in moabb_report["sessions"].items():
    if session["letter"] != letter:
        continue
    print(f"MOABB session key: {session_key!r}  runs loaded: {session['n_runs_loaded']}")
    first = session["runs"][0]
    channel_info = {
        "eeg": first["eeg"],
        "eog": first["eog"],
        "names": first["ch_names"],
        "types": first["ch_types"],
    }
    print(f"Sampling rate reported by MNE: {first['sfreq']} Hz")
    print("Channel names and types (EOG set to type 'eog'):")
    for name, ctype in zip(first["ch_names"], first["ch_types"]):
        print(f"  {name}: {ctype}")
    print(f"EEG ({len(first['eeg'])}): {first['eeg']}")
    print(f"EOG ({len(first['eog'])}): {first['eog']}")
    print("Stim codes per loaded run (MNE find_events on STI):")
    for run in session["runs"]:
        print(
            f"  run {run['run_name']}: n_events={run['n_events']} "
            f"codes={run['stim_codes']} "
            f"annotations={run['annotation_names']} "
            f"artifact_annotations={run['n_artifact_annotations']}"
            + (f" stim_error={run['stim_error']}" if run["stim_error"] else "")
        )
if channel_info is None:
    raise RuntimeError(f"MOABB did not return session {letter} for subject 1.")
```

**Amacı:** MATLAB’dan gelen oturum harfini, MOABB’nin `0train` / `1test` anahtarıyla eşlemek. Kanal listesini ve her yüklenen run’ın uyaran kodlarını basmak.

**Satır satır açıklama:**

- Döngü, harfi eşleşmeyen oturumu atlar.
- `first = session["runs"][0]`, o oturumun ilk yüklenen run’ıdır. Bu, dosyadaki run 4’tür. Run 1 değildir. MOABB ilk üçü atmıştır.
- `channel_info` yalnızca bu ilk run’dan alınır ve sonra dosyadaki 9 run’ın hepsine CSV’de yapıştırılır. STI adı, denemesi olmayan run satırlarına da yazılır. MATLAB’da o run’larda STI sütunu yoktur. Bu, 12. bölümde orta önemde bir yorum riskidir.
- `zip`, kanal adı ile türü yan yana basar.
- İç döngü, MOABB’nin 6 run’u için olay sayısını basar. `run_name` `'0'` … `'5'` dir. Dosyadaki run numarası 4 … 9’dur. Ekranda ikisi ayrı satırlardadır. CSV’de MOABB run adı yoktur.
- `stim_error` boş değilse basılır. `find_events` `ValueError` verirse dolar. Bu rapor sırasında aynı yükleme yolu `ValueError` vermeden 48 olay döndürdü. Orijinal betiğin ekranındaki `stim_error` metni depoda yoktur.

**Girdi:** `moabb_report` ve oturum harfi.

**Çıktı:** Ekran ve `channel_info` sözlüğü. EEG listesi 22 ad, EOG listesi 3 addır.

**Veri tipi:** Listeler `list[str]`. `n_events` `int`.

**Alternatif:** Her MATLAB run’ı için ayrı bir MNE nesnesi kurmak, run 1-3’e STI yazılmasını engellerdi. MOABB o run’ları bilinçli olarak atar (`len(run.trial) == 0` ise `None` döner). Proje, kanal listesini oturum başına bir kez alır.

**Olası hata:** İki oturumun kanal sırası farklı olsaydı, yalnızca ilk run’ın listesi bütün satırlara yazılırdı. Katılımcı 1’de her iki oturumun ilk yüklenen run’ı aynı 26 adı taşıyor. Bu, `_load_data_001_2014` içindeki sabit isim listesinden gelir. Dosya kendi kanal adını taşımadığı için “dosya böyle demiş” denemez.

**Projedeki önemi:** EEG, EOG ve STI ayrımının göründüğü yerdir. Sınıflandırıcıya gidecek kanal tartışması burada başlar.

## 5.9 GDF sözlüğü, tablo ve CSV

**Dosya ve satır numaraları:** `notebooks/03_dataset_inspection.py`, satır 122-134.

**Kaynak kod:**

```python
print("GDF code glossary (competition codes corresponding to the labels above):")
for code, meaning in GDF_MEANING.items():
    print(f"  {code}: {meaning}")
tables.append(build_summary_table(1, letter, path, mat_runs, channel_info))

summary = pd.concat(tables, ignore_index=True)
out = save_subject_summary(summary)
print(f"Saved summary table: {out}")
print(f"Summary rows: {len(summary)}")
```

Ve dosyanın sonu:

```python
if __name__ == "__main__":
    main()
```

**Amacı:** GDF sözlüğünü, ham sayılar basıldıktan sonra ekrana yazmak. İki oturum tablosunu alta alta yapıştırıp CSV’ye kaydetmek.

**Satır satır açıklama:**

- Sözlük beş kod içerir: 769, 770, 771, 772, 1023. Bu basım, dosyadan okuma değildir. Sabit bir açıklamadır.
- `build_summary_table` bir oturumun 9 satırını kurar. `tables` iki tablo tutar.
- `pd.concat(..., ignore_index=True)` satır indeksini 0’dan yeniden dizer. Eski indeksler korunmaz.
- `save_subject_summary` `results/subject1_summary.csv` yoluna yazar.
- `if __name__ == "__main__"` koşulu, dosya import edilirse `main` çalışmasın diye konur. Komut satırından çalışınca çalışır.

**Girdi:** İki oturumun run listeleri ve kanal bilgisi.

**Çıktı:** 18 satırlık CSV. `len(summary)` 18 olmalıdır: 2 dosya × 9 run. Dosyada 18 veri satırı vardır. Başlık ayrıdır.

**Veri tipi:** `summary` bir `DataFrame`. 18 satır, 25 sütun.

**Alternatif:** Her oturumu ayrı CSV yapmak. Tek dosya, eğitim ve değerlendirmeyi yan yana karşılaştırmayı kolaylaştırır. `session` sütunu ikisini ayırır.

**Olası hata:** Betik ikinci kez çalışırsa CSV’nin üzerine yazar. Eski bir elle düzeltme varsa silinir. Şu an CSV kodun üreteceği tabloyla uyumludur. Bu rapor dosyayı yeniden yazmadı.

**Projedeki önemi:** Akademik rapora konacak tablonun kaynağı bu CSV’dir.

## 5.10 `create_dataset` ve `load_dataset_class`

**Dosya ve satır numaraları:** `src/data_loading.py`, satır 56-71.

**Kaynak kod:**

```python
def load_dataset_class():
    """Return the MOABB class for BNCI2014_001."""
    from moabb.datasets import BNCI2014_001

    return BNCI2014_001


def create_dataset():
    """Construct the dataset object and keep downloads inside data/."""
    configure_data_path()
    ensure_dirs()
    dataset = load_dataset_class()(artifact_handling="annotate")
    return dataset
```

**Amacı:** İndirmeyi `data/` içinde tutmak ve artefaktları silmeden not etmek.

**Satır satır açıklama:** Import fonksiyonun içindedir. Modül import edilir edilmez MOABB yüklenmez. `configure_data_path` IPv4 tercihi ve ortam değişkenlerini kurar. `ensure_dirs` `data`, `figures`, `results`, `notebooks` klasörlerini `exist_ok=True` ile açar. Var olan dosyayı silmez. `artifact_handling="annotate"` seçimi, reddetmeyen not üretir. Varsayılan `"ignore"` not üretmez. `"annotate_bad"` ve `"reject"` ise `BAD_artifact` yazar. Proje bu ikisini seçmez.

**Girdi:** Yok.

**Çıktı:** `BNCI2014_001` örneği.

**Veri tipi:** MOABB veri seti nesnesi.

**Alternatif:** `"ignore"` seçilseydi CSV’deki MATLAB bayrağı durur, MNE notu durmazdı. Proje her ikisini de görmek istediği için `"annotate"` seçilmiştir. Not, denemeyi veriden düşürmez.

**Olası hata:** `"annotate"` sözcüğü, “artefaktlar eğitimden çıkarıldı” diye okunabilir. Çıkarılmaz. 10. bölüm bunu MNE’nin `reject_by_annotation` kuralıyla birlikte gösterir.

**Projedeki önemi:** Sonraki epok aşaması bu nesneyi yeniden kurarsa aynı artefakt politikasını kullanmalıdır. Şu an epok yoktur.

## 5.11 Oturum harfi ve indirme

**Dosya ve satır numaraları:** `src/data_loading.py`, satır 74-103.

**Kaynak kod:**

```python
def session_letter_from_path(path: Path) -> str:
    stem = path.stem.upper()
    if stem.endswith("T"):
        return SESSION_TRAIN
    if stem.endswith("E"):
        return SESSION_EVAL
    return "unknown"


def download_all_subjects(dataset) -> dict[int, list[Path]]:
    data_root = configure_data_path()
    files_by_subject: dict[int, list[Path]] = {}
    for subject in list(dataset.subject_list):
        raw_paths = dataset.data_path(
            subject,
            path=str(data_root),
            update_path=False,
            verbose=True,
        )
        files = sorted(
            (Path(p) for p in raw_paths),
            key=lambda p: (session_letter_from_path(p) != "T", p.name),
        )
        files_by_subject[int(subject)] = files
    return files_by_subject
```

**Amacı:** Dosya adındaki son harfi oturum yapmak ve dokuz kişiyi indirmek veya önbellekten bulmak.

**Satır satır açıklama:**

- `path.stem` uzantısız addır. `A01T.mat` için `A01T` dir. `upper()` harfi büyütür.
- `T` ise `SESSION_TRAIN` (`"T"`), `E` ise `SESSION_EVAL` (`"E"`). İkisi de değilse `"unknown"`. Bilinmeyen harf, doğrulama tablosunda `has_T` ve `has_E` değerlerini yanlış bırakır ve betik exception ile durur.
- `data_path` imzası `only_filenames=True` ile `_load_data_001_2014` çağırır. Yani bu fonksiyonda sinyal belleğe yüklenmez. Yalnızca yol gelir.
- Sıralama anahtarı `(harf T değil, ad)` şeklindedir. `False`, `True`’dan önce sıralanır. T dosyası E’den önce gelir. Aynı harfte ada göre sıralanır. Her kişide zaten iki dosya vardır.
- Döngü `dataset.subject_list` üzerindedir. Proje listesi `SUBJECTS` ile ayrıca karşılaştırılır. İkisi de 1..9 ise fark yoktur.

**Girdi:** Veri seti nesnesi. Ağ, yalnızca dosya eksikse.

**Çıktı:** `dict[int, list[Path]]`. Her liste iki yol içerir.

**Veri tipi:** `Path`.

**Alternatif:** `glob("A*.mat")` ile klasörü taramak. MOABB çağrısı, URL ve önbellek kuralını tek yerde tutar. Glob, yanlışlıkla NEMAR kopyasını da bulabilirdi. Kod NEMAR klasörünü taramaz.

**Olası hata:** Başka bir dosya `A01T_backup.mat` gibi bir adla aynı klasöre düşerse bu fonksiyon onu listelemez. Yalnızca `data_path` ne döndürürse onu alır. Bu, yedek dosyanın kazara okunmasını engeller.

**Projedeki önemi:** 3.2’nin proje tarafındaki karşılığı bu fonksiyondur.

## 5.12 Doğrulama tablosu

**Dosya ve satır numaraları:** `src/data_loading.py`, satır 106-122.

**Kaynak kod:**

```python
def verify_subjects_and_sessions(files_by_subject: dict[int, list[Path]]) -> pd.DataFrame:
    rows = []
    for subject in SUBJECTS:
        files = files_by_subject.get(subject, [])
        letters = [session_letter_from_path(p) for p in files]
        rows.append(
            {
                "subject": subject,
                "n_files": len(files),
                "sessions": ",".join(letters),
                "has_T": SESSION_TRAIN in letters,
                "has_E": SESSION_EVAL in letters,
                "files": ";".join(str(p) for p in files),
            }
        )
    return pd.DataFrame(rows)
```

**Amacı:** 1’den 9’a kadar her numara için iki oturumun varlığını tek tabloda göstermek. Sözlükte olmayan numara, `get` sayesinde boş liste olur. O satırda `has_T` ve `has_E` yanlış olur.

**Girdi:** İndirme sözlüğü.

**Çıktı:** 9 satırlık `DataFrame`. Bu tablo CSV’ye yazılmaz. Yalnızca ekrana basılır.

**Veri tipi:** Sütunlar `int`, `str` ve `bool`.

**Alternatif:** Assertion ile yalnızca çökmek. Tablo, hangi kişinin eksik olduğunu gösterir. Exception da zaten çökertir. İkisi birlikte kullanılır.

**Olası hata:** Dosya yolu uzun olduğu için ekran satırı taşabilir. Mantık hatası değildir.

**Projedeki önemi:** “18 dosya var” iddiasının kod karşılığıdır. İçerik iddiası değildir.

## 5.13 MATLAB alanlarını okuyan yardımcılar

**Dosya ve satır numaraları:** `src/data_loading.py`, satır 125-169.

**Kaynak kod:**

```python
def _field(obj, name: str):
    if isinstance(obj, dict):
        return obj[name]
    return getattr(obj, name)


def _as_string_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    array = np.atleast_1d(np.array(value, dtype=object))
    names = []
    for item in array.ravel():
        if isinstance(item, bytes):
            names.append(item.decode("utf-8", errors="replace"))
        else:
            names.append(str(item).strip())
    return names


def _as_1d_int(value) -> np.ndarray:
    if value is None:
        return np.array([], dtype=int)
    array = np.asarray(value).astype(float).ravel()
    if array.size == 0:
        return np.array([], dtype=int)
    return np.rint(array).astype(int)


def load_session_mat(path: Path) -> list:
    mat = loadmat(path, struct_as_record=False, squeeze_me=True)
    if "data" not in mat:
        raise KeyError(f"{path.name} has no 'data' field. Keys: {sorted(mat)}")
    runs = mat["data"]
    if isinstance(runs, np.ndarray):
        return list(runs.ravel())
    return list(np.atleast_1d(runs))
```

**Amacı:** SciPy’nin MATLAB okuyucusunun döndürdüğü yapıyı sade Python listelerine çevirmek. MOABB de aynı iki parametreyi kullanır: `struct_as_record=False`, `squeeze_me=True`. Aynı okuyucu, “bizim sayımımız ile MOABB’nin sayımı farklı bir çözümleyiciden mi geldi” sorusunu kapatır.

**Satır satır açıklama:**

- `struct_as_record=False`, MATLAB struct’ını alanları niteliğe dönüşmüş bir nesne yapar. `run.X` yazılabilir. `True` olsaydı `run['X']` gerekirdi. `_field` ikisini de kabul eder.
- `squeeze_me=True`, tek elemanlı boyutları atar. `fs` bu yüzden 0 boyutlu bir tamsayı gibi durur. Katılımcı 1’de `fs` tipi `numpy.int64` ve değer 250’dir.
- `_as_string_list`, sınıf adlarını metne çevirir. Dosyada görülen adlar düz `str` dir: `left hand`. Bayt dalı bu dosyada çalışmadı. Yine de durur, çünkü başka bir MATLAB sürümü karakteri `bytes` olarak verebilir.
- `_as_1d_int`, sayıyı önce float yapar, `rint` ile en yakın tamsayıya yuvarlar, sonra int’e çevirir. `y` zaten `uint8` dir. Yuvarlama, 1.0 gibi bir float gelirse 1 yapar. 1.6 gelirse 2 yapar. Bu dosyada `y` değerleri tam 1, 2, 3, 4’tür. Yuvarlama onları değiştirmez.
- `load_session_mat`, `data` alanını 9 elemanlı liste yapar. Katılımcı 1’de `mat` anahtarları, SciPy’nin eklediği `__header__` benzeri alanlar dışında yalnızca `data` dır.

**Girdi:** `.mat` dosya yolu.

**Çıktı:** Uzunluğu 9 olan bir liste. Elemanlar MATLAB struct nesneleridir.

**Veri tipi:** `run.X` `numpy.ndarray`, `float64`. `run.y` denemeli run’da `uint8` ve şekil `(48,)`. `run.trial` `int32`. `run.artifacts` `uint8`. `run.classes` nesne dizisi, 4 metin.

**Alternatif:** `pymatreader` veya MATLAB engine. SciPy seçildi çünkü MOABB’nin kendisi `scipy.io.loadmat` kullanır. İki okuyucu arasındaki fark bu aşamada aradan çıkar.

**Olası hata:** `rint` beklenmedik bir 1.5 değerini 2’ye çeker ve etiketi sessizce değiştirir. Bu dosyada böyle bir değer görülmedi. `errors="replace"` bozuk bir baytı `�` yapar ve sınıf adı eşleşmez. O zaman GDF sayacı artmaz. Katılımcı 1’de adlar temiz ASCII’dir.

**Projedeki önemi:** “Dosyada ne var” sorusunun okuyucusudur. MOABB dönüşümünden önce gelir.

## 5.14 `inspect_mat_runs`

**Dosya ve satır numaraları:** `src/data_loading.py`, satır 172-227.

**Kaynak kod:** Fonksiyonun tamamı bu satırlardadır. Çekirdek hesabı şudur:

```python
runs = load_session_mat(path)
rows = []
for index, run in enumerate(runs, start=1):
    x = np.asarray(_field(run, "X"))
    trial = _as_1d_int(_field(run, "trial")) if hasattr(run, "trial") or (
        isinstance(run, dict) and "trial" in run
    ) else np.array([], dtype=int)
    y = _as_1d_int(_field(run, "y")) if hasattr(run, "y") or (
        isinstance(run, dict) and "y" in run
    ) else np.array([], dtype=int)
    classes = _as_string_list(_field(run, "classes")) if hasattr(run, "classes") or (
        isinstance(run, dict) and "classes" in run
    ) else []
    artifacts = _as_1d_int(_field(run, "artifacts")) if hasattr(run, "artifacts") or (
        isinstance(run, dict) and "artifacts" in run
    ) else np.array([], dtype=int)
    sfreq = float(np.asarray(_field(run, "fs")).ravel()[0])

    label_counts = {name: 0 for name in classes}
    for code in y:
        if 1 <= int(code) <= len(classes):
            label_counts[classes[int(code) - 1]] += 1
    gdf_counts = {code: 0 for code in ("769", "770", "771", "772")}
    for name, count in label_counts.items():
        gdf = GDF_CODE_BY_LABEL.get(name.lower(), None)
        if gdf is not None:
            gdf_counts[gdf] += int(count)
    n_rejected = int(np.count_nonzero(artifacts)) if artifacts.size else 0
    rows.append({ ... })
```

**Amacı:** Her run için örnek sayısını, kanal sayısını, sınıf dağılımını ve artefakt sayısını çıkarmak. GDF kodunu ancak sınıf adı bilinen listedeyse doldurmak.

**Satır satır açıklama:**

- `enumerate(..., start=1)` run numarasını 1’den başlatır. MATLAB hücresinin sırasıdır. MOABB’nin `'0'` anahtarı değildir.
- `X` olduğu gibi alınır. Satır sayısı örnek, sütun sayısı kanaldır. Bu yön, katılımcı 1’de `shape[0] > shape[1]` olduğu için açıktır (96 735 > 25). Kod yönü ayrıca sınamaz. Sütun sayısını `shape[1]` kabul eder.
- `y` döngüsü 1 tabanlıdır. Kod 1, `classes[0]` olur. Aralık dışındaki bir kod sayılmaz. Katılımcı 1’de kodlar 1..4 ve sınıf sayısı 4’tür. Aralık dışı kod yoktur.
- `GDF_CODE_BY_LABEL`, küçük harfe çevrilmiş ada bakar. `"left hand"` ve `"left_hand"` ikisi de 769’a gider. Dosyada görülen metin `"left hand"` dir. Alt çizgili anahtar bu dosyada kullanılmaz. `"foot"` anahtarı da 771’e bağlıdır. Dosyadaki metin `"feet"` dir. `"foot"` dalı bu dosyada çalışmaz.
- Eşleşmeyen bir sınıf adı, `label_counts` içinde durur fakat dört GDF sayacına eklenmez. Sessizce kaybolabilir. Katılımcı 1’de dört adın dördü de eşleşir. Her imgeleme run’ında sayılar 12, 12, 12, 12’dir. Toplam 48, `y` uzunluğuna eşittir. Kayıp yoktur.
- `count_nonzero`, 0 dışındaki her bayrağı reddedilmiş sayar. Görülen değerler yalnızca 0 ve 1’dir. 2 diye bir kod olsaydı o da reddedilmiş sayılırdı. Dosyada 2 yoktur.
- `has_trials`, `trial` ve `y` ikisi de boş değilse doğrudur.

**Girdi:** Bir oturum `.mat` dosyası.

**Çıktı:** 9 sözlük.

**Veri tipi:** `n_samples` `int`, `sfreq_hz` `float`, `label_counts` `dict[str, int]`.

**Alternatif:** `numpy.unique(y, return_counts=True)` sınıf sayısını verirdi. Mevcut döngü, sayıyı sınıf adına bağlar. `unique` yalnızca 1, 2, 3, 4 döndürür. Ad bağını ayrıca kurmak gerekir. Mevcut yol adı korur.

**Olası hata:** Kanal adı dosyada yoktur. Bu fonksiyon kanal adı üretmez. Sınıf sırası dosyadan gelir. GDF eşlemesi ada bakar, konuma bakmaz. Bu, sıranın değişmesi halinde bile ad doğruysa kodun doğru kalmasını sağlar. Ad yanlış yazılırsa kod 0 kalır. Aralık dışı `y` sessizce atlanır. Böyle bir `y` katılımcı 1’de yoktur.

**Projedeki önemi:** CSV’deki sınıf ve artefakt sayılarının hesabı budur.

## 5.15 `_channel_groups`

**Dosya ve satır numaraları:** `src/data_loading.py`, satır 230-246.

**Kaynak kod:**

```python
def _channel_groups(raw) -> dict:
    eog_names = [name for name in raw.ch_names if "EOG" in name.upper()]
    if eog_names:
        raw.set_channel_types({name: "eog" for name in eog_names}, verbose="error")
    types = raw.get_channel_types()
    grouped = {"eeg": [], "eog": [], "stim": [], "other": []}
    for name, ctype in zip(raw.ch_names, types):
        grouped.get(ctype, grouped["other"]).append(name)
    return {
        "names": list(raw.ch_names),
        "types": list(types),
        "eeg": grouped["eeg"],
        "eog": grouped["eog"],
        "stim": grouped["stim"],
        "sfreq": float(raw.info["sfreq"]),
    }
```

**Amacı:** Adında `EOG` geçen kanalın türünü `eog` yapmak ve kanalları türe göre ayırmak.

**Satır satır açıklama:** MOABB 1.7.2, `_load_data_001_2014` içinde türleri zaten `["eeg"] * 22 + ["eog"] * 3` olarak kurar. Bu rapor sırasında, proje fonksiyonu çağrılmadan okunan `Raw` türleri de `eog`, `eog`, `eog` ve sonda `stim` idi. Proje fonksiyonu aynı atamayı bir kez daha yapar. Mevcut sürümde sonuç değişmez. İleride MOABB EOG’u `eeg` bırakırsa bu satır onu düzeltir. Koşul adın içinde `EOG` geçmesidir. `EOG1` yakalanır. `STI` yakalanmaz ve `stim` olarak kalır.

`set_channel_types` nesneyi yerinde değiştirir. `verbose="error"` bu çağrının bilgi satırlarını bastırır.

**Girdi:** Bir `Raw`.

**Çıktı:** Ad, tür ve grup listeleri. `sfreq` 250.0.

**Veri tipi:** `dict`. Listeler `list[str]`.

**Alternatif:** Türü hiç değiştirmeden MOABB’ye güvenmek. Savunmacı atama, bu sürümde fazladan bir çağrıdır ve sonucu bozmaz. Bağımsız bir montaj dosyasından tür okumak daha güçlü olurdu. Böyle bir dosya kullanılmıyor.

**Olası hata:** Adı `EOG` içeren ama aslında EEG olan bir kanal olsaydı yanlış türe çekilirdi. Bu sette böyle bir ad yoktur. Tür ataması konumdan değil addan yapılır. MOABB adları yanlış sırada verdiyse, bu fonksiyon o sırayı düzeltmez. Yalnızca EOG adlı kanalların türünü değiştirir.

**Projedeki önemi:** CSV’deki `channel_types` sütunundaki `eog` ve `stim` bu fonksiyondan gelir. Sütun, MATLAB’ın 25 sütununa `STI` eklendikten sonraki 26 türdür.

## 5.16 `moabb_session_report`

**Dosya ve satır numaraları:** `src/data_loading.py`, satır 249-302.

**Kaynak kod:** Fonksiyonun olay okuyan kısmı:

```python
import mne

data = dataset.get_data(subjects=[subject])
if subject in data:
    subject_data = data[subject]
elif str(subject) in data:
    subject_data = data[str(subject)]
else:
    raise KeyError(...)
report = {"subject": subject, "sessions": {}}
for session_key, runs in subject_data.items():
    letter = SESSION_KEY_TO_LETTER.get(str(session_key), str(session_key))
    run_reports = []
    items = runs.items() if hasattr(runs, "items") else enumerate(runs)
    for run_name, raw in items:
        channels = _channel_groups(raw)
        try:
            events = mne.find_events(raw, stim_channel="STI", verbose="error")
        except ValueError as exc:
            events = np.empty((0, 3))
            channels["stim_error"] = str(exc)
        event_codes = sorted(set(int(code) for code in events[:, 2])) if len(events) else []
        descriptions = [str(d) for d in raw.annotations.description]
        run_reports.append({ ... })
```

**Amacı:** Bir katılımcıyı MOABB’den yükleyip oturum, run, kanal, uyaran kodu ve not adı çıkarmak.

**Satır satır açıklama:**

- `get_data(subjects=[1])` yalnızca kişiyi 1 yükler. Dönüş, kişi → oturum → run → `Raw` şeklindedir.
- Anahtar bazen tamsayı bazen metin olabildiği için iki `in` kontrolü vardır. Bu sürümde kişi anahtarı tamsayı 1 olarak kullanılabilir. Kod her iki hali de kabul eder. Bu rapor `get_data` dönüş anahtarının tipini ayrıca basmadı. Aynı işi yapan `_load_data_001_2014` oturum anahtarlarını `0train` ve `1test` olarak verdi.
- `SESSION_KEY_TO_LETTER` bu anahtarları `T` ve `E` yapar. Bilinmeyen anahtar olduğu gibi bırakılır.
- `runs` bir sözlükse `.items()` kullanılır. MOABB 1.7.2 sözlük döndürür. Anahtarlar `'0'` … `'5'` dir.
- `find_events` yalnızca `STI` kanalına bakar. `verbose="error"` bilgi satırını bastırır.
- `ValueError` yakalanırsa olay sayısı 0 yazılır ve hata metni saklanır. Başka exception türleri yakalanmaz.
- Not adları, içinde `artifact` geçenler sayılır. Büyük-küçük harf duyarsızdır. `bnci_artifact` sayılır. Sınıf notu olmadığı için bu sayı, artefakt notu sayısıdır.
- Fonksiyon `mne.events_from_annotations` çağırmaz.

**`find_events` nasıl çalışır:** Ham kayıttaki uyaran kanalında değerin yükseldiği örnekleri arar. Varsayılan `output="onset"` yükseliş anını verir. Varsayılan `consecutive="increasing"` ardışık kodlardan yalnızca artanı ayrıca olay sayar. Dönüş şekli `(olay sayısı, 3)` olan bir tamsayı dizidir. Sütunlar: örnek indeksi, önceki değer, yeni kod. `shortest_event=2` varsayılanı, ardışık iki olayın örnek farkı 2’den küçükse `ValueError` yükseltir. Bu, darbenin genişliği değil, iki olayın birbirine yapışık olmasıdır. Denemeler yaklaşık 8 saniye arayla durduğu için bu kontrol katılımcı 1’in ilk imgeleme run’ında tetiklenmedi. 48 olay ve kodlar 1, 2, 3, 4 okundu.

MOABB uyaranı tek bir örneğe yazar: `trigger[run.trial - 1, 0] = run.y`. Darbe genişliği 1 örnektir. `find_events` bunu, komşu olay 2 örnekten uzak olduğu sürece kabul eder. Burada uzaktır.

**Girdi:** Veri seti ve katılımcı numarası. Varsayılan katılımcı 1’dir. Betik de 1 geçirir.

**Çıktı:** İçi listelerle dolu bir sözlük. CSV’ye bu sözlüğün olay sayıları yazılmaz.

**Veri tipi:** `events` `ndarray`, şekil `(48, 3)` ilk imgeleme run’ında. `event_codes` `list[int]`.

**Alternatif:** Notlardan olay üretmek (`events_from_annotations`). Bu `Raw` üzerinde notlar yalnızca `bnci_artifact` olduğu için o fonksiyon sınıf kodu üretmez. Sınıf kodu `STI` üzerindedir. İki yöntem bu veri setinde aynı listeyi vermez. 9. bölüm farkı açar.

**Olası hata:** `find_events` başarısız olursa CSV yine yazılır. Olay sayısı yalnızca ekrandadır. Kalıcı tabloda “48 olay bulundu” sütunu yoktur. Ekran dökümü kaybolursa bu sayı CSV’den geri okunamaz. MATLAB `y` uzunluğu CSV’de durur. Kişi 1’de ikisi de 48’dir. Bu eşitlik kod tarafından bir sütunda karşılaştırılmaz.

**Projedeki önemi:** STI kodlarının 1..4 olduğunu ve notların sınıf adı olmadığını gösteren fonksiyondur.

## 5.17 `build_summary_table` ve `save_subject_summary`

**Dosya ve satır numaraları:** `src/data_loading.py`, satır 305-356.

**Amacı:** Her run için bir satır kurmak ve `results/subject1_summary.csv` dosyasına yazmak.

**Satır satır açıklama:** Kanal listesi, fonksiyona gelen `channel_info` içinden bütün satırlara kopyalanır. Run’ın kendi `X` genişliği `n_channels_in_file` sütununa 25 olarak yazılır. İki sütun yan yana durur: biri 25, diğeri 26 addan oluşan `channel_names`. Bu kasıtlı bir birleşimdir ve okurken ayırt edilmelidir. `gdf_code_meaning` her satırda aynı JSON metnidir. `dataset` her satırda `BNCI2014_001` dir.

`to_csv(out, index=False)` satır numarasını dosyaya koymaz. Ayırıcı virgüldür. Listeler, noktalı virgülle birleştirilmiş tek hücre olur.

**Girdi:** Katılımcı, oturum harfi, yol, 9 run sözlüğü, kanal sözlüğü.

**Çıktı:** `DataFrame` ve yazılan dosyanın yolu.

**Veri tipi:** 9 satırlık tablo, sonra birleşince 18 satır.

**Alternatif:** Parquet veya JSON. CSV, danışmana ve hesap tablosuna taşınabildiği için seçilmiştir. Kanal listesi tek hücrede olduğu için CSV’yi tekrar okuyunca listeyi `;` ile bölmek gerekir.

**Olası hata:** Kanal adı virgül içerseydi CSV bozulurdu. Bu adlar virgül içermez. `to_csv` tırnaklamayı kendisi yapar. `gdf_code_meaning` içindeki çift tırnak, dosyada `""` olarak kaçar. Bu, standart CSV’dir.

**Projedeki önemi:** 11. bölümün konusu olan çıktıdır.

## 5.18 `config.py` yolları, tohum ve IPv4

**Dosya ve satır numaraları:** `src/config.py`, satır 16-95.

**Amacı:** Yolları ve protokol sabitlerini tek yerde tutmak. İndirmeyi proje klasörüne kilitlemek. Bu makinede IPv6 üzerinden giden indirmelerin çok yavaş olduğu gerekçesiyle, adres çözümlemesini IPv4’e çekmek.

**Satır satır açıklama:**

- `PROJECT_ROOT = Path(__file__).resolve().parents[1]`. `config.py` `src/` içindedir. Bir üst klasör köktür.
- `DATA_DIR`, `FIGURES_DIR`, `RESULTS_DIR`, `NOTEBOOKS_DIR` bu kökün altındadır.
- `RANDOM_SEED = 42`, `DATASET_NAME = "BNCI2014_001"`, `SUBJECTS = list(range(1, 10))`.
- `SESSION_TRAIN = "T"`, `SESSION_EVAL = "E"`. Yorum, T’nin eğitim ve model seçimi, E’nin yalnızca değerlendirme olduğunu söyler. Bu kuralı zorlayan bir eğitim kodu henüz yoktur. Sabit, niyeti kayıt altına alır.
- `ensure_dirs` dört klasörü oluşturur. İçindeki dosyaları silmez.
- `prefer_ipv4`, `socket.getaddrinfo` fonksiyonunu değiştirir. Aile belirtilmemişse `AF_INET` zorlar. Aynı süreçte bir kez uygulanır. Bayrak, fonksiyon nesnesinin üzerine yazılır. Yalnızca IPv6 adresi olan bir sunucu bu süreçten çözülmez. Yorum, BNCI dosyalarının IPv4 ile geldiğini söyler. Bu rapor indirmeyi yeniden yapmadığı için o cümleyi yeniden ölçmedi.
- `configure_data_path` kullanıcı MNE yapılandırma dosyasına yazmaz. Ortam değişkeni süreç bitince kaybolur.

**Girdi:** Yok.

**Çıktı:** Yollar ve ortam değişkenleri.

**Veri tipi:** `Path`, `int`, `str`, `list[int]`.

**Alternatif:** IPv4 zorlaması yapılmayabilir. README, bu makinede IPv6 yolunun yaklaşık bin kat yavaş olduğunu ve indirmeyi asılı gösterdiğini yazar. Bu ölçüm bu rapor sırasında tekrarlanmadı. Kod, gerekçeyi yorum olarak taşır. Değişiklik sistem ağ ayarına yazılmaz.

**Olası hata:** `getaddrinfo` yaması, aynı süreçteki başka bir kütüphanenin IPv6 bağlantısını da keser. İnceleme betiği başka bir ağa gitmezse fark edilmez. Yama geri alınmaz. Süreç kapanınca biter.

**Projedeki önemi:** Verinin nereye ineceği ve E oturumunun ileride eğitimde kullanılmaması gerektiği burada yazılıdır.

## Bu bölümde aranıp kodda bulunmayan işlemler

Aşağıdakiler 3.3 kodunda yoktur:

- `mne.events_from_annotations` çağrısı
- `mne.Epochs` veya epok dosyası
- Grafik
- Süzgeç (`filter`)
- Artefaktlı denemenin diziden silinmesi
- Sınıf bazında artefakt sayısı
- Katılımcı 2-9 için içerik döngüsü
- Rastgele bir dizi seçimi, karıştırma veya eğitim/test bölmesi. Tohum çağrılır, tüketilmez.
- GDF dosyasının okunması

---

# 6. Veri yapılarının incelenmesi

Bu bölümdeki sayılar, `A01T.mat` ve `A01E.mat` dosyalarının bu rapor sırasında `scipy.io.loadmat` ile okunmasından ve aynı eğitim dosyasının MOABB `_load_data_001_2014(..., artifact_handling="annotate")` ile bellekte `Raw` yapılmasına dayanır. Dosya yazılmadı.

## MATLAB alanları

Katılımcı 1, run nesnesinin alanları: `X`, `age`, `artifacts`, `classes`, `fs`, `gender`, `trial`, `y`.

Başka alan görülmedi. Kanal adı, birim, elektrot konumu ve GDF olay kodu bu struct’ta yoktur.

| Alan | Run 4, A01T | Anlamı, bu dosyada gözlenen |
| --- | --- | --- |
| `X` | `float64`, şekil `(96735, 25)` | Sürekli sinyal. Satır zaman, sütun kanal |
| `trial` | `int32`, şekil `(48,)`, ilk değer 251 | MOABB’nin uyaran yazdığı 1 tabanlı örnek indeksi |
| `y` | `uint8`, `(48,)`, değerler 1..4 | `classes` içine 1 tabanlı indeks |
| `classes` | 4 metin | `left hand`, `right hand`, `feet`, `tongue` |
| `artifacts` | `uint8`, `(48,)`, değerler 0 ve 1 | 1 olan deneme yarışma kaydında reddedilmiş sayılır |
| `fs` | `int64`, 250 | Örnekleme frekansı, Hz |
| `age` | `int64`, 22 | Katılımcı yaşı. Kamuya açık veri setinin alanıdır |
| `gender` | metin, `female` | Katılımcı cinsiyeti. Aynı nitelikte bir alandır |

Run 1-3’te `X` doludur. `trial`, `y` ve `artifacts` uzunluğu 0’dır. CSV, bu run’larda da `classes` metninin durduğunu gösterir (`left hand;right hand;feet;tongue`). Deneme olmadığı için sayılar 0’dır.

Yaş ve cinsiyet, MOABB’nin `_extract_common_demographics` fonksiyonuyla `Raw.info["subject_info"]` içine kopyalanır. Proje CSV’sine yazılmaz. Model girdisi değildir.

## `X` matrisinin yönü

Katılımcı 1, run 4:

- Satır: zaman. 96 735 örnek. 96 735 / 250 = 386.94 saniye.
- Sütun: kanal. 25 sütun. İlk 22’si MOABB’nin verdiği EEG adlarıyla, son 3’ü `EOG1`, `EOG2`, `EOG3` ile eşlenir. Bu eşleme dosyadaki bir ad listesinden okunmaz. MOABB kaynak kodundaki sabit listedir (`bnci_2014.py`, kanal listesi).

Run 4’te bütün matrisin en küçük değeri −311.03515625, en büyük değeri 289.0625, standart sapması yaklaşık 12.58’dir. İlk sütunun standart sapması 13.58’dir. Bu büyüklük, volt cinsinden EEG’ye uymaz. Volt cinsinden EEG mikrovotun milyonda biridir ve standart sapma 1e-5 mertebesinde olurdu. Sayılar mikrovot (µV) mertebesindedir. Dosyada birim yazan bir alan yoktur. Birim sonucu, büyüklük ile MOABB’nin varsayımının uyuşmasıdır. Ayrı bir birim başlığından okunmamıştır.

## MOABB’nin iç içe sözlüğü

`_load_data_001_2014` dönüşü:

```text
{
  "0train": {"0": Raw, "1": Raw, "2": Raw, "3": Raw, "4": Raw, "5": Raw},
  "1test":  {"0": Raw, "1": Raw, "2": Raw, "3": Raw, "4": Raw, "5": Raw}
}
```

`get_data` bunu bir kişi anahtarının altına koyar. Proje kodu kişi anahtarını hem `1` hem `"1"` olarak arar.

Run 1-3 bu sözlükte yoktur. `_convert_run`, `len(run.trial) == 0` ise `None` döner ve `_convert_mi` o run’ı listeye eklemez. Kaynak kodda buna “baseline runs” denir ve bir `FIXME` yorumu vardır: olaysız run’ların adlandırılması tamamlanmamıştır.

## `Raw` nesnesi

Tür: `mne.io.RawArray`. Bellekte üretilir. Ayrı bir `.fif` dosyasına yazılmaz.

İlk eğitim imgeleme run’ı:

- `ch_names` uzunluğu 26
- `get_data().shape` = `(26, 96735)`
- `dtype` = `float64`
- `info["sfreq"]` = 250.0

MNE, veriyi kanal × zaman tutar. MATLAB satır × sütun olarak zaman × kanal tutar. MOABB, `RawArray` kurmadan önce diziyi devirir: `data=eeg_data.T`. Devirden önce STI sütunu da eklenir. Bu yüzden MNE şekli `(26, örnek)` olur.

## `Raw.info`

Bu yüklemede kullanılan alanlar:

- `sfreq`: 250.0
- kanal adları ve türleri
- `line_freq`: MOABB 50.0 yazar. Avrupa şebeke frekansı diye yorumlanır. Proje bunu ölçmez.
- `subject_info`: yaş ve cinsiyetten kurulur
- `meas_date`: MOABB, veri seti yılına göre bir tarih koyar. İlk artefakt notunun `orig_time` değeri `2008-01-01 00:00 UTC` olarak görüldü. Bu, kaydın gerçek saatini ölçen bir saat değildir. BIDS uyumu için konan bir yer tutucudur. “Kayıt 1 Ocak 2008’de alındı” diye okunmaz.

## `Raw.annotations`

İlk imgeleme run’ında 2 not vardır. Açıklama kümesi `['bnci_artifact']` dir. Sürelerin kümesi `[4.0]` dir. İlk not:

- onset 171.072 saniye
- duration 4.0 saniye
- description `bnci_artifact`
- extras: `trial` 22, `sample` 42269, `artifact` 1

Hesap doğrulaması: `(42269 - 1) / 250 + 2 = 171.072`. MOABB’nin formülüyle aynıdır. Not, denemenin MAT indeksinden 2 saniye sonra başlar ve 4 saniye sürer. Bu, `artifact_interval=(2, 6)` ile uyumludur. Not, bütün kaydı kaplamaz. Yalnızca bayrağı 1 olan denemelere konur. Bu run’da bayrak sayısı da 2’dir.

## NumPy olarak EEG

`raw.get_data()` 26 × 96 735 döndürür. İlk kanalın standart sapması 1.358e-5 volttur. 1e6 ile çarpılınca 13.58 µV olur. Bu, MATLAB ilk sütununun standart sapmasıyla aynıdır. Ölçek çarpanı 1e-6, yani MOABB `convert_units(..., from_unit="uV", to_unit="V")` fonksiyonundaki sabittir.

Dizinin genel en büyük değeri 4.0 çıktı. Bu, EEG voltajı değildir. STI kanalındaki sınıf kodudur. `convert_units` yalnızca MATLAB’dan gelen 25 sütuna uygulanır. STI sonra eklenir ve 1, 2, 3, 4 olarak kalır. Bir grafikte `data.max()` çağrısı, EEG’nin 4 volt olduğunu sanmaya yol açar. 3.4’te eksen limiti STI hariç kurulmalıdır.

## Birim dönüşümü yapıldı mı

MOABB yapar: 25 sütunu 1e-6 ile çarpar. Proje kodu ikinci bir birim dönüşümü yapmaz. Dönüşümün gerekçesi dosyadaki bir birim etiketinden okunmaz. MOABB fonksiyonunun varsayılanı `"uV"` dir. Gözlenen sayı büyüklüğü bu varsayımla uyumludur. Yarışma metni, EEG yükselteç duyarlılığından söz eder. MOABB sınıf docstring’i 100 µV yazar. Tangermann 2012 metninin EOG paragrafı, EOG yükselteci için 1 mV duyarlılığından söz eder. Duyarlılık, depolanan sayının birimiyle aynı cümle değildir. Bu rapor, “dosya mikrovot diye etiketlenmiş” demez. “Sayılar mikrovot mertebesindedir ve MOABB onları volt yapmak için 1e-6 ile çarpar” der.

## MATLAB ve MNE boyutlarının farklı sırası

| | MATLAB `X` | MNE `get_data()` |
| --- | --- | --- |
| Eksen 0 | zaman, 96 735 | kanal, 26 |
| Eksen 1 | kanal, 25 | zaman, 96 735 |
| STI | yok | son kanal |
| Birim | ham sayı, µV mertebesi | 25 kanal volt, STI kod |

Bir matrisi diğerine benzetmek için devrik (transpose) yetmez. Önce STI’yi ayırmak veya eklemek ve birimi bilmek gerekir.

---

# 7. İlk katılımcının deneysel kayıtları

## Dosyalar ve MOABB anahtarları

| Dosya | Proje harfi | MOABB anahtarı | Dosyadaki run | MOABB’nin yüklediği run |
| --- | --- | --- | --- | --- |
| A01T.mat | T | `0train` | 9 | 6, anahtar `'0'`…`'5'` |
| A01E.mat | E | `1test` | 9 | 6, anahtar `'0'`…`'5'` |

Eşleme, katılımcı 1’de run 1-3’ün `trial` uzunluğu 0 olduğu için kurulur. MOABB kalanları sırayla adlandırır. Dolayısıyla:

| MATLAB run | MOABB run adı | İçerik, kişi 1 |
| --- | --- | --- |
| 1 | yüklenmez | deneme yok |
| 2 | yüklenmez | deneme yok |
| 3 | yüklenmez | deneme yok |
| 4 | `'0'` | 48 deneme |
| 5 | `'1'` | 48 deneme |
| 6 | `'2'` | 48 deneme |
| 7 | `'3'` | 48 deneme |
| 8 | `'4'` | 48 deneme |
| 9 | `'5'` | 48 deneme |

Bu tablo kişi 2-9 için tekrar okunmadı. MOABB kodu “trial uzunluğu 0 olan her run’ı at” der. Atılanların her zaman ilk üç olduğu, yalnızca kişi 1’de görüldü.

## İlk üç run neden etiketsiz

Kodun gözlemi: `trial`, `y` ve `artifacts` uzunluğu 0. `X` dolu. Örnekleme 250 Hz. Sınıf adı alanı CSV’ye göre duruyor, sayılar 0.

Yarışma belgesinin cümlesi, kodun gözleminden ayrıdır. Tangermann 2012 ve `desc_2a.pdf` şunu söyler: her oturumun başında EOG etkisini tahmin etmek için yaklaşık 5 dakika kayıt alınır. Bu kayıt üç bloğa ayrılır: yaklaşık 2 dakika gözler açık, 1 dakika gözler kapalı, 1 dakika göz hareketi. Ardından 6 imgeleme run’ı gelir. `A04T` için EOG bloğunun daha kısa olduğu ve yalnızca göz hareketi içerdiği ayrıca yazılır.

Gözlenen süreler, “tam 120, 60 ve 60 saniye” değildir.

| Oturum | Run | Örnek | Süre (s) = örnek / 250 | Deneme |
| --- | --- | --- | --- | --- |
| T | 1 | 29 683 | 118.732 | 0 |
| T | 2 | 20 172 | 80.688 | 0 |
| T | 3 | 41 463 | 165.852 | 0 |
| E | 1 | 34 291 | 137.164 | 0 |
| E | 2 | 34 459 | 137.836 | 0 |
| E | 3 | 37 040 | 148.160 | 0 |

T oturumunun ilk run’ı 2 dakikaya yakındır. İkinci ve üçüncü run, 60 saniyeden uzundur. E oturumunun üç run’ı da 137-148 saniye bandındadır. GDF kodları 276, 277 ve 1072 dosyada olmadığı için “run 1 gözler açık, run 2 gözler kapalı, run 3 göz hareketi” eşlemesi bu MATLAB dosyasından doğrulanamaz. Belge böyle bir üçlü blok anlatır. Dosya, ilk üç run’da deneme etiketi olmadığını gösterir. İkisi aynı cümle değildir.

MOABB yorumu da ölçülü durur: “some runs does not contains trials i.e baseline runs”. Hangi run’ın göz açık olduğunu söylemez.

## Örnekleme ve imgeleme run’ları

Her iki dosyada, okunan her run’ın `fs` değeri 250’dir. MNE de 250.0 raporlar.

İmgeleme run’larının örnek sayısı kişi 1’de sabittir: 96 735. Süre 386.94 saniyedir. Her birinde 48 deneme ve sınıf başına 12 deneme vardır.

İlk iki deneme indeksi, T oturumu run 4: 251 ve 2254. Fark 2003 örnek = 8.012 saniye. İlk indeks 251, kaydın 1.004. saniyesidir (0 tabanlı MNE örneği 250). Yarışma zamanlaması, ipucunun denemenin 2. saniyesinde belirdiğini söyler. İşaret deneme başıysa, 1 saniyelik bir girişten sonra deneme başlamış olabilir ve ipucu 2 saniye sonra gelir. İşaret ipucunun kendisiyse, aynı run içinde ipucundan önce 2 saniyelik sabitleme sığmaz. Bu rapor GDF olay konumlarını açmadığı için `trial` alanının 768 mi yoksa 769 mu olduğunu kesinleştirmez. MOABB bu indeksi uyaran anı kabul eder ve epok aralığını `[2, 6]` olarak ayrıca tutar. 3.3 epok kesmez. Zaman yorumu, 3.4 ve sonrasında pencere seçilirken yeniden ele alınmalıdır. 12. bölümde yüksek önemle durur.

## Eğitim oturumu tablosu, A01T.mat

Sınıf sayıları her imgeleme run’ında 12’dir. Artefakt, `artifacts` içinde 1 olan denemedir. Sınıf etiketi yerinde durur.

| Run | MOABB | Örnek | Süre (s) | Deneme | Sol | Sağ | Ayak | Dil | Artefakt | Artefakt oranı |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | yok | 29683 | 118.732 | 0 | 0 | 0 | 0 | 0 | 0 | deneme yok |
| 2 | yok | 20172 | 80.688 | 0 | 0 | 0 | 0 | 0 | 0 | deneme yok |
| 3 | yok | 41463 | 165.852 | 0 | 0 | 0 | 0 | 0 | 0 | deneme yok |
| 4 | 0 | 96735 | 386.94 | 48 | 12 | 12 | 12 | 12 | 2 | 2/48 = %4.167 |
| 5 | 1 | 96735 | 386.94 | 48 | 12 | 12 | 12 | 12 | 4 | 4/48 = %8.333 |
| 6 | 2 | 96735 | 386.94 | 48 | 12 | 12 | 12 | 12 | 3 | 3/48 = %6.250 |
| 7 | 3 | 96735 | 386.94 | 48 | 12 | 12 | 12 | 12 | 1 | 1/48 = %2.083 |
| 8 | 4 | 96735 | 386.94 | 48 | 12 | 12 | 12 | 12 | 2 | 2/48 = %4.167 |
| 9 | 5 | 96735 | 386.94 | 48 | 12 | 12 | 12 | 12 | 3 | 3/48 = %6.250 |

Eğitim imgeleme toplamı: 6 × 48 = 288 deneme. Artefakt 2+4+3+1+2+3 = 15. Oran 15/288 = %5.208.

## Değerlendirme oturumu tablosu, A01E.mat

| Run | MOABB | Örnek | Süre (s) | Deneme | Sol | Sağ | Ayak | Dil | Artefakt | Artefakt oranı |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | yok | 34291 | 137.164 | 0 | 0 | 0 | 0 | 0 | 0 | deneme yok |
| 2 | yok | 34459 | 137.836 | 0 | 0 | 0 | 0 | 0 | 0 | deneme yok |
| 3 | yok | 37040 | 148.160 | 0 | 0 | 0 | 0 | 0 | 0 | deneme yok |
| 4 | 0 | 96735 | 386.94 | 48 | 12 | 12 | 12 | 12 | 3 | 3/48 = %6.250 |
| 5 | 1 | 96735 | 386.94 | 48 | 12 | 12 | 12 | 12 | 2 | 2/48 = %4.167 |
| 6 | 2 | 96735 | 386.94 | 48 | 12 | 12 | 12 | 12 | 1 | 1/48 = %2.083 |
| 7 | 3 | 96735 | 386.94 | 48 | 12 | 12 | 12 | 12 | 1 | 1/48 = %2.083 |
| 8 | 4 | 96735 | 386.94 | 48 | 12 | 12 | 12 | 12 | 0 | 0/48 = %0 |
| 9 | 5 | 96735 | 386.94 | 48 | 12 | 12 | 12 | 12 | 0 | 0/48 = %0 |

Değerlendirme imgeleme toplamı: 288 deneme. Artefakt 3+2+1+1+0+0 = 7. Oran 7/288 = %2.431.

Formül, her iki oturumda aynıdır:

```text
run oranı = n_rejected / n_class_trials
oturum oranı = (run 4..9 artefakt toplamı) / 288
```

Payda olarak 9 run kullanılmaz. İlk üç run’da deneme yoktur. Onları paydaya katmak oranı yapay olarak küçültür. Kod, oturum oranı hesaplamaz. Yukarıdaki toplamlar CSV sütunlarından elde edilmiştir.

Sınıf dağılımı kişi 1’de dengelidir. Bu, model başarısı değildir. Etiketlerin sayılmasıdır.

---

# 8. EEG, EOG ve STI kanalları

## 22 EEG adı

MOABB sabit listesi ve CSV’deki sıra:

```text
Fz, FC3, FC1, FCz, FC2, FC4, C5, C3, C1, Cz, C2, C4, C6,
CP3, CP1, CPz, CP2, CP4, P1, Pz, P2, POz
```

Bu sıra, 10-20 sisteminin bir alt kümesidir. Adlar dosyadan okunmaz.

## 3 EOG adı

`EOG1`, `EOG2`, `EOG3`. MATLAB’da son üç sütun oldukları, MOABB’nin 25 sütunu bu adlarla eşlemesinden gelir. Dosya “son üç sütun EOG’dur” diye bir bayrak taşımaz. Eşleme, kütüphane listesinin 23-25. adlarıdır.

## STI

`STI`, MOABB’nin eklediği uyaran kanalıdır. Türü `stim` dir. Deneme anında `y` değerini, diğer zamanlarda 0’ı tutar. Elektrot değildir. Konumu yoktur. `standard_1005` montajında da yoktur.

## 25 kanal neden 26 oldu

MATLAB `X` 25 sütundur. `_convert_run` bu 25 sütunu birim dönüşümünden geçirir, sonra bir sütun daha ekler:

```python
eeg_data = np.c_[eeg_data, trigger]
ch_names = ch_names + ["STI"]
ch_types = ch_types + ["stim"]
```

26 = 22 EEG + 3 EOG + 1 STI. CSV’de `n_channels_in_file` 25 kalır. `channel_names` 26 ad taşır. İkisi farklı nesnelerdendir.

## C3, Cz ve C4

Motor imgelemede el hareketi, karşı yarıkürenin el bölgesinde mu ritmi (yaklaşık 8-12 Hz) ve beta (yaklaşık 13-30 Hz) gücünü değiştirir. Bu ritmin zayıflamasına olay ilişkili desenkronizasyon (event-related desynchronization, ERD) denir. C3 sol el bölgesinin, C4 sağ el bölgesinin üzerindedir. Cz orta hattadır ve ayak bölgesine daha yakındır. Bu proje henüz ERD ölçmez. C3, Cz ve C4’ün listede durması, sonraki grafik ve öznitelik aşamasında bakılacak yerin gerekçesidir. Üç kanal, 22 kanalın yerine geçmez. Yarışma kaydı 22 EEG kanalıyla yapılmıştır.

## EEG ile EOG farkı

EEG, istenen beyin işaretidir. EOG, gözün ürettiği ve genellikle daha yavaş, daha büyük genlikli bir bozucudur. İkisi de voltaj olarak kaydedilir. Fark, kaynaklarındadır. EOG’u EEG sanıp öznitelik yapmak, modelin el imgelemesi yerine göz hareketini öğrenmesine yol açabilir. Yarışma metni EOG’un sınıflandırmada kullanılmamasını söyler.

## STI neden girdi olmamalı

STI, denemenin sınıf numarasını taşır. Model STI’yi görürse EEG’ye bakmadan sınıfı okur. Test doğruluğu anlamsız biçimde yükselir. Buna veri sızıntısı denir. STI bir özellik (feature) değildir. Olayları kesmek için kullanılır, sonra atılır.

Aynı risk, etiketle birebir giden başka bir kanal veya not için de vardır. `bnci_artifact` sınıf numarası taşımaz. Onu özellik yapmak etiket sızdırmaz. Yine de “bu deneme bozuk” bilgisini modele vermek, deney protokolünün dışındadır. Not, eleme kararı içindir.

## Türler doğru mu atandı

Bu rapor, proje fonksiyonunu çağırmadan MOABB `Raw` türlerini okudu. Sıra: 22 kez `eeg`, 3 kez `eog`, 1 kez `stim`. Proje fonksiyonu EOG adlarını yeniden `eog` yapar. CSV’deki `channel_types` aynı sırayı gösterir. Atama, kişi 1’in yüklenen run’ı için doğrudur.

Montaj ayrı bir konudur. `make_standard_montage("standard_1005")` çağrısı C3’ü içerir, `EOG1` ve `STI` içermez. MNE, EEG olmayan kanalları montaja zorlamaz. Sayısal sinyal, montaj olmasa da durur. Montaj, kafa üzerindeki çizim içindir. 3.4’ün ilk grafiği zaman serisi olacaksa montaj gerekmez.

---

# 9. Motor imgeleme sınıfları ve olay kodları

## Dört katman

| Sınıf | MATLAB `classes` | MATLAB `y` | MOABB `event_id` ve STI | GDF kodu, dosyada yok |
| --- | --- | --- | --- | --- |
| Sol el | `left hand` | 1 | `left_hand` = 1 | 769 |
| Sağ el | `right hand` | 2 | `right_hand` = 2 | 770 |
| Ayaklar | `feet` | 3 | `feet` = 3 | 771 |
| Dil | `tongue` | 4 | `tongue` = 4 | 772 |
| Reddedilen deneme | `artifacts` = 1 | sınıf numarası durur | not `bnci_artifact` | 1023 |

GDF 1023 bir sınıf değildir. MATLAB’da ayrı bir `artifacts` dizisidir. `y` silinmez. CSV bunu gösterir: artefakt sayısı 2 olan run’da sınıf sayıları hâlâ 12+12+12+12=48’dir.

Eşleme kodu `GDF_CODE_BY_LABEL` sözlüğüdür. Anahtar, küçük harfe çevrilmiş sınıf adıdır. Değer, metin olarak `"769"` gibi bir koddur. Sözlük GDF dosyasını açmaz.

Doğrulama, kişi 1 için şöyledir: `classes` sırası yukarıdaki tablodur. `y` yalnızca 1..4 içerir. Her imgeleme run’ında her addan 12 sayılır. STI kodları 1..4’tür. İlk olayın kodu 4’tür ve MATLAB’da dördüncü sınıf dildir. Bu, tek bir olayın ad ile kodunun çakıştığını gösterir. 288 denemenin her birinin GDF dosyasındaki 769 örneğiyle aynı anda olduğu gösterilmez.

## `mne.find_events`

Proje bunu çağırır. Parametre `stim_channel="STI"`. Kanal taranır. Değer 0’dan 1, 2, 3 veya 4’e çıktığı örnek bir olay olur. Dönüş `(n, 3)` dizidir. Kişi 1, ilk imgeleme run’ı: 48 olay. Kod kümesi `{1, 2, 3, 4}`. İlk satır `[250, 0, 4]`.

Olay kimliği burada kanalın sayısal değeridir. Metin adı bu fonksiyondan çıkmaz. Ad, ayrıca `classes` listesinden bağlanır.

## `mne.events_from_annotations`

Proje bunu çağırmaz. Fonksiyon, `Raw.annotations` içindeki yazılardan olay üretir. Varsayılan `event_id="auto"`, bu veri biçiminde yazıları sıralayıp yeni tamsayılar verir. Varsayılan süzgeç, `bad` veya `edge` ile başlayan yazıları atlar. `bnci_artifact` bu süzgeçe takılmaz. Çağrılsaydı, artefakt notları olay olurdu. Sınıf olayları olmazdı, çünkü sınıf notu yoktur.

`event_id` parametresine bir sözlük verilirse kullanıcı kendi kodunu seçer. `"auto"` bırakılırsa kodlar, dosyadaki 1..4 veya GDF 769 değil, fonksiyonun o anki sıralamasıdır. Bu kodlar oturumdan oturuma, not kümesi değişince değişebilir. Örneğin bir run’da yalnızca `bnci_artifact` varsa tek kod üretilir. Başka bir yazı eklenirse sıralama kayar.

Bu yüzden “event id sabittir” denemez. STI üzerindeki 1..4, dosyadaki `y` olduğu sürece sabittir. Notlardan otomatik üretilen kimlikler sabit değildir. Proje ikinci yolu kullanmaz.

## Artefakt sınıf etiketinden nasıl ayrılır

Üç ayrı yerde durur:

1. MATLAB `artifacts[i]`, `y[i]` ile aynı denemeye aittir ve onu değiştirmez.
2. STI, `y` değerini taşır. Artefakt bayrağını taşımaz.
3. `bnci_artifact` notu, bayrağı 1 olan denemenin örnek zamanına 2 saniye eklenerek konur.

Karıştırmak, “artefaktlı denemenin sınıfı yoktur” sonucuna götürür. Kişi 1’de bu sonuç yanlıştır. Sınıf durur. Bayrak yanındadır.

---

# 10. Artefakt ve veri kalitesi

## Artefakt nedir

Kayıtta istenmeyen elektriksel bileşendir. Göz kırpma, göz kayması, kas, yutkunma, elektrot teması ve şebeke gürültüsü (50 Hz) tipik kaynaklardır. Bu dosyadaki `artifacts` alanı, bu kaynaklardan hangisinin bulunduğunu yazmaz. Yalnızca denemenin reddedildiğini veya reddedilmediğini söyler. Kaynak ayrımı yapılmadı.

## `artifacts` alanı

Deneme başına bir bayrak. Kişi 1’de 0 veya 1. Uzunluk, `y` ile aynıdır. Run 1-3’te uzunluk 0’dır. İmgeleme run’ında 48’dir.

## `bnci_artifact`

MOABB’nin, `artifact_handling="annotate"` iken yazdığı notun adıdır. Süre 4 saniyedir. Başlangıç, `trial` örneğinin 2 saniye sonrasıdır. Sayı, sıfır olmayan bayrak sayısıyla kişi 1’in ilk imgeleme run’ında eşleşir: 2 bayrak, 2 not. Bu eşitlik her run için CSV’ye yazılmaz. İlk run için bu rapor sırasında görüldü.

## Bayrak sınıfı siler mi

Silmez. Kanıt: sınıf toplamı 48 kalır, artefakt sayısı ayrıca durur. README aynı cümleyi kurar.

## Kod yalnızca sayar mı

Yalnızca sayar. `n_rejected = count_nonzero(artifacts)`. Diziden satır silinmez. `Raw` kısaltılmaz. Eğitim örneği üretilmez.

## `reject_by_annotation` bu notu atar mı

MNE 1.13 belgesi, `reject_by_annotation=True` iken açıklaması `bad` ile başlayan notların atıldığını söyler. Büyük-küçük harf, epok belgesinde bu kuralın içinde ele alınır. `bnci_artifact` bu önekle başlamaz. Varsayılan epok reddi bu notu atlamaz.

MOABB kaynağı da aynı ayrımı yazar. `"annotate"` notu `bnci_artifact` tir ve reddetmez. `"annotate_bad"` ve `"reject"` notu `BAD_artifact` tir. Asıl atma, epok üretilirken `reject_by_annotation=True` ise olur. Proje `"annotate"` kullanır ve epok üretmez. İki koruma da şu an kapalıdır: notun adı `BAD_` değildir ve epok kodu yoktur.

Sonuç: artefaktlı denemeler kayıtta durur. İleride epok, varsayılan MNE reddiyle kurulursa bu denemeler eğitime girer. Onları dışarıda bırakmak ayrı bir karar olmalıdır. Karar henüz uygulanmadı.

## Modele olası etki

Artefaktlı deneme eğitimde kalırsa, göz hareketi gibi bir örüntü bir sınıfa bağlanabilir. O sınıf, testte göz hareketi yokken düşer. Tersine, hepsini silmek örnek sayısını azaltır. Kişi 1 eğitimde 15/288, değerlendirmede 7/288. Oran düşüktür, sıfır değildir. Etki yönü ölçülmedi. Model yoktur.

Artefakt bayrağı 0 olan deneme, “tamamen gürültüsüz” değildir. Bayrak, yarışmanın reddettiği denemeyi işaretler. İşaretlenmemiş denemede de EOG karışmış olabilir. Bunu ölçecek bir genlik taraması yapılmadı.

## Run başına oranlar

7. bölümdeki tablolar run başına oranı verir. Oturum formülleri:

```text
T: (2 + 4 + 3 + 1 + 2 + 3) / (6 * 48) = 15 / 288 = 0.052083
E: (3 + 2 + 1 + 1 + 0 + 0) / (6 * 48) = 7 / 288 = 0.024306
```

Yüzde olarak yaklaşık %5.21 ve %2.43.

## Sınıf bazlı artefakt dağılımı

Hesaplanmadı. Kod, bayrağı sınıf adıyla çaprazlamaz. Hangi sınıfta kaç artefakt olduğu bilinmez. Bu bir eksik çalışmadır. CSV’den üretilemez, çünkü CSV deneme satırı değil run satırı tutar. Ham `y` ve `artifacts` dizileri durduğu için ileride hesaplanabilir. Bu rapor o hesabı proje sonucu diye yazmaz.

---

# 11. Üretilen çıktı dosyaları

Tek kalıcı tablo `results/subject1_summary.csv` dir. Grafik dosyası yoktur. Doğrulama tablosu ekranda kalır, diske yazılmaz.

## Dosya nasıl oluştu

`build_summary_table` her run için bir satır kurar. İki oturum `pd.concat` ile birleşir. `save_subject_summary` `RESULTS_DIR / "subject1_summary.csv"` yoluna `index=False` ile yazar. Betik bunu `main` sonunda çağırır.

## Sütunlar

| Sütun | Anlamı | Kaynak |
| --- | --- | --- |
| subject | Katılımcı | Betikte sabit 1 |
| session | T veya E | Dosya adı |
| file | Dosya adı | Yol |
| run | 1..9 | Dosyadaki sıra |
| has_trials | Deneme var mı | `trial` ve `y` dolu mu |
| sfreq_hz | Örnekleme | `fs` |
| n_samples | Satır sayısı | `X.shape[0]` |
| n_channels_in_file | Sütun sayısı | `X.shape[1]`, 25 |
| n_eeg, n_eog | 22 ve 3 | MOABB ilk yüklenen run |
| eeg_channels, eog_channels | Ad listeleri | Aynı run, bütün satırlara kopya |
| channel_names, channel_types | 26 ad ve tür, STI dahil | Aynı kopya |
| raw_classes | Dosyadaki adlar | `classes` |
| raw_y_values | Görülen y kümesi | `y` |
| raw_artifact_values | Görülen bayrak kümesi | `artifacts` |
| n_left_hand_769 ve kardeşleri | Ad eşlemesiyle sayım | Hesap |
| n_rejected_1023 | Sıfır olmayan bayrak | Hesap. Dosyada 1023 yazmaz |
| n_class_trials | `y` uzunluğu | Hesap |
| gdf_code_meaning | Sabit JSON | Kod |
| dataset | `BNCI2014_001` | Sabit |

## Her satır neyi temsil eder

Bir satır, bir run’dır. Bir deneme değildir. 18 satır = 2 oturum × 9 run. “18 deneme” diye okunursa yanlış olur. Deneme sayısı, imgeleme satırlarının `n_class_trials` toplamıdır: 288 + 288.

## Doğrudan okunan ve hesaplanan

Doğrudan: `sfreq_hz`, `n_samples`, `n_channels_in_file`, `raw_classes`, `raw_y_values`, `raw_artifact_values`, dosya adı.

Hesaplanan: sınıf sayıları, `n_rejected_1023`, `n_class_trials`, `has_trials`, süre bu dosyada yoktur (örnek ve frekanstan bölünür).

MOABB’den kopyalanan: kanal adları ve türleri. Bunlar MATLAB alanından okunmaz.

## CSV ile bu rapor okuması tutarlı mı

Tutarlı olduğu görülen yerler, kişi 1:

- Run 4, T: `X` şekli `(96735, 25)`, `fs` 250, `y` uzunluğu 48, sıfır olmayan artefakt 2. CSV aynı sayıları taşır.
- Run 1, T: `X` `(29683, 25)`, deneme uzunluğu 0. CSV `has_trials` false ve sınıf sayıları 0.
- E oturumu run 9: CSV artefakt 0. Bu rapor her run’ın deneme uzunluğunu saydı. Ayrıntılı artefakt sayısı, run 4 T dışında CSV’den okundu ve MATLAB alanının varlığı (uzunluk 48, bayrak dizisi mevcut) doğrulandı. 18 run’ın her birinin artefakt toplamı bu rapor sırasında yeniden toplanmadı. CSV’nin run 4 T değeri yeniden okunan dosyayla aynıdır.

Orijinal terminal metni depoda olmadığı için “ekrandaki 15 ve 7, CSV toplamıyla aynı satırda basıldı” cümlesi bu raporun yeniden çalıştırmasına dayanmaz. CSV sütunlarının toplamı 15 ve 7 eder. README aynı sayıları yazar. Üçü birbiriyle uyumludur.

## Akademik raporda nasıl kullanılır

Yöntem bölümünde “kayıt 250 Hz, 22 EEG, 3 EOG, oturum başına 288 deneme, sınıflar dengeli” cümlelerinin tablosu budur. Sonuç bölümüne model metriği olarak konmaz. Artefakt oranları, veri kalitesi betimlemesidir. Kişi 1 dışına genellenmez.

Örnek satırlar, dosyanın kendisinden kısaltılarak:

Run 1, eğitim, denemesiz:

```text
subject=1, session=T, file=A01T.mat, run=1, has_trials=False,
sfreq_hz=250, n_samples=29683, n_channels_in_file=25,
n_eeg=22, n_eog=3,
raw_classes=left hand;right hand;feet;tongue,
raw_y_values boş, raw_artifact_values boş,
n_left_hand_769=0, n_rejected_1023=0, n_class_trials=0
```

Run 4, eğitim, denemeli:

```text
subject=1, session=T, file=A01T.mat, run=4, has_trials=True,
n_samples=96735, n_channels_in_file=25,
raw_y_values=1;2;3;4, raw_artifact_values=0;1,
n_left_hand_769=12, n_right_hand_770=12, n_feet_771=12, n_tongue_772=12,
n_rejected_1023=2, n_class_trials=48
```

`channel_names` her iki satırda da STI ile biter. Run 1’in MATLAB matrisi 25 sütundur. STI hücresi, oturumun ilk imgeleme run’ından kopyalanmış MNE adıdır.

---

# 12. Teknik kod denetimi

Denetim, “program çökmeden bitti” sonucunu bilimsel doğruluk saymaz. Aşağıdaki maddeler kaynak kod, CSV ve salt okunur dosya okumasından çıkar. Düzeltme uygulanmadı.

## `standard_1005` uyarısı

MNE 1.13.2, `make_standard_montage("standard_1005")` çağrısında şu uyarıyı üretir. Bu rapor sırasında yalıtılmış çağrıyla yeniden görüldü:

```text
FutureWarning: Montage name 'standard_1005' is deprecated and will be removed in MNE 1.14. Use 'colin27_1005' instead.
```

Uyarıyı proje kodu doğrudan çağırmaz. MOABB `_convert_run` ve `_finalize_raw` çağırır. MNE, eski adı `colin27_1005` ile değiştirip devam eder. Bugünkü kanal konumları bu takma ad üzerinden kurulur. Sayısal `X` değerleri ve CSV sayıları değişmez. Uyarı bir sonuç hatası değildir.

İleride MNE 1.14 bu adı kaldırırsa, MOABB hâlâ `standard_1005` isterse yükleme kırılır. Proje kendi kodunda montaj adı yazmadığı için düzeltme ya MOABB sürümünü yükseltmek ya da proje tarafında montajı açıkça `colin27_1005` kurmak olur. İkincisi, MOABB’nin iç çağrısını otomatik değiştirmez. Bu, şimdiden bilinen bir uyumluluk riskidir. Acil bir sayı hatası değildir.

`EOG1` bu montajda yoktur. EEG adlarından C3 vardır. Konum hatası, EOG’u kafa haritasına çizmemekte kalır. 3.3 kafa haritası çizmez.

## Denetim tablosu

| Problem | İlgili dosya ve satır | Önem | Olası etkisi | Önerilen çözüm |
| --- | --- | --- | --- | --- |
| Kanal adları dosyada yok. 22+3 ad, MOABB sabit listesinden geliyor. Proje listeyi ayrıca doğrulamıyor | `moabb/.../bnci_2014.py` kanal listesi; proje `data_loading.py` `_channel_groups` ve CSV kopyası | Yüksek | Liste kaymışsa C3 sanılan sütun başka elektrottur. Bütün topografi ve ERD yorumu kayar. Sayısal şekil yine doğru görünür | Yarışma elektrot şemasıyla sıra karşılaştırılsın. Doğrulama notu raporda kalsın. Onaysız kod değişikliği yapılmadı |
| `trial` indeksinin GDF 769 (ipucu) mi yoksa deneme başı mı olduğu kanıtlanmadı. İlk işaret kaydın 1.004. saniyesinde. İpucu, belgede denemenin 2. saniyesindedir | MAT `trial`; MOABB `_convert_run` uyaran yazımı; `BNCI2014_001` `interval=[2, 6]` | Yüksek | Sonraki epok yanlış pencereyi keserse model imgeleme yerine molayı veya hazırlık anını öğrenir. 3.3 sayımları bundan etkilenmez | GDF olay konumlarıyla en az bir deneme hizalansın. Hizalanmadan `[2, 6]` bilimsel pencere diye yazılmasın |
| CSV, run 1-3 satırlarına STI dahil 26 kanal adı yazar. O run’lar MNE’ye yüklenmez ve `X` 25 sütundur | `03_dataset_inspection.py` 97-103; `build_summary_table` | Orta | Okur, EOG blokunda da uyaran kanalı var sanır | Kanal sütunlarını “oturumun MNE görünümü” diye adlandırmak veya yalnızca yüklenen run’lara yazmak |
| `bnci_artifact` notu ve `artifacts` bayrağı denemeyi çıkarmaz. MNE `reject_by_annotation` yalnızca `bad` ile başlayan notu atar | `create_dataset` `artifact_handling="annotate"`; MNE `docs.py` reject metni | Orta | Varsayılan epok, reddedilmiş denemeleri eğitime alır | Epok aşamasında politika açık seçilsin: tut, `BAD_artifact` ile at, veya bayrağı 1 olan indeksleri düş |
| İçerik incelemesi yalnızca kişi 1. Kişi 2-9 için dosya varlığı biliniyor, run içerikleri değil. `A04T` belgede istisnadır ve açılmadı | `03_dataset_inspection.py` kişi sabit 1; dosya boyutları | Orta | “Dokuz kişide de 12/12/12/12” cümlesi kanıtsız kalır | Sonraki inceleme en azından sınıf sayısını 9 kişiye yaysın. Bu rapor yaymaz |
| Birim etiketi dosyada yok. STI, 1e-6 çarpımına girmez. Dizinin maksimumu 4.0 olur | MOABB `convert_units`; bu raporun `get_data` okuması | Orta | Grafik ekseni 4 V sanılır veya µV ile V karışır | 3.4’te EEG kanalları ayrıca ölçeklensin. Eksen yazısı varsayımı söylesin |
| NEMAR klasörü eksik ve metadata’sı gözlenen dört sınıfla çelişiyor | `data/mne_data/NEMAR/nm000139/README.md` | Orta | Yanlış protokol metni rapora taşınır | O README kaynak gösterilmesin. Asıl dosya `MNE-bnci-data` altındaki MAT’tir |
| `set_seed` çağrılır, rastgele işlem yoktur. `PYTHONHASHSEED` süreç içinde geriye işlemez | `config.py` 37-47; betik satır 49 | Düşük | Tohumun sonucu kilitlediği sanılır | README’deki uyarı korunmalı. Eğitim başlayınca tohum, karıştırmadan önce çağrılmalı |
| `requirements.txt` dolaylı sürümleri kilitlemez | `requirements.txt` | Düşük | Başka bir günde `pip install` farklı Pooch veya MNE-BIDS getirebilir | İleride kilit dosyası. Şimdi onaysız eklenmedi |
| EOG tür ataması bu MOABB sürümünde ikinci kez yapılır | `data_loading.py` 230-234 | Düşük | Bugünkü sayıyı değiştirmez. Gelecekteki bir MOABB hatasını örtbas eder | Olduğu gibi kalabilir. Türün MOABB’den geldiği not edilmeli |
| Olay sayıları CSV’de yok | `moabb_session_report` ekrana basar | Düşük | Terminal silinirse STI sayımı kaybolur. `n_class_trials` kalır | İstenirse sütun eklenir. Onaysız eklenmedi |
| IPv4 yaması sürecin bütün ad çözümlemesini değiştirir | `config.py` `prefer_ipv4` | Düşük | Yalnızca IPv6 olan bir adres bu süreçte çözülmez | İndirme bitince geri almak veya yalnızca indirme çağrısına sınırlamak |
| `gdf_code_meaning` 18 satırda tekrar eder | `build_summary_table` | Düşük | Dosya şişer, yanlış okumayı artırmaz | Sözlük raporda bir kez durabilir |

## Hata bulunmayan, yine de “kanıtsız sağlam” denmeyen yerler

- Kişi 1 imgeleme run’larında sınıf sayıları 12’şerdir ve toplam 48’dir. Aralık dışı `y` görülmedi. Eşleme kayıp üretmedi.
- Artefakt bayrağı sınıfı silmez. Run 4, T bunu sayı olarak gösterir.
- `find_events`, kişi 1’in ilk imgeleme run’ında 48 olay verdi. `ValueError` oluşmadı.
- Yollar `Path(__file__)` ile kurulur. Windows’a özel bir sürücü harfi kaynak kodda yoktur. Betik başka bir işletim sisteminde, Python 3.11 ve aynı paketlerle çalışacak şekilde yazılmıştır. Bu rapor onu Linux’ta çalıştırmadı.
- Eğitim kodu olmadığı için E oturumundan T oturumuna model sızıntısı henüz gerçekleşemez. Risk, sonraki aşamadadır. `config.py` E’yi değerlendirme diye işaretler. İnceleme betiği E’yi okur. Okumak sızıntı değildir. E üzerinde eşik, pencere veya kanal seçmek sızıntı olur.
- Bellek: kişi 1’in 12 `Raw` nesnesi bu makinede yüklendi. Taşma olmadı. Dokuz kişi aynı anda yüklenmedi.
- Hata yönetimi: eksik T/E ve eksik oturum `RuntimeError` ile durur. `data` alanı yoksa `KeyError` olur. Bozuk MATLAB dosyası SciPy’nin kendi hatasına düşer. Ayrı bir onarım yoktur. Bu aşama için yeterlidir.
- Mantıksal olarak “dosyada 1023 yazıyor” diyen bir satır yoktur. Sütun adı `n_rejected_1023` eşlemenin adıdır. İçerik 0/1 bayraktır. Sütun adı, dikkatsiz okura GDF kodu varmış gibi gelebilir. Bu bir adlandırma riskidir. Sayı yanlıştır denemez.

Kodun bütününün hatasız olduğu iddia edilmez. Kişi 2-9 içeriği, GDF hizası ve birim başlığı okunmadığı sürece bu cümle kurulamaz.

---

# 13. Sonuçların doğrulanması

| İncelenen özellik | Beklenen | Gerçek | Durum | Kanıt |
| --- | --- | --- | --- | --- |
| Yorumlayıcı | README: 3.11.9 | 3.11.9 | Doğrulandı | Bu raporun `sys.version` çıktısı |
| Doğrudan paketler | `requirements.txt` | Aynı sürümler kurulu | Doğrulandı | `pip freeze` |
| Katılımcı sayısı, dosya | 9 kişi, 2’şer dosya | 18 `.mat` | Doğrulandı, varlık | Klasör listesi ve bayt tablosu |
| Dosya biçimi | MOABB 1.7 `.mat` ister | Uzantı `.mat`, anahtar `data` | Doğrulandı, kişi 1 | `loadmat` anahtarları |
| Özgün yarışma biçimi | GDF | Depoda GDF yok | Belge ile dosya ayrıldı | Tangermann 2012, `desc_2a.pdf` alıntısı, disk taraması |
| Örnekleme | 250 Hz | 250 | Doğrulandı, kişi 1, her okunan run | `fs` ve `Raw.info["sfreq"]` |
| Kişi 1 run sayısı | Dosyada 9, MOABB’de 6 | 9 ve 6 | Doğrulandı | `loadmat` ve `_load_data_001_2014` |
| Kişi 1 deneme | Run başına 48, dört sınıfta 12 | CSV ile aynı | Doğrulandı | CSV ve run 4 `y` uzunluğu 48 |
| Kişi 1 artefakt | README: T 15/288, E 7/288 | CSV toplamı aynı | Doğrulandı, toplam | CSV sütunu. Run 4 T bayrağı yeniden sayıldı: 2 |
| Kanal sayısı | 22 EEG + 3 EOG, MNE’de +STI | 25 ve 26 | Doğrulandı, kişi 1 | `X.shape[1]`, `Raw.ch_names` |
| Kanal türü | EOG `eog`, STI `stim` | Aynı | Doğrulandı | `get_channel_types()` |
| STI kodları | 1..4 | 0,1,2,3,4 ve 48 olay | Doğrulandı, ilk imgeleme run | `find_events` |
| Birim çarpanı | MOABB 1e-6 | İlk kanal std 13.58 µV her iki tarafta | Doğrulandı, büyüklük | MAT std ve `get_data` std |
| Birim etiketinin dosyada yazması | — | Alan yok | Doğrulanamadı | Struct alan listesi |
| `trial` = GDF 769 zamanı | Belirsiz | İlk işaret 1.004 s | Doğrulanamadı | MAT indeks ve belge zamanlaması uyumsuzluğu |
| Kişi 2-9 içerik | Dosya var | İçerik okunmadı | Yapılmadı | Yalnızca boyut |
| Sınıf × artefakt | — | Hesap yok | Yapılmadı | Kodda çapraz tablo yok |
| Model metriği | Olmamalı | Yok | Bilinçli olarak yok | Eğitim kodu yok |
| standard_1005 uyarısı | MNE 1.14’te ad kalkacak | Uyarı metni yeniden üretildi | Doğrulandı, sayıya etkisi yok | `montage.py` ve yalıtılmış çağrı |

Dokuz dosyanın diskte durması, dokuz katılımcının incelendiği anlamına gelmez. İncelenen içerik katılımcı 1’dir.

---

# 14. Akademik rapora aktarılabilecek bulgular

Aşağıdaki metin, danışmana verilecek proje raporunun yöntem ve veri bölümüne yakındır. Model sonucu içermez.

## Yazılım ortamı

Deney kodu Python 3.11.9 üzerinde, projeye özel bir sanal ortamda çalıştırılmıştır. Doğrudan bağımlılıklar pip gereksinim dosyasında sabitlenmiştir: MNE-Python 1.13.2, MOABB 1.7.2, NumPy 2.4.6, SciPy 1.17.1 ve pandas 3.1.2. scikit-learn 1.9.1, Matplotlib 3.11.2 ve pyRiemann 0.12 kuruludur. Bu üçü, veri incelemesi sırasında çağrılmamıştır. Rastgele sayı tohumu 42 olarak tanımlanmıştır. İnceleme adımında tohumu kullanan bir örnekleme yoktur.

## Verinin elde edilmesi

BCI Competition IV veri seti 2a, MOABB `BNCI2014_001` arayüzüyle alınmıştır. MOABB 1.7.2 dosyaları BNCI Horizon üzerindeki MATLAB kopyalarından ister. Özgün yarışma dağıtımı GDF’dir. Bu çalışmada GDF okunmamıştır. Dokuz katılımcının eğitim (`T`) ve değerlendirme (`E`) dosyaları proje klasöründeki `data/mne_data` altına konmuştur. Dosya varsa yeniden indirilmez.

## Yapısal inceleme

İçerik incelemesi birinci katılımcıyla sınırlıdır. Her oturum dosyasında 9 kayıt parçası vardır. İlk üç parçada deneme etiketi yoktur. MOABB bu parçaları yüklemez. Kalan 6 parçada 48’er deneme vardır. Oturum başına 288 deneme eder. Örnekleme frekansı 250 Hz’dir. MATLAB matrisi zaman × 25 kanaldır. MNE nesnesi 26 × zaman olur. Ek kanal, sınıfların yazıldığı uyaran kanalıdır.

## Kanallar ve oturumlar

Yirmi iki kanal EEG, üç kanal EOG olarak ayrılır. Kanal adları dosyada yazılı değildir. MOABB 1.7.2 listesinden gelir. EOG kanalları, yarışma protokolünde sınıflandırma girdisi olarak kullanılmamak üzere kaydedilmiştir. Uyaran kanalı da girdi değildir. Eğitim oturumu model geliştirmek için, değerlendirme oturumu yalnızca son ölçüm için ayrılmıştır. Bu ayrım henüz bir sınıflandırıcıda işletilmemiştir.

## Sınıf dağılımı

Birinci katılımcının imgeleme kayıtlarında dört sınıf dengelidir: her parçada sol el, sağ el, ayaklar ve dil için 12’şer deneme. Etiketler dosyada 1..4 olarak durur. Yarışmanın GDF kodları 769-772 bu dosyada saklı değildir. Kodlar, sınıf adından raporlama amacıyla eşlenmiştir.

## Artefakt

Birinci katılımcının eğitim oturumunda 288 imgeleme denemesinin 15’i, değerlendirme oturumunda 7’si reddedilmiş olarak işaretlidir. İşaret, sınıf etiketini silmez. İşaretli denemeler bu aşamada kayıttan çıkarılmamıştır. İşaretsiz deneme, gürültüsüz deneme olarak yorumlanmamıştır. Sınıf bazında artefakt dağılımı hesaplanmamıştır.

## Sınırlar

Katılımcı 2-9’un dosya içerikleri incelenmemiştir. `A04T` için belgede yer alan kısa EOG bloğu bu çalışmada dosya içinden doğrulanmamıştır. Sinyal birimi dosyada yazılı değildir. Gözlenen genlikler mikrovot mertebesindedir ve MOABB bu sayıları volta çevirmek için 1e-6 ile çarpar. Deneme indeksinin, yarışma zamanlamasındaki ipucu anıyla aynı örnek olduğu gösterilmemiştir. Grafik, ön işleme ve sınıflandırma yapılmamıştır.

---

# 15. Öğrenme ve sözlü savunma soruları

Zorluk, sorunun başında yazılır. Cevaplar bu deponun koduna ve bu rapordaki okumalara bağlıdır.

## Kolay

**1. Bu aşamada model var mı?**  
Yok. `sklearn` kurulu olsa da import edilmez. Accuracy yazılamaz.

**2. Kaç katılımcı var, kaçı incelendi?**  
Dosyası olan 9 kişi vardır. İçeriği okunan 1. kişidir. `03_dataset_inspection.py` `moabb_session_report(dataset, subject=1)` çağırır.

**3. `T` ve `E` ne demektir?**  
`config.py` satır 33-34: `T` eğitim, `E` değerlendirme. E, model seçimine karıştırılmamalıdır. Bunu zorlayan eğitim kodu henüz yoktur.

**4. Örnekleme frekansı nedir? 1 saniye kaç örnektir?**  
250 Hz. 1 saniye 250 örnektir. Bir örnek 4 ms’dir.

**5. MATLAB `X` ile MNE verisi neden aynı şekilde değildir?**  
MATLAB zaman × 25 kanaldır. MNE kanal × zamandır ve STI eklenmiştir. Kişi 1, run 4: `(96735, 25)` ve `(26, 96735)`.

**6. STI elektrot mudur?**  
Hayır. MOABB’nin eklediği uyaran kanalıdır. Sınıf numarasını taşır. Özellik olarak kullanılamaz.

**7. Rastgele tohum bu betikte bir dizi karıştırdı mı?**  
Hayır. `set_seed(42)` çağrılır (`03_dataset_inspection.py` satır 49). Karıştırma yoktur. README bunu yazar.

**8. CSV’de neden 18 satır vardır?**  
2 oturum × 9 run. Satır, deneme değildir.

**9. Sanal ortam neden kullanılır?**  
Projenin paket sürümleri sistem Python’undan ayrı durur. Klasör `.venv` dir.

**10. `requirements.txt` içindeki `==` ne işe yarar?**  
Paketi tam o sürüme kilitler. Tekrarlanabilir kurulumun doğrudan bağımlılık parçasıdır. Dolaylı paketler bu dosyada kilitli değildir.

## Orta

**11. MOABB neden 6 run döndürür, dosyada 9 run varken?**  
`_convert_run`, `trial` boşsa `None` döner. Kişi 1’de run 1-3 boştur. Kalan 6 run `'0'`…`'5'` olur. Bunlar dosyadaki 4…9’dur.

**12. GDF kodu 769 dosyada yazıyor mu?**  
Hayır. Dosyada `classes` metni ve `y` vardır. 769, `GDF_CODE_BY_LABEL` ile üretilen raporlama kodudur (`data_loading.py` satır 30-38).

**13. `y = 1` her zaman sol el midir?**  
Kişi 1’de `classes[0]` `left hand` olduğu için öyledir. Kod, adı 1 tabanlı indeksler (`inspect_mat_runs`). Başka kişide sıra değişirse sayı aynı kalsa da ad değişebilir. O kişiler okunmadı.

**14. Artefaktlı denemenin sınıfı var mıdır?**  
Vardır. Bayrak ayrı dizidedir. Run 4, T: 48 sınıf etiketi ve 2 artefakt.

**15. `reject_by_annotation` bu projedeki notu otomatik atar mı?**  
Atmaz. Notun adı `bnci_artifact` tir. MNE, `bad` ile başlayan notu atar. Proje ayrıca epok da üretmez.

**16. `find_events` ile `events_from_annotations` bu veride aynı sonucu verir mi?**  
Vermez. Birincisi STI’deki 1..4 kodlarını okur ve proje onu çağırır. İkincisi notlardan olay üretir. Notlar yalnızca `bnci_artifact` tir. İkincisi çağrılmaz.

**17. Kanal adları neden risk taşır?**  
Struct alanları arasında kanal adı yoktur. Adlar `bnci_2014.py` içindeki listeyle sütunlara giydirilir. Liste yanlışsa şekil yine `(96735, 25)` görünür.

**18. Birim nedir?**  
Dosyada yazmaz. Sayılar µV mertebesindedir. MOABB 1e-6 ile volta çevirir. STI çevrilmez ve 4’e kadar çıkar. `data.max()` EEG genliği değildir.

**19. `PYTHONHASHSEED = 42` bu süreçte neyi kilitler?**  
Çalışan sürecin hash tohumunu geriye dönük kilitler denemez. Değişken, süreç açılırken okunur. `config.py` satır 47 süreci açtıktan sonra yazar. Bu betikte hash sırasına bağlı bir sonuç da yoktur.

**20. NEMAR README’si kaynak gösterilebilir mi?**  
Gösterilmemelidir. İki sınıflı ve asenkron gibi, gözlenen dört sınıflı ipucu paradigmasıyla çelişen cümleler vardır. Betiğin okuduğu dosyalar `MNE-bnci-data` altındadır.

## Zor

**21. İlk `trial` değeri 251 ise bu, ipucu anı olabilir mi?**  
Dikkatle. 251. örnek, kaydın 1.004. saniyesidir. Belge, ipucunu denemenin 2. saniyesine koyar. İşaret ipucuysa, aynı run’da öncesinde 2 saniyelik sabitleme yoktur. İşaret deneme başıysa, ipucu yaklaşık 2 saniye sonra beklenir. GDF açılmadığı için karar verilemez. Epok aralığı `[2, 6]` bu soru kapanmadan “imgeleme penceresi” diye savunulmamalıdır. 3.3 bu aralıkla kesme yapmaz.

**22. STI’yi özellik yapmak neden sızıntıdır?**  
STI, `y` ile aynı sayıdır. Model sayıyı okur, EEG örüntüsü öğrenmez. Test başarısı sahte yükselir. Kanal, epok kesildikten sonra atılmalıdır.

**23. E oturumunu inceleme betiğinde okumak sızıntı mıdır?**  
Hayır. Sızıntı, E’den elde edilen bilgiyle T üzerinde karar vermektir: kanal seçmek, pencere seçmek, eşik ayarlamak. Betik E’yi sayar, karar üretmez. İleride grafik bile E üzerinde “güzel örnek” diye seçilirse seçim kriteri yazılmalıdır.

**24. `standard_1005` uyarısı bugünkü 12/12/12/12 sayısını değiştirir mi?**  
Değiştirmez. Uyarı montaj adınadır. MNE adı `colin27_1005` ile değiştirir. Sayım MATLAB `y` alanındadır. Risk, MNE 1.14’te adın kalkmasıdır.

**25. `has_trials` hangi durumda yanıltır?**  
`trial` dolu, `y` boşsa veya tersiyse bayrak yanlış olur (`data_loading.py`, `has_trials` ifadesi). Kişi 1’de ikisi birlikte 0 veya birlikte 48’dir. Fonksiyon uzunlukların eşit olduğunu ayrıca yazmaz. MOABB eşit olmayan artefakt dizisinde hata yükseltir. Projenin sayacı yükseltmez.

**26. Oturum artefakt oranı neden 9’a değil 288’e bölünür?**  
İlk üç run’da deneme yoktur. Onları paydaya katmak, reddedilen imgeleme denemesinin oranını küçültür. Formül 15/288 ve 7/288’dir.

**27. Danışman “C3’ü göster” derse hangi sütun olduğu nereden bilinir?**  
CSV’deki ad sırasında C3, EEG listesinin 8. adıdır (Fz’den itibaren). Bu sıra MOABB listesidir, dosyanın başlığı değildir. Şema ile doğrulanmadan “8. sütun motor kortekstir” demek, listenin doğruluğuna güvenmektir. Güvenin kaynağı kütüphane kodudur, ölçülen bir montaj dosyası değildir.

**28. İki oturum aynı günde mi kaydedildi?**  
Belge, iki oturumun farklı günlerde olduğunu söyler (Tangermann 2012). `Raw` üzerindeki `meas_date` bunu kanıtlamaz. Görülen `orig_time` 2008-01-01 UTC, MOABB’nin koyduğu yer tutucudur.

**29. `annotate` ile `ignore` sonuç CSV’sini değiştirir mi?**  
Sınıf ve bayrak sayıları MATLAB’dan gelir. Değişmez. MNE notlarının ekran dökümü değişir. `"ignore"` not yazmaz. CSV’de not sayısı sütunu zaten yoktur.

**30. Bu betik neden `notebooks/` altındadır da bir Jupyter dosyası değildir?**  
Düz `.py` dosyasıdır. Hücre durumu yoktur. Aynı komutla baştan çalışır. Jupyter kullanılmış olsaydı, çalıştırılmamış bir hücrenin sonucu rapora karışabilirdi. Mevcut seçim, tek bir `main` akışıdır.

---

# 16. Sonraki aşama için hazırlık

Bu bölüm planıdır. Grafik kodu yazılmadı. Onay olmadan 3.4’e geçilmez.

## Hangi grafikler

Aşama adı “ham EEG grafiklerinin oluşturulması”dır. İlk iş, sürekli kaydın zaman serisini görmektir. Önerilen ilk şekiller, katılımcı 1 ve eğitim oturumuyla sınırlı kalmalıdır:

1. Bir imgeleme run’ının birkaç saniyelik ham EEG’si. Aday kanal kümesi C3, Cz, C4. İsteğe bağlı olarak bir EOG kanalı, göz bozucunun EEG’den büyük görünebileceğini göstermek için ayrı panelde.
2. Aynı run’da bir denemenin çevresi. Pencere, `trial` indeksinin yorumu yazılmadan “0-6 saniye imgelemedir” diye etiketlenmemelidir. Eksen, “MOABB uyaran örneğine göre geçen süre” diye adlandırılmalıdır.
3. STI’nin ayrı bir eksende 0/1/2/3/4 basamakları. EEG ile aynı µV eksenine konmaz.

Kafa haritası bu aşamanın zorunlu parçası değildir. Montaj uyarısı kapanmadan topografya iddiası zayıf kalır.

## Hangi kanallar

EEG paneli: en az C3, Cz, C4. Karşılaştırma için Fz veya Pz eklenebilir. EOG ayrı panelde kalır ve sınıflandırma kanalı diye imzalanmaz. STI EEG paneline girmez.

## Neden önce eğitim oturumu

`T`, ileride modelin görebileceği kayıttır. Grafikten kanal veya pencere kararı üretilecekse bu karar E’ye bakılarak verilmemelidir. E’yi ilk şekilde kullanmak, “test kaydına bakıp yöntemi seçmek”e kayar. İlk şekil `A01T.mat` içindeki bir imgeleme run’ı olmalıdır. Run 4, dosyadaki ilk imgeleme run’ıdır ve MOABB adı `'0'` dır.

## Kullanılabilecek fonksiyonlar

- `raw.plot()`, MNE’nin etkileşimli ham izleyicisi. Kanal türünü bilir. STI’yi ayrı çizer.
- `matplotlib.pyplot.plot`, örnek indeksi `/ sfreq` ile saniye ekseni. Denetimi yüksektir. Birim çarpanını öğrencinin yazması gerekir.
- `mne.viz.plot_raw` aynı aileye aittir.

`get_data()` volt döndürür. Eksen µV olacaksa gösterilecek EEG satırları 1e6 ile çarpılır. STI çarpılmaz.

## Eksenler ve birimler

- Yatay eksen: saniye. `örnek / 250`.
- Düşey eksen: mikrovot. Varsayım açık yazılır: “MOABB, dosya sayısını µV kabul edip 1e-6 ile çarptı. Eksende bu çarpım geri alındı.”
- Bir deneme işaretlenecekse düşey çizgi, STI olayının örnek indisine konur. Çizginin “ipucu” mu “deneme başı” mı olduğu 12. bölümdeki soru kapanmadan iddia edilmez.

## Grafik nasıl yorumlanır

Aranan, şimdilik bir başarı oranı değildir. Bakılacaklar: kanalın sürekli bir çizgi olduğu, doygunluk (satürasyon) olup olmadığı, EOG panelindeki yavaş sapmaların EEG panelinde de görülüp görülmediği, STI basamaklarının 48 kez belirdiği. “Bu çizgi sol eli kanıtlar” denemez. Sınıf farkı, tek bir ham saniyeden gözle seçilmez. O iş, sonraki öznitelik aşamasındadır.

## Kayıt yeri

`figures/`. `config.py` `FIGURES_DIR` olarak bu yolu tanımlar. Dosya adı oturum ve run içermelidir, örneğin kişi, `T` ve run numarası. E oturumu çizilirse dosya adında `E` görünmelidir.

## Tamamlanma ölçütü

- En az bir şekil diskte `figures/` altındadır.
- Şekil katılımcı 1, oturum T, bir imgeleme run’ına aittir.
- Eksen birimleri yazılıdır.
- STI, EEG genliği olarak çizilmemiştir.
- EOG, EEG’miş gibi imzalanmamıştır.
- Şeklin hangi dosya ve hangi örnek aralığından geldiği raporda vardır.
- E oturumuna bakılarak kanal seçimi yapılmamıştır.
- Yeni bir model metriği üretilmemiştir.

Bu ölçütler, onaydan sonra yazılacak kodun kabul koşuludur. Bu raporda karşılanmazlar, çünkü şekil üretilmedi.

---

# 17. Kullanılan kaynaklar

Bu raporun sayıları proje dosyalarından ve bu oturumdaki salt okunur okumadan gelir. Web’den alınanlar, alınan parçayla sınırlıdır.

## Proje dosyaları

- `README.md`
- `requirements.txt`
- `src/config.py`, `src/data_loading.py`, `src/__init__.py`
- `notebooks/03_dataset_inspection.py`
- `results/subject1_summary.csv`
- `data/mne_data/MNE-bnci-data/~bci/database/001-2014/A01T.mat` ve `A01E.mat` (içerik), diğer 16 dosya (ad ve boyut)

## Kütüphane kaynak kodu, kurulu sürüm

- MOABB 1.7.2: `moabb/datasets/bnci/bnci_2014.py` (`BNCI2014_001`, `_load_data_001_2014`), `moabb/datasets/bnci/base.py` (`_convert_run`, `_add_artifact_annotations`, `convert` çağrıları), `moabb/datasets/bnci/utils.py` (`convert_units`, `BNCI_URL`), `moabb/datasets/download.py` (`data_dl`), `moabb/datasets/base.py` (`self.event_id`)
- MNE-Python 1.13.2: `mne/channels/montage.py` (`standard_1005` uyarısı), `mne/event.py` (`find_events`), `mne/annotations.py` (`events_from_annotations`), `mne/utils/docs.py` (`reject_by_annotation`)
- Paket metadata: MOABB, MNE ve scikit-learn `Requires-Python: >=3.11`

## Akademik ve resmi veri belgeleri

- Tangermann, M., Müller, K.-R., Aertsen, A., Birbaumer, N., Braun, C., Brunner, C., Leeb, R., Mehring, C., Miller, K. J., Müller-Putz, G., Nolte, G., Pfurtscheller, G., Preissl, H., Schalk, G., Schlögl, A., Vidaurre, C., Waldert, S., Blankertz, B. (2012). Review of the BCI Competition IV. *Frontiers in Neuroscience*, 6, 55. https://doi.org/10.3389/fnins.2012.00055  
  Bu rapor, makalenin veri seti 2a bölümünden protokol, dört sınıf, iki oturum, 6×48 deneme, EOG blokları, 250 Hz, 0.5-100 Hz, 22 EEG + 3 EOG ve GDF olay tablosunu alıntıladı. Makalenin tamamı yeniden dizilmedi.

- BCI Competition IV, dataset 2a açıklaması: https://www.bbci.de/competition/iv/desc_2a.pdf  
  Olay kodu tablosu ve EOG blok anlatımı, bu PDF’nin metin alıntısından alındı. PDF bu depoya kaydedilmedi.

- MOABB belge girişi: https://moabb.neurotechx.com/docs/  
  Sürüm ve sınıf adı, kurulu paketin metadata’sıyla doğrulandı. Site bu rapor için satır satır arşivlenmedi.

- MNE-Python belgeleri: https://mne.tools/  
  `find_events`, notlar ve `reject_by_annotation` davranışı kurulu 1.13.2 kaynak kodundan okundu. Web belgesi ayrıca arşivlenmedi.

- BNCI Horizon veri kökü, MOABB kaynağındaki dize: `http://bnci-horizon-2020.eu/database/data-sets/`  
  Bu rapor sırasında sayfanın HTML’i alınamadı (zaman aşımı). URL, kodda yazdığı için kullanılır. Sayfanın bugünkü metni iddia edilmez.

## Bilerek kullanılmayan kaynak

`data/mne_data/NEMAR/nm000139/README.md` ve `dataset_description.json`, otomatik üretilmiş ve birbiriyle ile gözlenen dosyayla çelişen alanlar içerir. Protokol kanıtı olarak kullanılmadı.
