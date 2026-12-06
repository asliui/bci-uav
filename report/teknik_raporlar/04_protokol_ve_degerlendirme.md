# Adım 4.1–4.2 — protokol, seçim ve tek T→E değerlendirmesi

Seçim kuralı, oturum T skorları okunmadan `src/protocol.py` içine yazıldı ve `results/selection_rule.txt` dosyasına koşu başlamadan kaydedildi. Oturum E, kazanan belli olduktan sonra açıldı. Hiçbir test denemesi silinmedi.

## Protokol

Ana protokol denek içidir: eğitim oturum T, test oturum E. Seçim yalnız oturum T üzerinde katmanlı 5 katlı çapraz doğrulamadır. Her görev için kazanan, 9 deneğin kappa ortalaması en yüksek olan ayardır. Beraberlikte sıra: daha yüksek doğruluk, daha sade hat (`csp_lda`, sonra `fbcsp_lda`, sonra `fbcsp_svm`), daha az CSP bileşeni, daha kısa pencere, 8–30 Hz bandı 4–38 Hz'den önce, deneysel kovaryans Ledoit-Wolf'tan önce.

Sabit bırakılanlar, aranmadı: CAR kapalı, LDA varsayılan çözücü, doğrusal SVM `C=1`. FBCSP, her bantta CSP uygular ve eğitim katındaki karşılıklı bilgi ile `n_components` kadar öznitelik seçer. Bantlar 4–8, 8–12, 12–16, 16–20, 20–24, 24–28, 28–32, 32–36 Hz.

Filtre, sürekli kayda uygulanan nedensel minimum fazlı FIR'dir (`phase="minimum"`). Gelecek örnek kullanılmaz. En uzun çekirdek 1,648 s'dir ve her kaydın başındaki kenar payıdır. İlk kullanılan epok örneği, bakılan her denekte kaydın 3,500. saniyesindedir; çekirdek bittikten sonra 1,852 s boşluk kalır. Bu denemeler silinmedi.

Pencereler STI'ye göredir. 2,5–4,5 s, ipucundan sonra 0,5–2,5 s'tir. 2,5–5,5 s, ipucudan sonra 0,5–3,5 s'tir. Öznitelik 22 EEG kanalıdır. EOG ve STI yoktur.

Birincil artefakt kuralı: eğitimde ve testte tüm denemeler durur. İkincil kural uygulanıp skorlanmadı; ikinci bir E değerlendirmesi açmamak için. `results/artifact_removal_counts.csv` her denek, sınıf ve oturum için kaç denemenin yalnız eğitimden düşeceğini yazar. Testten düşen sayı sıfırdır.

## T üzerinde seçilen

4 sınıf: CSP(6) + LDA, 8–30 Hz, STI'ye göre 2,5–5,5 s, Ledoit-Wolf. Ortalama T kappası 0,545, doğruluk 0,659. İkinci aday aynı pencere ve bantta deneysel kovaryansla 0,544'tür; fark küçüktür.

Sol/sağ: FBCSP + doğrusal SVM, 6 bileşen, deneysel kovaryans, aynı 2,5–5,5 s penceresi. Ortalama T kappası 0,671, doğruluk 0,835.

Isı haritası `figures/ablation_T_cv.png`. Tablo `results/ablation_T_cv.csv` (9 denek × 64 ayar).

## E üzerinde ölçülen (tek ana değerlendirme)

Seçilen ayar her denekte T'nin tamamına uydurulup E'ye bir kez uygulandı. 288 ve 144 test denemesi duruyor; artefakt bayrakları testte kaldı.

4 sınıf, doğruluk 0,637 ± 0,146, kappa 0,515 ± 0,195, makro F1 0,613 ± 0,164. T kappası 0,545'ten E'de 0,515'e indi.

Sol/sağ, doğruluk 0,827 ± 0,163, kappa 0,654 ± 0,325, makro F1 0,822 ± 0,170. T kappası 0,671'den E'de 0,654'e indi.

Karışıklık matrisi, deneklerin satır-normalize matrislerinin ortalamasıdır (`figures/confusion_T_to_E.png`). 4 sınıfta köşegen: sol el 0,48, sağ el 0,71, ayak 0,62, dil 0,73. Sol elin 0,28'i sağ ele gider. Ayağın 0,26'sı dile gider. Sol/sağda sol el 0,77, sağ el 0,89.

Denek 2, 4, 5 ve 6 4 sınıfta 0,44–0,59 doğrulukta kalır. Denek 1, 3, 8 ve 9 0,75–0,80 arasındadır. Ayrıntı `results/final_T_to_E.csv`.

## İkincil LOSO

Seçimden sonra, dondurulmuş ayarla çalıştı. Diğer deneklerin T oturumu ile eğitim, tutulan deneğin E oturumu ile test. Seçimi değiştirmedi.

4 sınıf kappa 0,257 ± 0,240. Sol/sağ kappa 0,190 ± 0,220. Denekler arası aktarım, denek içi sonuçtan belirgin biçimde düşüktür. `results/loso_T_to_E.csv`.

## Öğrenme soruları

1. Neden kazanan, doğruluğa göre değil kappa ortalamasına göre seçildi?
2. 4 sınıfta Ledoit-Wolf ile deneysel kovaryansın kappa farkı 0,001 iken bu seçim ne kadar keskindir?
3. Nedensel filtrenin kenar payı neden kaydın başında aranır, epokun içinde değil?
4. Sol elin sağ ele karışması, ayak ile dilin karışmasından hangi bakımdan farklı bir hata türüdür?
5. LOSO düşüşü, denek içi T→E düşüşünden neden daha büyüktür?
