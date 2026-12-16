# turkish-ser: Türkçe konuşmadan duygu tanıma

Türkçe konuşma kayıtlarından duygu (Kızgın, Sakin, Mutlu, Üzgün) tahmini.
Üç yaklaşım aynı konuşmacıdan bağımsız test düzeninde karşılaştırıldı ve
en iyi model gerçek, müzikli dizi sahnelerinde ayrıca test edildi.

| Yaklaşım | Örnek yöntem | TurEV-DB macro-F1 |
| --- | --- | --- |
| Klasik akustik özellikler | eGeMAPS + SVM | 0.42 |
| Sıfırdan derin öğrenme | Log-mel + CNN-BiLSTM | 0.34 |
| Ön eğitimli model | Whisper-small (12. katman) + LogReg | **0.67** |
| Ön eğitimli + LoRA ince ayarı | Whisper-small + LoRA | 0.69 |

Referans (her kayda en sık sınıfı söylemek): 0.10. Tüm sonuçlar leave-one-speaker-out,
ses seviyesi ve konuşmacı normalizasyonlu.

## Veri

### TurEV-DB (eğitim ve ana değerlendirme)

[TurEV-DB](https://github.com/Xeonen/TurEV-DB) (Canpolat, Ormanoğlu, Zeyrek, SLTU 2020)

| | |
| --- | --- |
| Kayıt | 1.735 tek kelimelik kayıt (ortalama ~1 sn) |
| Konuşmacı | 6 oyuncu |
| Kelime | 82 |
| Duygular | Angry, Calm, Happy, Sad |
| Format | 44.1 kHz mono → 16 kHz'e çevrildi |
| Lisans | CC BY-NC-ND 4.0 (ses dosyaları repoda yok) |

Veri setini incelerken bulunan sorunlar ve alınan önlemler:

- **Konuşmacı 1157'de yalnızca Angry ve Sad var.** Bu konuşmacı yalnızca eğitimde
  kullanılır. Test edilseydi iki duygu hiç olmadığı için macro-F1 anlamsız çıkar ve
  bu katlama diğerleriyle karşılaştırılamazdı. Kayıtları eğitim için yine de değerli
  olduğundan veri setinden çıkarılmadı.
- **Konuşmacı 7895'te yalnızca 29 Happy kayıt var.** Sınıflar dengesiz olduğu için
  ana ölçüt doğruluk (accuracy) yerine her sınıfa eşit ağırlık veren macro-F1 ve UAR
  seçildi; sınıflandırıcılarda sınıf ağırlıkları dengelendi.
- **Aynı konuşmacının duygu oturumları arasında 20 dB'yi aşan kayıt seviyesi farkı var.**
  Model duygu yerine "kayıt ne kadar yüksek" bilgisini öğrenebilir (kısayol). Bu ölçüldü:
  eGeMAPS ile arousal tahmini 0.84'ten seviye normalizasyonu sonrası 0.71'e düştü,
  yani başarının bir kısmı kayıt seviyesinden geliyordu. Gerçek kayıtlarda mikrofon
  seviyesi her seferinde farklı olacağından tüm deneylerde kayıtlar aynı seviyeye
  (−25 dBFS) getirildi.

### Gerçek kayıt klipleri (test)

TurEV-DB'deki skorların gerçek konuşmaya taşınıp taşınmadığını görmek için YouTube'daki
Türkçe dizi sahnelerinden müzikli, iki konuşmacılı klipler alındı ve dinlenerek etiketlendi.
Telif nedeniyle ses dosyaları repoda değildir.

| Klip | Süre | İçerik | Puanlanan satır |
| --- | --- | --- | --- |
| tartisma1 | 37 sn | Kadın ve erkek tartışıyor | 12 (8 Kızgın, 4 Üzgün) |
| uzgun1 | 62 sn | Aynı iki kişi, üzgün sahne | 25 (Üzgün) |
| halit1 | 44 sn | Sakin başlayıp kızgına dönen konuşma | 23 (12 Kızgın, 11 Sakin) |

## Değerlendirme

### TurEV-DB: leave-one-speaker-out (LOSO)

Her katlamada bir konuşmacı testte, geri kalanlar eğitimde; model test
konuşmacısının sesini hiç görmez. Test konuşmacıları: 1234, 1358, 1984, 6783, 7895
(1157 yalnızca eğitimde), yani 5 katlama. Rastgele bölme yapılsaydı aynı kişinin
kayıtları hem eğitimde hem testte olur, model duyguyu değil kişinin sesini tanıyarak
yüksek skor alırdı. LOSO, modelin daha önce duymadığı birinde nasıl çalışacağını ölçer.

- Model ayarları (C, gamma, k vb.) yalnızca eğitim konuşmacılarıyla, konuşmacıya göre
  gruplanmış iç doğrulamayla (GroupKFold) seçildi; test konuşmacısı seçime karışmadı.
- **Ölçütler:** macro-F1 (ana ölçüt) ve UAR. İkisi de her duyguya eşit ağırlık verir,
  bu yüzden kalabalık sınıf skoru şişiremez. Ayrıca sınıf bazında recall ve
  karışıklık matrisi raporlandı.
- **Güvenilirlik:** konuşmacılar arası ortalama ± standart sapma ve %95 bootstrap
  güven aralığı. İki model arasındaki farkın şans olup olmadığı eşli bootstrap ile
  test edildi.
- **Referans:** her kayda en sık sınıfı söyleyen model (macro-F1 0.10).

### Gerçek kayıtlar: dev / test ayrımı

Aynı kliplerde hem yöntem seçip hem sonuç raporlamak skoru şişirir (seçilen yöntem
o kliplere uymuş olur). Bu yüzden klipler ikiye ayrıldı:

- **Dev seti:** yöntem denemeleri ve seçimler burada yapılır.
- **Test seti:** seçim dondurulduktan sonra **bir kez** çalıştırılır; raporlanan
  sonuç budur.

Etiketler modelin tahminleri görülmeden, yalnızca dinlenerek yapıldı. Her etiketli
zaman aralığı, onunla örtüşen 2 sn'lik pencerelerin süre ağırlıklı ortalamasıyla
tahmin edildi; hiçbir pencerenin kapsamadığı satır yanlış sayıldı. Referans olarak
"hep en sık sınıfı söyle" kuralı kullanıldı; bir yöntemin işe yaradığını söylemek
için bunu geçmesi gerekir.

Çalışma iki turda yürüdü:

1. **Birinci tur:** dev seti tartisma1 + uzgun1, test seti halit1. Dev setinde seçilen
   yöntem testte bir kez çalıştırıldı.
2. **İkinci tur:** dev setinde hiç Sakin örnek olmadığı, testte ise asıl hatanın Sakin
   sınıfında çıktığı görüldü. Sonuçları zaten görülmüş olan halit1 bu nedenle dev
   setine taşındı. Böylece dev seti üç klip ve 60 satır oldu (20 Kızgın, 11 Sakin,
   29 Üzgün). Bu turdaki denemeler (augmentation, normalizasyon varyantları) bu dev
   setinde değerlendirildi. halit1 artık test sayılmadığından, ikinci turun
   sonuçlarını tarafsız ölçmek için yeni, hiç kullanılmamış test klipleri gerekir.

## Yöntemler ve sonuçlar (TurEV-DB)

Tüm sonuçlar leave-one-speaker-out, ses seviyesi ve konuşmacı normalizasyonlu, macro-F1
(5 test konuşmacısının ortalaması ± standart sapma; köşeli parantez %95 bootstrap güven aralığı).

### 1. Ana karşılaştırma

| Yaklaşım | Özellik | Model | Macro-F1 |
| --- | --- | --- | --- |
| Referans | – | En sık sınıf | 0.10 |
| Klasik | eGeMAPS (88) | SVM | 0.42 ± 0.12 [0.40, 0.44] |
| Klasik | ComParE (6.373) + genişletilmiş MFCC | Lojistik regresyon | 0.48 ± 0.09 [0.47, 0.51] |
| Sıfırdan derin öğrenme | Log-mel spektrogram | CNN-BiLSTM (5 tohum, mixup) | 0.34 ± 0.17 |
| Sıfırdan derin öğrenme | eGeMAPS zaman serisi | BiGRU | 0.31 ± 0.14 |
| Ön eğitimli model | emotion2vec | Lojistik regresyon | 0.52 ± 0.05 [0.51, 0.55] |
| Ön eğitimli model | WavLM-base-plus, 6. katman | Lojistik regresyon | 0.61 |
| Ön eğitimli model | **Whisper-small, 12. katman** | Lojistik regresyon | **0.67 ± 0.09 [0.66, 0.70]** |
| Ön eğitimli + ince ayar | Whisper-small + LoRA | Lojistik regresyon | 0.69 ± 0.10 |

- Klasik yöntemin tavanı ~0.48. Özellik seçimi, gradient boosting ve model birleştirme
  ek kazanç sağlamadı; 6 konuşmacılık veride basit doğrusal model daha iyi genelliyor.
- Sıfırdan eğitilen ağlar en kötü sonucu verdi: veri bu modelleri eğitmeye yetmiyor.
- Türkçe görmüş ön eğitimli model (Whisper) en iyisi.
- emotion2vec+ (0.75) **geçersiz sayıldı**: ön eğitim verisinde TurEV-DB de var.

### 2. Konuşmacı normalizasyonunun etkisi

Sesin bir özelliği (perde, ses yüksekliği) tek başına değil, o kişinin kendi normaline
göre anlam kazanır. Normal perdesi 220 Hz olan biri için 180 Hz düşüktür (sakin/üzgün
işareti), 120 Hz olan biri için çok yüksektir (heyecan işareti). Bu yüzden her özellik
kişinin kendi kayıtlarıyla z-skora çevrilir: (değer − kişinin ortalaması) ÷ kişinin
standart sapması.

| | eGeMAPS + SVM | Whisper@12 + LogReg |
| --- | --- | --- |
| Konuşmacı normalizasyonu yok | 0.27 | 0.57 |
| Konuşmacı normalizasyonu var | **0.42** | **0.67** |

Kişinin "normali" kaç kayıttan hesaplanmalı (emotion2vec, rastgele seçilen referans kayıtlar):

| Referans | Macro-F1 |
| --- | --- |
| Normalizasyon yok | 0.41 |
| 5 kayıt (~5 sn) | 0.46–0.48 |
| 20 kayıt (~20 sn) | 0.49–0.51 |
| Tüm kayıtlar (üst sınır) | 0.52 |

Kazancın çoğu için yaklaşık 20 saniyelik konuşma yeterli (ör. bir çağrının ilk 20–30
saniyesi). Referans tek bir duyguya yığılırsa kazanç azalır (Whisper: 0.67 → 0.61);
gerçek kayıtlarda bu etki çok daha belirgin (bkz. Gerçek kayıt akışı).

### 3. Duyguların ses izi (eGeMAPS)

![eGeMAPS duygu profili](docs/img/egemaps_profile.png)

Değerler konuşmacı içi z-skoru (0 = kişinin ortalaması).

- **Kızgın:** gergin ve parlak ses (alfa oranı ↑, Hammarberg ↓, spektral akı ↑), düşük HNR (pürüzlü ses).
- **Mutlu:** yüksek perde, ses yüksekliği çok dalgalı.
- **Üzgün:** monoton ses yüksekliği, nefesli ve yumuşak ses (HNR ↑, Hammarberg ↑).
- **Sakin:** çoğu özellik kişinin ortalamasına yakın; Üzgün'den ayıran net bir iz yok.

![Özellik grubu önemi](docs/img/group_importance.png)

En önemli gruplar ses yüksekliği dinamiği ve perde; bunlar enerji seviyesini (arousal)
iyi ayırıyor. Olumlu/olumsuz ayrımına (valence) hiçbir grup belirgin katkı yapmıyor.

### 4. Hangi duygular karışıyor (Whisper@12)

Satır: gerçek duygu, sütun: tahmin (satır yüzdesi).

| | Kızgın | Sakin | Mutlu | Üzgün |
| --- | --- | --- | --- | --- |
| **Kızgın** | **84** | 9 | 4 | 3 |
| **Sakin** | 11 | **47** | 7 | 35 |
| **Mutlu** | 9 | 7 | **79** | 5 |
| **Üzgün** | 4 | 29 | 3 | **63** |

Asıl hata Sakin ↔ Üzgün karışıklığı: ikisi de düşük enerjili, farkları valence'ta.
Bu karışıklık gerçek kayıtlarda daha da büyüdü.

### 5. Katman taraması (Whisper-small)

![Whisper katman taraması](docs/img/whisper_layers.png)

Her katmanın çıktısı üzerine ayrı bir lojistik regresyon eğitildi. Duygu bilgisi derin
katmanlara doğru artıyor ve 7. katmandan sonra yaklaşık 0.67'de sabitleniyor; en iyi
12. katman. WavLM'de en iyi katman 6.

### 6. Sağlamlık testleri

| Test | eGeMAPS + SVM | Whisper@12 |
| --- | --- | --- |
| Normal | 0.42 | 0.67 |
| Hiç görmediği kelimeler (test kelimeleri eğitimde yok) | 0.42 | 0.63 |
| Telefon kanalı (8 kHz, 300–3400 Hz, μ-law; eğitim temiz + telefon) | 0.41 | 0.61 |
| Referans yalnızca 20 kayıt, tek duyguya yığılı | – | 0.61 |
| Arousal UAR (Kızgın/Mutlu ↔ Sakin/Üzgün) | 0.69 | **0.88** |
| Valence UAR (Mutlu/Sakin ↔ Kızgın/Üzgün) | 0.57 | 0.73 |

- Model kelimeleri ezberlemiyor: görülmemiş kelimelerde düşüş küçük.
- Telefon kanalında, eğitime telefon sesi de eklenince kayıp ~6 puanda kalıyor.
- Enerji seviyesi (arousal) olumlu/olumsuz ayrımından (valence) belirgin şekilde kolay.

### 7. İngilizce modeller ve ince ayar

Hocanın sorusu: İngilizce eğitilmiş bir model Türkçe veriyle ince ayarlanabilir mi?

| Model | Zero-shot | Donmuş + LogReg | İnce ayar |
| --- | --- | --- | --- |
| wav2vec2-base-superb-er (İngilizce duygu, IEMOCAP) | 0.19 | 0.55 (4. katman) | – |
| HuBERT-large-superb-er (İngilizce duygu, IEMOCAP) | 0.26 | 0.56 (12. katman) | – |
| audEERING wav2vec2-large-robust (İngilizce duygu, MSP-Podcast) | – | 0.62 (6. katman) | LoRA: *sürüyor* |
| Whisper-small (çok dilli, Türkçe görmüş, duygu eğitimi yok) | – | **0.67** | LoRA: 0.69 |

- **Zero-shot:** İngilizce modelin kendi etiketleri Türkçede neredeyse işe yaramıyor (0.19–0.26).
- **Donmuş + LogReg:** Modelin iç temsili üzerine sınıflandırıcı eğitmek büyük fark yaratıyor (0.55–0.62).
- **Türkçe görmek, İngilizce duygu eğitiminden daha önemli:** Duygu için hiç eğitilmemiş
  ama Türkçe görmüş Whisper, İngilizce duygu modellerini geçiyor.

**Whisper ince ayar denemeleri:**

| Yöntem | Ayar | Macro-F1 |
| --- | --- | --- |
| Donmuş (referans) | – | 0.67 |
| Üst katmanları açarak | üst 2 katman, pencere 2.5 sn | 0.55 |
| LoRA, konuşmacı normalizasyonlu | r = 8, 12 katmanın q/v projeksiyonları, 30 sn pencere, 6 epoch | **0.69** |
| LoRA, normalizasyonsuz | aynı | 0.51 (donmuş: 0.57) |

- Whisper'ın girişini 2.5 saniyeye kısaltmak temsili bozdu; LoRA'da orijinal 30 sn korundu.
- LoRA konuşmacı normalizasyonlu sonucu biraz artırdı (+0.015, katmanlar arası std ~0.10),
  normalizasyonsuz sonucu düşürdü. En iyi epoch çoğunlukla 1–2: model eğitim
  konuşmacılarına hızla uyum sağlıyor.
- Sonuç: ince ayar teknik olarak yapılabiliyor, ama 6 konuşmacılık veriyle donmuş
  modele göre anlamlı bir kazanç sağlamıyor; asıl darboğaz veri miktarı.

## Gerçek kayıt akışı

TurEV-DB'de eğitilen model, YouTube'daki müzikli ve iki konuşmacılı dizi sahnelerinde
aşağıdaki adımlarla çalıştırıldı. Son hâli tek komuttur: `scripts/analyze.py`.

### 1. Kesit indirme
`yt-dlp` ile videonun yalnızca istenen zaman aralığı WAV olarak indirildi; ses
TurEV-DB ile aynı formata (16 kHz mono) çevrildi.

### 2. Konuşmacı ayrımı (diarization)
"Kim ne zaman konuştu" sorusunu cevaplar. İki yöntem karşılaştırıldı (tartisma1,
etiketli tek-konuşmacılı sürenin doğru kişiye verilen payı):

| Yöntem | İçerik | Ham ses | Müziksiz ses |
| --- | --- | --- | --- |
| **pyannote community-1** | segmentasyon + konuşmacı embedding + VBx kümeleme | **%93** | %83 |
| sherpa-onnx | pyannote segmentation-3.0 + ERes2Net embedding + hızlı kümeleme | %83 | %83 |

Konuşmacı sayısı (2) verildi; verilmediğinde pyannote müzikli seste iki kişiyi tek
kişi saydı. 6 GB GPU'da bellek taşmasın diye pyannote'un batch boyutu 8'e indirildi.

### 3. Müzik ayırma
Demucs (htdemucs) sesi kaynaklarına ayırır; yalnızca konuşma ("vocals") kanalı
alınır. Çıktı orijinal sesle aynı uzunluktadır, böylece diarization zamanları
geçerli kalır. Müzik ayırma duygu tahminine yaradı (doğruluk 0.58 → 0.67),
konuşmacı ayrımına yaramadı (%93 → %83). Bu yüzden **diarization ham seste, duygu
tahmini müziksiz seste** yapılır.

### 4. Parçalara bölme
Üç yöntem karşılaştırıldı:

- **Sabit pencere:** 2 sn pencere, 1 sn kaydırma, konuşmacı ayrımı kullanılmaz.
- **Diarization sıraları:** en fazla 3 sn'lik parçalar; iki kişinin aynı anda
  konuştuğu kısımlar atlanır.
- **Etiket sınırları:** yalnızca karşılaştırma için (gerçek sistemde bu bilgi yoktur).

Her parçada sessizlik kontrolü yapılır; sessiz ya da çok kısa (< 0.15 sn konuşma)
parçalar atlanır.

### 5. Duygu modeli
- **Ana model:** Whisper-small 12. katman + lojistik regresyon, TurEV-DB'nin tamamıyla eğitildi.
- **Karşılaştırma:** el yapımı özellik modeli (ComParE + genişletilmiş MFCC + lojistik regresyon).

### 6. Normalizasyon seçenekleri
- **Global:** konuşmacı normalizasyonu yok.
- **Diarization konuşmacılarıyla:** her konuşmacı kendi parçalarıyla z-skora çevrilir.
- **Gerçek konuşmacılarla (oracle):** aynısı, etiketlerdeki gerçek konuşmacılarla.

### 7. Puanlama
Etiketli her zaman aralığı, onunla örtüşen parçaların süre ağırlıklı ortalama
olasılığıyla tahmin edilir. Doğruluk, macro-F1, sınıf bazında recall ve enerji
seviyesi (arousal: Kızgın/Mutlu = yüksek, Sakin/Üzgün = düşük) doğruluğu
hesaplanır (`scripts/eval_testset.py`).

### 8. Etiketleme
`scripts/make_labels.py` diarization'dan bir taslak etiket dosyası ve her konuşma
sırası için ayrı bir WAV üretir; duygu tahmini yapmaz. Etiketler bu parçalar
dinlenerek, model tahminleri görülmeden girildi.

### 9. İkinci turda denenenler (dev setinde)
- **Augmentation:** TurEV-DB'den aynı kişi ve duygudaki kelimeler birleştirilerek
  ~2 sn'lik örnekler üretildi; gürültü, oda yankısı ve TV tipi ses sıkıştırması
  eklendi, hepsi Demucs'tan geçirildi.
- **Yumuşatılmış konuşmacı normalizasyonu (shrinkage):** kişinin istatistikleri
  eğitim verisinin ortalamasına doğru çekildi.
- **Hiyerarşik karar:** enerji seviyesi global modelden, Sakin/Üzgün ayrımı konuşmacı
  normalizasyonlu modelden alındı.

### Sonuçlar

**Birinci tur, dev seti** (tartisma1 + uzgun1; 37 satır: 8 Kızgın, 29 Üzgün):

| Model | Ses | Parçalama | Normalizasyon | Doğruluk | Macro-F1 |
| --- | --- | --- | --- | --- | --- |
| Whisper@12 | müziksiz | pencere | global | **0.89** | **0.85** |
| Whisper@12 | ham | pencere | global | 0.86 | 0.82 |
| Whisper@12 | ham | etiket | global | 0.76 | 0.75 |
| Whisper@12 | müziksiz | etiket | global | 0.73 | 0.73 |
| Whisper@12 | ham | diarization | global | 0.73 | 0.70 |
| Whisper@12 | müziksiz | diarization | global | 0.70 | 0.69 |
| Whisper@12 | müziksiz | etiket | oracle | 0.24 | 0.29 |
| Whisper@12 | müziksiz | diarization | diarization konuşmacıları | 0.19 | 0.18 |
| ComParE + MFCC | ham | pencere | global | 0.78 | 0.44 |
| *hep "Üzgün"* | – | – | – | 0.78 | 0.44 |

Seçilen yöntem: **Whisper@12 + müziksiz ses + 2 sn pencere + global model.**

**Birinci tur, test seti** (halit1; 23 satır: 12 Kızgın, 11 Sakin), seçilen yöntem bir kez:

| Ölçüt | Seçilen yöntem | *hep "Kızgın"* |
| --- | --- | --- |
| 4 sınıf doğruluk | 0.26 | 0.52 |
| 4 sınıf macro-F1 | 0.33 | 0.34 |
| Sakin recall | 0.00 | – |
| Arousal doğruluk | **0.78** | – |
| Arousal UAR | **0.79** | – |

Dev setinde 0.85 olan macro-F1 testte 0.33'e düştü: model sakin konuşmanın hiçbirine
"Sakin" demedi, hepsini "Üzgün" sandı. Enerji seviyesi (arousal) ise tutarlı kaldı.
Bu klipte konuşmacı normalizasyonlu varyantlar 4 sınıfta daha iyiydi (macro-F1
0.49–0.65), çünkü iki kişinin de hem sakin hem kızgın konuşması vardı.

**İkinci tur, dev seti** (tartisma1 + uzgun1 + halit1; 60 satır: 20 Kızgın, 11 Sakin, 29 Üzgün):

| Model (müziksiz, pencere, global) | Doğruluk | Macro-F1 | Arousal doğruluk | Sakin recall |
| --- | --- | --- | --- | --- |
| Whisper@12 | **0.65** | **0.49** | **0.85** | 0.00 |
| Whisper@12, augmentation ile eğitilmiş | 0.58 | 0.43 | 0.83 | 0.00 |
| *hep "Üzgün"* | 0.48 | 0.22 | 0.67 | 0.00 |

| Karar yöntemi (Whisper@12, pencere) | Doğruluk | Macro-F1 | Arousal | Kızgın / Sakin / Üzgün recall |
| --- | --- | --- | --- | --- |
| Global | 0.65 | 0.49 | 0.85 | 0.65 / 0.00 / 0.90 |
| Konuşmacı normalizasyonu | 0.43 | 0.46 | 0.77 | 0.60 / 0.45 / 0.31 |
| Shrinkage (k = 10) | 0.50 | 0.49 | 0.80 | 0.75 / 0.27 / 0.41 |
| Hiyerarşik | 0.50 | 0.49 | 0.85 | 0.75 / 0.36 / 0.38 |

Augmentation işe yaramadı. Sakin'i bulan her karar yöntemi bunu Üzgün'ü kaybederek
yaptı; hiçbiri global modeli anlamlı biçimde geçemedi.

## Proje yapısı

```
turkish-ser/
├── configs/            # veri seti ve deney ayarları (YAML)
├── scripts/            # çalıştırılabilir adımlar
├── src/ser/            # ortak kod (pip install -e . ile kurulur)
│   ├── audio.py        # ses okuma, yeniden örnekleme, seviye normalizasyonu
│   ├── dataset.py      # manifest ve split okuma
│   ├── features.py     # eGeMAPS, MFCC istatistikleri, emotion2vec
│   ├── classifiers.py  # duygu başına GMM sınıflandırıcı
│   ├── models.py       # CNN-BiLSTM, LLD BiGRU / 1D-CNN, Whisper ve wav2vec2/HuBERT ince ayarı
│   ├── nn_train.py     # sinir ağları için ortak LOSO eğitim döngüsü
│   ├── nn_cli.py       # sinir ağı scriptlerinin ortak argümanları
│   ├── tasks.py        # emotion4, arousal, valence etiket eşlemeleri
│   ├── metrics.py      # Macro-F1, UAR, karışıklık matrisi, bootstrap CI
│   └── results.py      # tüm deneyler için ortak sonuç kaydı
├── data/               # yerel, git'e girmez
└── results/            # yerel, git'e girmez
```

## Kurulum

```powershell
git clone https://github.com/esmamanti/turkish-ser.git
cd turkish-ser
git clone https://github.com/Xeonen/TurEV-DB.git data\raw\turev-db
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Kullanım

```powershell
python scripts\prepare_turev.py      # manifest, 16 kHz kopya, LOSO split
python scripts\inspect_dataset.py    # akustik inceleme (isteğe bağlı)

# Özellikler bir kez çıkarılır, data\features\ altına kaydedilir
python scripts\extract_features.py --feature egemaps
python scripts\extract_features.py --feature egemaps --loudness-norm

# Leave-one-speaker-out eğitim + değerlendirme, sonuçlar results\ altına
python scripts\train_eval.py --feature egemaps --model majority
python scripts\train_eval.py --feature egemaps --model svm
python scripts\train_eval.py --feature egemaps --model svm --loudness-norm
python scripts\train_eval.py --feature egemaps --model svm --speaker-norm   # konuşmacı içi z-skor
```

Derin modeller (emotion2vec, CNN-BiLSTM) için ek paketler; model önbelleği D'de:

```powershell
pip install -e .[deep]
$env:HF_HOME = "D:\hf_cache"
python scripts\extract_features.py --feature emotion2vec
python scripts\train_eval.py --feature emotion2vec --model logreg

python scripts\train_cnn.py                  # log-mel + CNN-BiLSTM
python scripts\train_cnn.py --loudness-norm

python scripts\compare.py                    # results\summary.csv + confusion_matrices.png

# Füzyon: erken (özellikleri birleştir) ve geç (olasılıkları ortala)
python scripts\train_eval.py --feature egemaps,emotion2vec --model logreg --loudness-norm --speaker-norm
python scripts\train_eval.py --feature egemaps,emotion2vec --model svm,logreg --fusion late --loudness-norm --speaker-norm

# Görülmemiş kelime testi: aynı test kayıtları, test kelimeleri eğitimde var / yok
python scripts\train_eval.py --feature emotion2vec --model logreg --speaker-norm --word-holdout 5 --word-holdout-mode seen
python scripts\train_eval.py --feature emotion2vec --model logreg --speaker-norm --word-holdout 5 --word-holdout-mode unseen

# Telefon kanalı: 8 kHz, 300-3400 Hz, G.711 mu-law, 25 dB SNR gürültü
python scripts\extract_features.py --feature emotion2vec --channel telephone
python scripts\train_eval.py --feature emotion2vec --model logreg --speaker-norm --train-channel clean --test-channel telephone

# Klasik yaklaşım: farklı sınıflandırıcılar, MFCC baseline'ı ve özellik analizi
python scripts\extract_features.py --feature mfcc --loudness-norm
python scripts\train_eval.py --feature egemaps --model knn --loudness-norm --speaker-norm   # svm, knn, rf, gmm, logreg
python scripts\analyze_features.py          # results\analysis\egemaps_profile.png, group_importance.png

# Ön eğitimli modeller: emotion2vec+, WavLM, Whisper (katman bazında)
python scripts\zero_shot_e2v.py --model-id emotion2vec/emotion2vec_plus_large   # eğitimsiz test
python scripts\extract_features.py --feature emotion2vec_plus_large --loudness-norm
python scripts\extract_features.py --feature whisper_small --loudness-norm       # (n, katman, boyut)
python scripts\layer_probe.py --feature whisper_small --loudness-norm --speaker-norm
python scripts\train_eval.py --feature whisper_small@8 --model logreg --loudness-norm --speaker-norm

# Sinir ağları (ortak eğitim döngüsü: src/ser/nn_train.py)
python scripts\train_cnn.py --loudness-norm --speaker-norm --seeds 0 1 2 3 4 --mixup 0.4   # log-mel CNN-BiLSTM
python scripts\train_seq.py --model gru --loudness-norm --speaker-norm                    # eGeMAPS LLD + BiGRU
python scripts\train_seq.py --model cnn1d --loudness-norm --speaker-norm                  # eGeMAPS LLD + 1D-CNN
python scripts\finetune_hf.py --model-id openai/whisper-small --train-layers 2 --loudness-norm   # GPU önerilir

# İngilizce duygu modelleri -> Türkçe (diller arası transfer)
python scripts\zero_shot_hf.py --model-id superb/wav2vec2-base-superb-er                  # eğitimsiz
python scripts\extract_features.py --feature hubert_large_superb_er --loudness-norm --device cuda
python scripts\layer_probe.py --feature hubert_large_superb_er --loudness-norm --speaker-norm
python scripts\finetune_hf.py --model-id superb/hubert-large-superb-er --train-layers 2 --loudness-norm

# İkili görevler: arousal (High/Low), valence (Positive/Negative)
python scripts\train_eval.py --feature emotion2vec --model logreg --speaker-norm --task arousal
python scripts\compare.py --task arousal
```

`prepare_turev.py` şunları üretir:

```
data/processed/turev_16k/<Duygu>/<konuşmacı>_<kelime>.wav
data/manifests/turev.csv               # path, speaker, label, word, duration
data/manifests/splits/turev_loso.json  # 5 fold
```

## Tahmin (demo)

Son modeli tüm konuşmacılarla bir kez eğitip yeni WAV dosyalarında duygu tahmini alır:

```
python scripts/predict.py train --feature whisper_small@12      # veya compare,mfcc_ext
python scripts/predict.py predict kayit.wav --device cuda
python scripts/predict.py predict "kayitlarim/*.wav" --ref-dir kayitlarim
```

Çok konuşmacılı kayıtta önce `python scripts/diarize.py kayit.wav --num-speakers 2` ile
konuşmacılar ayrılır (pyannote segmentation-3.0, sherpa-onnx; `pip install -e .[diar]`). Diarization çıktısı (RTTM) verilirse (`--rttm sahne.rttm`) tahmin konuşmacı
sırası bazında yapılır, her konuşmacı kendi konuşmalarıyla normalize edilir ve üst üste
konuşulan kısımlar atlanır. `--ref-dir` aynı konuşmacının başka kayıtlarını (tercihen 20+) verir ve konuşmacı
normalizasyonlu modeli açar; verilmezse daha az isabetli global model kullanılır.
Sessiz veya çok kısa dosyalara tahmin yapılmaz. Modeller TurEV-DB'deki tek kelimelik
oyunculu kayıtlarla eğitildiği için doğal, uzun konuşmada sonuçlar yalnızca fikir verir.

