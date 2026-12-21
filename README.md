# turkish-ser: Türkçe konuşmadan duygu tanıma

Türkçe konuşma kayıtlarından duygu (Kızgın, Sakin, Mutlu, Üzgün) tahmini. Üç farklı
eğitim yaklaşımı aynı test düzeninde karşılaştırıldı ve en iyi model gerçek, müzikli
dizi sahnelerinde test edildi.

## 1. Veri seti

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
  Bunun için ses seviyesi normalizasyonu yapıldı (bkz. Normalizasyon).

**Değerlendirme: leave-one-speaker-out (LOSO).** Her katlamada bir konuşmacı testte,
geri kalanlar eğitimde; model test konuşmacısının sesini hiç görmez. Test
konuşmacıları 1234, 1358, 1984, 6783, 7895 (5 katlama). Sonuçlar 5 konuşmacının
ortalaması ± standart sapma, macro-F1.

## 2. Normalizasyon

### Ses seviyesi normalizasyonu

Aynı konuşmacının duygu oturumları farklı mikrofon seviyesinde kaydedilmiş. Model
duygu yerine "kayıt ne kadar yüksek" bilgisini öğrenebilir (kısayol). Bu ölçüldü:
eGeMAPS ile enerji seviyesi (arousal) tahmini 0.84'ten seviye normalizasyonu sonrası
0.71'e düştü, yani başarının bir kısmı kayıt seviyesinden geliyordu. Gerçek kayıtlarda
mikrofon seviyesi her seferinde farklı olacağından tüm kayıtlar aynı seviyeye
(−25 dBFS) getirildi.

### Konuşmacı normalizasyonu

Sesin bir özelliği (F0, ses yüksekliği) tek başına değil, o kişinin kendi normaline
göre anlam kazanır. Normal F0'ı 220 Hz olan biri için 180 Hz düşüktür (sakin/üzgün
işareti), 120 Hz olan biri için çok yüksektir (heyecan işareti). Bu yüzden her özellik
kişinin kendi kayıtlarıyla z-skora çevrilir:

```
z = (değer − kişinin ortalaması) ÷ kişinin standart sapması
```

| | eGeMAPS + SVM | Whisper + LogReg |
| --- | --- | --- |
| Konuşmacı normalizasyonu yok | 0.27 | 0.57 |
| Konuşmacı normalizasyonu var | **0.42** | **0.67** |

Kişinin "normali" kaç kayıttan hesaplanmalı (emotion2vec, rastgele referans kayıtlar):

| Referans | Macro-F1 |
| --- | --- |
| Normalizasyon yok | 0.41 |
| 5 kayıt (~5 sn) | 0.46–0.48 |
| 20 kayıt (~20 sn) | 0.49–0.51 |
| Tüm kayıtlar (üst sınır) | 0.52 |

Kazancın çoğu için yaklaşık 20 saniyelik konuşma yeterli (ör. bir çağrının ilk 20–30
saniyesi). Ancak referans tek bir duyguya yığılırsa normalizasyon zarar verebilir
(bkz. Test).

## 3. Üç eğitim yaklaşımı

| Yaklaşım | Özellik | Model | Macro-F1 |
| --- | --- | --- | --- |
| Referans | – | Her kayda en sık sınıf | 0.10 |
| **Klasik** | eGeMAPS (88 akustik özellik) | SVM | 0.42 ± 0.12 |
| | ComParE (6.373) + genişletilmiş MFCC | Lojistik regresyon | 0.48 ± 0.09 |
| **Sıfırdan derin öğrenme** | Log-mel spektrogram | CNN-BiLSTM | 0.34 ± 0.17 |
| | eGeMAPS zaman serisi | BiGRU | 0.31 ± 0.14 |
| **Ön eğitimli model** | emotion2vec | Lojistik regresyon | 0.52 ± 0.05 |
| | WavLM-base-plus (6. katman) | Lojistik regresyon | 0.61 ± 0.04 |
| | **Whisper-small (12. katman)** | Lojistik regresyon | **0.67 ± 0.09** |

Denenen tüm modellerin ayrıntılı karşılaştırması (aynı LOSO düzeni, ses seviyesi ve
konuşmacı normalizasyonlu):

| Yaklaşım | Özellik | Sınıflandırıcı / model | Macro-F1 |
| --- | --- | --- | --- |
| Klasik | eGeMAPS | SVM | 0.42 ± 0.12 |
| Klasik | eGeMAPS | Lojistik regresyon | 0.41 ± 0.13 |
| Klasik | eGeMAPS | kNN | 0.41 ± 0.10 |
| Klasik | eGeMAPS | Random Forest | 0.40 ± 0.10 |
| Klasik | eGeMAPS | GMM | 0.31 ± 0.06 |
| Klasik | MFCC istatistikleri | SVM | 0.41 ± 0.08 |
| Klasik | ComParE + genişletilmiş MFCC | Lojistik regresyon | 0.48 ± 0.09 |
| Sıfırdan derin öğrenme | Log-mel spektrogram | CNN-BiLSTM | 0.31 ± 0.13 |
| Sıfırdan derin öğrenme | Log-mel spektrogram | CNN-BiLSTM (5 tohum + mixup) | 0.34 ± 0.17 |
| Sıfırdan derin öğrenme | eGeMAPS zaman serisi | BiGRU (5 tohum) | 0.31 ± 0.14 |
| Sıfırdan derin öğrenme | eGeMAPS zaman serisi | 1D-CNN (5 tohum) | 0.30 ± 0.14 |
| Ön eğitimli | emotion2vec | Lojistik regresyon | 0.52 ± 0.05 |
| Ön eğitimli | eGeMAPS + emotion2vec (birleştirme) | Lojistik regresyon | 0.55 ± 0.06 |
| Ön eğitimli | WavLM-base-plus (6. katman) | Lojistik regresyon | 0.61 ± 0.04 |
| Ön eğitimli | Whisper-small (12. katman) | Lojistik regresyon | **0.67 ± 0.09** |
| Ön eğitimli | eGeMAPS + Whisper (birleştirme) | Lojistik regresyon | 0.66 ± 0.11 |
| ~~Ön eğitimli~~ | ~~emotion2vec+ large~~ | ~~Lojistik regresyon~~ | ~~0.75~~ (geçersiz) |

- Klasik yöntemde sınıflandırıcı seçimi az fark yaratıyor (GMM hariç 0.40–0.42);
  belirleyici olan özellik seti.
- eGeMAPS'i emotion2vec ile birleştirmek az da olsa kazanç sağladı (0.52 → 0.55),
  Whisper ile birleştirmek sağlamadı: Whisper'ın temsili bu bilgiyi zaten içeriyor.
- **emotion2vec+ (0.75, geçersiz):** duygu etiketli EmoBox koleksiyonuyla ince ayarlanmış;
  bu koleksiyonda TurEV-DB de var, yani test konuşmacılarını etiketleriyle önceden görmüş.
- **emotion2vec (0.52):** etiketsiz duygu verisiyle önceden eğitilmiş; TurEV-DB'yi görmemiş,
  temiz model.

### Klasik yaklaşım

Ses 10 ms'lik karelere bölünür; her karede F0, ses yüksekliği, ses kalitesi
(jitter, shimmer, HNR) ve spektral ölçümler alınır, kayıt boyunca istatistikleri
çıkarılır. eGeMAPS bu amaçla önerilmiş standart 88 özelliklik settir (Eyben vd. 2016).
SVM, lojistik regresyon, kNN, Random Forest ve GMM denendi (0.31–0.42). Özellik
seçimi, gradient boosting ve model birleştirme ek kazanç sağlamadı.

Duyguların ses izi (kişinin kendi normaline göre):

| | F0 (ses inceliği) | Ses dalgalanması | Ses netliği (HNR) | Gerginlik / parlaklık | Kısaca |
| --- | --- | --- | --- | --- | --- |
| **Kızgın** | ↓ | – | ↓↓ | ↑↑ | Gergin, sert, pürüzlü ses |
| **Mutlu** | ↑↑ | ↑↑ | ↑ | – | Yüksek, canlı, iniş çıkışlı ses |
| **Üzgün** | ↑ | ↓↓ | ↑ | ↓ | Düz, yumuşak, nefesli ses |
| **Sakin** | ↓ | – | – | ↓ | Kişinin normaline en yakın, hafif yumuşak |

↑↑ / ↓↓ = belirgin artış / azalış, ↑ / ↓ = hafif, – = değişmiyor. Sakin ve Üzgün'ün
izleri birbirine yakın (ikisi de yumuşak ve düşük enerjili); modellerin en çok bu
ikisini karıştırması bundan.

![Özellik grubu önemi](docs/img/group_importance.png)

Grafik, modelin karar verirken hangi ses özelliklerine güvendiğini gösterir. Bir özellik
grubunun değerleri test kayıtları arasında rastgele karıştırılır ve skordaki düşüşe bakılır:
skor çok düşüyorsa model o gruba çok güveniyordur.

- **Mavi çubuk:** o grup karıştırılınca macro-F1'deki ortalama düşüş (5 test konuşmacısının
  ortalaması). Çubuk ne kadar uzunsa grup o kadar önemli.
- **Siyah çizgi:** düşüşün konuşmacıdan konuşmacıya ne kadar değiştiği (standart sapma).
  Uzun çizgi, grubun bazı kişilerde çok bazılarında az önemli olduğunu gösterir.
- Sıfırın solundaki (negatif) değerler, karıştırınca skorun değişmediğini, yani o grubun
  bilgi taşımadığını gösterir; aradaki küçük fark rastlantısaldır.

En önemli gruplar ses yüksekliği dinamiği ve F0; bunlar enerji seviyesini (arousal)
iyi ayırıyor. Olumlu/olumsuz ayrımına (valence) hiçbir grup belirgin katkı yapmıyor.

### Sıfırdan derin öğrenme

Log-mel spektrogram üzerinde CNN-BiLSTM ve eGeMAPS zaman serisi üzerinde BiGRU /
1D-CNN eğitildi (SpecAugment, mixup, 5 tohumlu ensemble). En kötü sonucu bu yaklaşım
verdi (0.30–0.34): 6 konuşmacılık veri, bu modelleri sıfırdan eğitmeye yetmiyor.

### Ön eğitimli model

Büyük ses verisiyle önceden eğitilmiş modellerin kendisi eğitilmedi (donmuş kaldı);
yalnızca iç temsillerinin üzerine bir sınıflandırıcı eğitildi:

1. Kayıt 16 kHz'e çevrilip ses seviyesi eşitlenir.
2. Kayıt modelden geçirilir; her katmanın çıktısının gerçek ses kısmı üzerinden ortalaması
   alınır (Whisper 30 sn giriş beklediği için kayıt sıfırla doldurulur, dolgu ortalamaya
   katılmaz). Sonuç: her kayıt için katman başına 768 sayılık bir vektör.
3. Vektörler konuşmacı normalizasyonuyla z-skora çevrilir.
4. Üzerine lojistik regresyon eğitilir (sınıf ağırlıkları dengeli, ayarlar iç çapraz
   doğrulamayla seçildi).

Whisper bir konuşma tanıma modelidir, kendisi duygu tahmini yapmaz. Ancak konuşmayı doğru
yazıya çevirmek için tonlama, vurgu ve ses tınısı bilgisini de işler; duygu tahmini bu
temsilin üzerine TurEV-DB ile eğitilen sınıflandırıcıdan gelir.

**Neden bu yöntem ve neden Whisper:** Büyük ses modellerinin iç temsili üzerine basit bir
sınıflandırıcı eğitmek, alanın güncel standart yöntemidir (emotion2vec makalesi de böyle
değerlendirir). Türkçe az kaynaklı bir dil olduğundan, Türkçe de görmüş çok dilli bir
modelin daha iyi olacağı düşünüldü; Whisper 60'tan fazla dille eğitilmiştir. Whisper'ın
encoder'ı duygu tanımada (ör. Farsça) kullanılmış ve gürültüye dayanıklılığıyla bilinir.

Duygu bilgisi her katmanda aynı yoğunlukta olmadığı için her katman ayrı denendi:

![Whisper katman taraması](docs/img/whisper_layers.png)

Whisper'da duygu bilgisi derin katmanlara doğru artıyor, 7. katmandan sonra ~0.67'de
sabitleniyor; en iyisi 12. katman.

![WavLM katman taraması](docs/img/wavlm_layers.png)

WavLM'de ise duygu bilgisi 6. katmanda zirve yapıyor (0.61), sonra düşüyor (12. katman 0.52):
üst katmanlar modelin kendi eğitim görevine özelleşip duygu bilgisini kaybediyor. Grafiklerde
nokta 5 test konuşmacısının ortalaması, dikey çizgi konuşmacılar arası standart sapma.

Türkçe görmüş Whisper, duygu için eğitilmiş İngilizce modelleri de geçti (0.55–0.56).


Whisper'da hangi duygular karışıyor (satır: gerçek, sütun: tahmin, %):

| | Kızgın | Sakin | Mutlu | Üzgün |
| --- | --- | --- | --- | --- |
| **Kızgın** | **84** | 9 | 4 | 3 |
| **Sakin** | 11 | **47** | 7 | 35 |
| **Mutlu** | 9 | 7 | **79** | 5 |
| **Üzgün** | 4 | 29 | 3 | **63** |

Asıl hata Sakin ↔ Üzgün karışıklığı: ikisi de düşük enerjili, farkları valence'ta.

## 4. Test: gerçek kayıtlar

TurEV-DB'deki skorların gerçek konuşmaya taşınıp taşınmadığını görmek için YouTube'daki
Türkçe dizi sahnelerinden müzikli, iki konuşmacılı klipler alındı ve dinlenerek,
model tahminleri görülmeden etiketlendi. Telif nedeniyle ses dosyaları repoda değildir.

| Klip | Süre | İçerik | Puanlanan satır | Rol |
| --- | --- | --- | --- | --- |
| tartisma1 | 37 sn | Kadın ve erkek tartışıyor | 12 (8 Kızgın, 4 Üzgün) | dev |
| uzgun1 | 62 sn | Aynı iki kişi, üzgün sahne | 25 (Üzgün) | dev |
| halit1 | 44 sn | Sakin başlayıp kızgına dönen konuşma | 23 (12 Kızgın, 11 Sakin) | test |

**Dev / test ayrımı:** yöntem dev setinde seçildi, test setinde bir kez çalıştırıldı.
Aynı kliplerde hem seçip hem raporlamak skoru şişirirdi.

**Akış (`scripts/analyze.py`):**

1. `yt-dlp` ile kesit indirme, 16 kHz mono.
2. Konuşmacı ayrımı: pyannote community-1, ham seste (tartisma1'de %93 doğru).
3. Müzik ayırma: Demucs, yalnızca konuşma kanalı.
4. Duygu: müziksiz seste 2 sn pencere (1 sn kaydırma), Whisper@12 + LogReg
   (TurEV-DB'nin tamamıyla eğitildi), konuşmacı normalizasyonu yok.

**Dev seti sonucu** (37 satır):

| Yöntem | Doğruluk | Macro-F1 |
| --- | --- | --- |
| **Whisper, müziksiz ses, 2 sn pencere** | **0.89** | **0.85** |
| Whisper, müziksiz ses, diarization sıraları | 0.70 | 0.69 |
| Whisper, konuşmacı normalizasyonlu | 0.19–0.24 | 0.18–0.29 |
| *hep "Üzgün"* | 0.78 | 0.44 |

Klasik yöntem (ComParE + MFCC) gerçek seste her parçaya "Üzgün" dedi ve hiç Kızgın
bulamadı; skoru "hep Üzgün" referansıyla birebir aynı çıktı (doğruluk 0.78, macro-F1 0.44).

**Test sonucu** (halit1, seçilen yöntem bir kez):

| Ölçüt | Seçilen yöntem | *hep "Kızgın"* |
| --- | --- | --- |
| 4 duygu doğruluk | 0.26 | 0.52 |
| 4 duygu macro-F1 | 0.33 | 0.34 |
| Sakin recall | 0.00 | – |
| Enerji seviyesi (arousal) doğruluk | **0.78** | – |

- Dev setinde 0.85 olan macro-F1 testte 0.33'e düştü: model sakin konuşmanın hiçbirine
  "Sakin" demedi, hepsini "Üzgün" sandı. Dev setinde Sakin örnek olmadığı için bu hata
  ancak testte görüldü.
- Enerji seviyesi (sakin mi kızgın mı) ise %78 doğrulukla ayrıldı.
- Konuşmacı normalizasyonu, kişi kayıtta hep aynı duygudaysa çöktü (kızgınlık "normal"
  sayılıyor); halit1'de iki kişinin de hem sakin hem kızgın konuşması olduğundan
  orada işe yaradı (macro-F1 0.49–0.65).

**Sonuç:** TurEV-DB ile eğitilen model gerçek seste enerji seviyesini güvenilir biçimde
ayırıyor, ama dört duyguyu, özellikle Sakin/Üzgün'ü ayıramıyor. Asıl darboğaz eğitim
verisi: 6 oyuncunun tek kelimelik stüdyo kayıtları.

## 5. Geliştirme: gerçek kayıtlarda daha iyi sonuç

Test sonucu sorunun veride olduğunu gösterdi. Başka dillerdeki çalışmalar da aynı yönü
gösteriyor: enerji seviyesi (arousal) diller arasında az veriyle aktarılıyor, olumlu/olumsuz
(valence) ayrımı ise çok daha fazla veri istiyor. Bu yüzden önce **eğitim verisi** büyütüldü.

Bu turda halit1 de dev setine alındı (3 klip, 60 satır: 20 Kızgın, 11 Sakin, 29 Üzgün).
Aşağıdaki sonuçların hepsi dev setinde; yeni test klipleriyle doğrulanması gerekiyor.

| Deneme (müziksiz ses, 2 sn pencere) | Macro-F1 | Doğruluk | Sakin recall |
| --- | --- | --- | --- |
| Önceki model (yalnız TurEV) | 0.49 | 0.65 | 0.00 |
| **TurEV + MELD** (Friends dizisi diyalogları) | **0.75** | **0.78** | **0.45** |
| TurEV + MELD + CREMA-D (İngilizce, oyunculu) | 0.72 | 0.73 | 0.45 |
| TurEV + MELD, metin modeliyle birleştirme | 0.66 | 0.67 | – |
| emotion2vec+ large, eğitimsiz (zero-shot) | 0.47 | 0.38 | 0.55 |

![Gerçek kliplerde modeller](docs/img/round4_models.png)

![Sınıf bazında recall](docs/img/round4_recall.png)

- **MELD işe yaradı, CREMA-D yaramadı.** Fark veri miktarında değil türünde: gerçek
  kayıtlara benzeyen dizi diyaloğu yardım etti, stüdyo okuması etmedi.
- **Metin (Whisper yazıya döküm + Türkçe BERT) işe yaramadı.** Hazır Türkçe metin
  modelleri yorum ve tweet verisiyle eğitilmiş; "küçücük bir umut" gibi özlem cümlelerini
  olumlu okuyor.
- **Büyük hazır model yetmedi.** emotion2vec+, TurEV dahil çok daha büyük veriyle
  eğitildiği halde Türkçe dizi kliplerinde Kızgın sahnelerin üçte ikisini kaçırdı.
- **Bedeli:** MELD eklenince TurEV'deki LOSO skoru 0.54'ten 0.49'a düştü (konuşmacı
  normalizasyonsuz). Model stüdyo kaydından gerçek konuşmaya doğru kaydı.

![TurEV LOSO ve gerçek klipler](docs/img/round4_tradeoff.png)

Ayrıntılar: [`docs/deney_notlari.md`](docs/deney_notlari.md#tur-4-çok-dilli-eğitim-ve-metin-dev-60-satır).

Tüm özet tablolar ve grafikler: [`docs/results/`](docs/results/).
