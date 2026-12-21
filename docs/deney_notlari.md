# Deney notları (rapor için)

Ara sonuç dosyaları silinse de rapora girecek sayılar burada tutulur.

## Gerçek kayıt testi: `tartisma1`

- **Kaynak:** YouTube dizi sahnesi, 5:35–6:10 (yaklaşık 37 sn). İki kişi (bir kadın, bir erkek) tartışıyor, arkada müzik var. Ses dosyası telif nedeniyle repoda değil (`data/dev/tartisma1/`, git-ignored).
- **Etiketler:** Manti parçaları dinleyerek etiketledi (`data/dev/tartisma1/etiketler.csv`).
  - 13 satır: 12 tanesi puanlanır (8 Kızgın, 4 Üzgün).
  - 22.3–24.6 sn üst üste konuşma, puana girmez.
  - Konuşmacılar "1" ve "2" olarak adlandırıldı.
- **Değerlendirme:** `scripts/eval_clip.py`

### Konuşmacı ayrımı (diarization)

Ölçüt: etiketli tek-konuşmacılı sürenin doğru kişiye verilen payı. Tüm denemelerde `--num-speakers 2` verildi.

| Yöntem | Ham ses | Demucs (müziksiz) |
|---|---|---|
| sherpa-onnx (pyannote segmentation-3.0 + ERes2Net + hızlı kümeleme) | 82.8 % | 83.0 % |
| pyannote community-1 | **93.3 %** | 82.7 % |

- En iyisi pyannote community-1 ile **ham ses**. Müzik ayırmak pyannote'a yaramadı.
- Konuşmacı sayısı verilmeyince community-1 müzikli ham seste iki kişiyi tek kişi saydı (ikinci kişiye 0.9 sn düştü). Sayı verilince sorun kalktı.
- Dosya adı notu: bu ölçüm yapıldığında `results/diarization/tartisma1.rttm` sherpa çıktısıydı. Sonra varsayılan yöntem pyannote yapıldı; artık sherpa çıktısı `_sherpa` ekiyle adlandırılıyor.

### Duygu tahmini

- Sınıflandırıcılar: TurEV-DB'nin tamamıyla eğitilmiş LogReg (`predict.py train`).
- Gruplama:
  - `oracle`: konuşmacı normalizasyonu gerçek konuşmacılarla.
  - `rttm:X`: normalizasyon diarization konuşmacılarıyla.
  - `global`: konuşmacı normalizasyonu yok.

| Ses | Model | Gruplama | Doğruluk | Macro-F1 |
|---|---|---|---|---|
| Demucs | Whisper-small@12 | global | **0.67** | **0.56** |
| ham | Whisper-small@12 | global | 0.58 | 0.37 |
| ham | ComParE+MFCC-ext | rttm (sherpa) | 0.33 | 0.45 |
| ham | ComParE+MFCC-ext | global | 0.33 | 0.25 |
| Demucs | ComParE+MFCC-ext | global | 0.33 | 0.25 |
| Demucs | Whisper-small@12 | rttm (sherpa) | 0.25 | 0.33 |
| ham | ComParE+MFCC-ext | oracle | 0.25 | 0.33 |
| Demucs | Whisper-small@12 | rttm (pyannote, Demucs ses) | 0.17 | 0.22 |
| ham | Whisper-small@12 | oracle | 0.17 | 0.24 |
| Demucs | Whisper-small@12 | oracle | 0.08 | 0.14 |
| Demucs | Whisper-small@12 | rttm (pyannote, ham ses) | 0.08 | 0.12 |
| Demucs | ComParE+MFCC-ext | oracle | 0.08 | 0.09 |

Referans çizgisi: her parçaya "Kızgın" demek 0.67 doğruluk ve 0.40 macro-F1 verir.

### Bulgular

1. **Konuşmacı normalizasyonu bu sahnede zarar verdi** (oracle 0.08).
   - Konuşmacı 1'in parçalarının çoğu kızgın, dolayısıyla kişinin "normal sesi" kızgın konuşmasından hesaplanıyor. Kızgınlık ortalama sayılınca Sakin ya da Üzgün'e kayıyor.
   - Diarization iyileştikçe sonucun oracle'a yaklaşıp kötüleşmesi, hatanın diarization'da değil normalizasyon varsayımında olduğunu gösteriyor.
   - Bu, TurEV-DB'deki "skewed" referans deneyinin uç hâli.
   - **Sonuç:** Normalizasyon ancak referans kişinin nötr konuşmasından gelirse işe yarar (ör. çağrının sakin başlangıcı).
2. **Demucs duygu tarafında Whisper'a yaradı** (0.58 → 0.67), diarization tarafında yaramadı. Bu yüzden akış şöyle kuruldu: diarization ham seste, duygu müziksiz seste (`scripts/analyze.py`).
3. **El yapımı özellik modeli (ComParE+MFCC) gerçek dizi sesinde çöktü** (0.33). Müziksiz seste her parçaya yüksek güvenle "Üzgün" dedi. Whisper alan dışına daha dayanıklı.
4. **En iyi ayar da referans çizgisini doğrulukta geçemiyor;** sadece macro-F1'de biraz geçiyor (0.56 / 0.40).
   - Model çoğunlukla "Kızgın" diyor: 8 kızgın parçanın 7'sini, 4 üzgün parçanın 1'ini bildi.
   - Sebep eğitim verisinin dar olması: 6 oyuncu, tek kelimelik stüdyo kaydı.
5. **Test seti küçük** (12 parça). Tek parça sonucu yaklaşık 8 puan oynatır, sayılar yön gösterir. Aynı iki kişinin üzgün sahnesi (`uzgun1`) eklenecek.

### Uçtan uca akış (`analyze.py`): pyannote ham ses → Demucs → Whisper global

- Konuşmacı süreleri: Konusmaci_01 9.7 sn, Konusmaci_02 12.7 sn.
- Etiketlere göre kızgın parçaların hepsi doğru, üzgün parçaların hepsi "Kızgın" sanıldı (0–2.3, 11.5, 15.5, 26.0 sn).
- Konuşmacı 2'nin en yüksek "Üzgün" puanını alan iki parçası gerçekten üzgün olanlardı. Model farkı seziyor ama genel olarak Kızgın'a kaymış.

### Teknik notlar

- **GPU belleği:** pyannote varsayılan ayarla 6 GB'lık kartta 10.6 GB istedi. Batch boyutu 8'e indirildi ve diarization sonrası GPU belleği boşaltılıyor.
- **Model seçimi:** `predict.py` önceden en yeni modeli seçiyordu ve yanlışlıkla ComParE modeli kullanıldı. Artık varsayılan Whisper.

## Gerçek kayıt testi: `uzgun1`

- **Kaynak:** Aynı iki kişinin başka bir sahnesi, YouTube 3:00–4:02. Manti'ye göre ikisi de konuşuyor ve sahnenin tamamı üzgün.
- **Etiketler:** Parça parça dinlenmedi. Diarization (pyannote, ham ses) sıralarının hepsi "Uzgun" olarak etiketlendi ve konuşmacı adları diarization'dan alındı. Raporda bu kaba etiketleme belirtilmeli. Toplam 25 satır var, üst üste konuşma yok.
- **`analyze.py` sonucu (Whisper, global, müziksiz):** Konuşmacı 2'nin 12 parçasından 11'i Üzgün bulundu. Yanlış olan tek parça (66.3 sn) Kızgın 0.48 / Üzgün 0.36 ile kararsız kaldı. İki konuşmacının özeti de Üzgün çıktı (0.53 ve 0.54).
- **Yorum:** Model tamamen üzgün bir sahneyi tanıyor, ama tartışma sahnesinin içindeki üzgün anları kaçırıyor (`tartisma1`'de 4 üzgün parçanın hepsi Kızgın sanıldı).

## Değerlendirme düzeni: dev / test ayrımı (kopya önlemi)

- **`data/dev/` (tartisma1, uzgun1):** Yöntem denemeleri ve seçimler burada yapılır. Buradaki skorlar seçim sürecine karıştığı için iyimser kabul edilir.
- **`data/test/`:** Yeni, farklı kişilerden klipler. Seçim dondurulduktan sonra **bir kez** çalıştırılır; raporda verilecek sayı budur.
- **Etiketi diarization'dan alınan klipler** (`uzgun1`) konuşmacı ayrımı puanına girmez. Diarization'ı kendi çıktısıyla ölçmek her zaman %100 verirdi.
- **Raporda dürüstlük:** Denenen tüm yöntemler tabloda gösterilir, sadece en iyisi değil.

`scripts/eval_testset.py --set dev|test` kliplerin hepsini birlikte puanlar. Üç kesim yöntemini karşılaştırır:

- **pencere:** Konuşmacı ayrımı yok, 2 sn'lik sabit pencereler.
- **diarization:** `analyze.py` gibi, konuşma sıralarından kesilir.
- **etiket:** Etiket sınırlarından kesilir. Gerçek bir sistemde bu bilgi olmadığı için yalnızca üst sınırdır.

İlk `eval_clip.py` ölçümlerinde parçalar etiket sınırlarından kesiliyordu. Yani o tablolar da "etiket" kesimine karşılık gelir ve gerçek kullanıma göre iyimserdir.

### Dev seti sonucu (tartisma1 + uzgun1, 37 satır: 8 Kızgın, 29 Üzgün)

`eval_testset.py --set dev`. Referans çizgisi "hep Üzgün": doğruluk 0.78, macro-F1 0.44.

| Model | Ses | Kesim | Gruplama | Doğruluk | Macro-F1 | Kapsam | tartisma1 | uzgun1 |
|---|---|---|---|---|---|---|---|---|
| Whisper@12 | müziksiz | pencere | global | **0.89** | **0.85** | 1.00 | 0.67 | 1.00 |
| Whisper@12 | ham | pencere | global | 0.86 | 0.82 | 1.00 | 0.67 | 0.96 |
| Whisper@12 | ham | etiket | global | 0.76 | 0.75 | 0.95 | 0.58 | 0.84 |
| Whisper@12 | müziksiz | etiket | global | 0.73 | 0.73 | 0.92 | 0.67 | 0.76 |
| Whisper@12 | ham | diarization | global | 0.73 | 0.70 | 0.95 | 0.50 | 0.84 |
| Whisper@12 | müziksiz | diarization | global | 0.70 | 0.69 | 0.92 | 0.50 | 0.80 |
| ComParE+MFCC | ham | pencere | global | 0.78 | 0.44 | 1.00 | 0.33 | 1.00 |
| Whisper@12 | müziksiz | etiket | oracle | 0.24 | 0.29 | 0.92 | 0.17 | 0.28 |
| Whisper@12 | müziksiz | diarization | rttm | 0.19 | 0.18 | 0.92 | 0.08 | 0.24 |

Tablo özettir; ComParE'nin diğer satırları 0.24–0.73 doğruluk ve 0.31–0.42 macro-F1 aralığında.

**Bulgular:**

1. **Konuşmacıya ayırmadan, 2 sn'lik örtüşen pencerelerle tahmin en iyisi.** Diarization'lı kesimden yaklaşık 0.15 macro-F1 daha iyi. Muhtemel nedenleri:
   - **Sabit uzunluk:** Diarization sıraları çoğu zaman 1 sn'nin altında; Whisper çok kısa parçada kararsız kalıyor.
   - **Yumuşatma:** Örtüşen pencereler her satırı birkaç pencerenin ortalamasıyla tahmin ediyor.
   - **Kapsam:** Pencere her satırı kapsıyor (1.00). Diğer kesimlerde kısa ya da sessiz parçalar düşüyor (0.92–0.95), bu satırlar yanlış sayılıyor.
2. **Uyarı:** Pencere komşu konuşmacının sesini de içine alıyor. Bu iki sahnede iki kişinin duygusu büyük ölçüde aynıydı, bu yüzden zarar görünmüyor. Kişilerin farklı duyguda olduğu bir sahnede kişi bazında doğruluk düşebilir. Test setinde böyle bir sahne olmalı.
3. **Konuşmacı normalizasyonu iki klipte de çöktü** (0.18–0.36 macro-F1). Kişinin "normali" tek bir duygudan hesaplandığında o duygu nötr görünüyor; bulgu iki sahnede de tekrar etti.
4. **ComParE+MFCC hiç Kızgın bulamıyor** (recall 0). Macro-F1'i referans çizgisi düzeyinde (0.44).
5. **Ham ve müziksiz ses arasındaki fark küçük** (0.86 / 0.89, tek satır). Bu dev setinde anlamlı değil.

**Bu setin sınırı:** 37 satırın 25'i, sahne düzeyinde "tamamı üzgün" diye etiketlenen uzgun1'den geliyor. Pencere yöntemi sahne düzeyindeki duyguyu yakalamada avantajlı olabilir.

## Test seti: `halit1` (dev'de dondurulan yöntemin tek seferlik sınavı)

- **Kaynak:** YouTube, Yasak Elma 66. bölüm, 0:25–1:04 (44 sn). Halit ile Yıldız konuşuyor; konuşma sakin başlıyor, sonra Halit'in tepkisi yükselip bağırmaya dönüşüyor.
- **Etiketler:** Manti `make_labels.py` taslağını, modelin hiçbir tahminini görmeden dinleyerek etiketledi. 23 satır puanlanıyor: 12 Kızgın, 11 Sakin.
- **Konuşmacı ayrımı puanlanmadı:** konuşmacı isimleri diarization'dan kaldı, dinlenerek onaylanmadı.

**Dondurulan yöntem** (Whisper@12, müziksiz, 2 sn pencere, global):

| Ölçüt | Sonuç | Referans "hep Kızgın" |
|---|---|---|
| 4 sınıf doğruluk | 0.26 | 0.52 |
| 4 sınıf macro-F1 | 0.33 | 0.34 |
| Sakin recall | 0.00 | – |
| Arousal doğruluk (Kızgın/Mutlu = yüksek, Sakin/Üzgün = düşük) | **0.78** | – |
| Arousal UAR | **0.79** | – |

**Diğer satırlar:**

- Konuşmacı normalizasyonlu satırlar 4 sınıfta daha iyi çıktı (macro-F1 0.49–0.65), ama doğrulukları yine "hep Kızgın"ın altında (0.39–0.48).
- Whisper global satırların hiçbiri tek bir "Sakin" tahmini yapmadı; sakin konuşmayı "Üzgün" sanıyor.

**Bulgular:**

1. **Dev'de seçilen yöntem 4 sınıfta testte genellemedi.**
   - Dev seti tek bir duygu çiftinin (Kızgın/Üzgün) ve ağırlıkla sahne düzeyinde "tamamı üzgün" etiketlenen bir klibin etkisindeydi.
   - Dev/test ayrımı tam da bu iyimserliği ortaya çıkarmak içindi: dev 0.85, test 0.33 macro-F1.
2. **Enerji (arousal) seviyesinde yöntem tutarlı:** dev'de 0.89, testte 0.78 doğruluk. Model sakin ile kızgını enerjiden ayırıyor, ama düşük enerjili konuşmanın Sakin mi Üzgün mü olduğunu (valence) ayıramıyor. Bu, TurEV-DB'de baştan beri gördüğümüz Sakin/Üzgün karışıklığının gerçek sesteki karşılığı.
3. **Konuşmacı normalizasyonu bu klipte işe yaradı,** dev'de ise çökmüştü. Fark referansın içeriğinde:
   - Bu klipte iki kişinin de hem sakin hem kızgın konuşması var, yani referans dengeli.
   - Dev kliplerinde her kişi neredeyse tek duygudaydı.

   Hipotezi destekliyor: normalizasyon ancak kişinin referansı nötr ya da karışık konuşma içerdiğinde işe yarar.
4. **Arousal analizi testten sonra yapıldı** (post-hoc). Tahminleri sabit bir kuralla iki gruba toplamak bir ayar değil, ama "arousal raporlayalım" kararı yeni bir test klibiyle doğrulanmalı.

## Tur 2: Alan uyarlaması (augmentation) — dev değerlendirmesi

- **halit1 dev setine taşındı.** Test sonucu yukarıda kayıtlı; bundan sonra karar verirken kullanılıyor, artık test sayılmaz. Yeni test için taze klipler gerekecek.
- **Gerekçe:** tartisma1 ve uzgun1'de hiç Sakin örnek yok. Testte çöken sınıf Sakin olduğu için, bu klipleri kullanarak düzeltmeye çalıştığımız hatayı göremiyorduk.

**Augmented model** (`augment_turev.py --per-class 40 --demucs`):

- **Eğitim verisi:** Orijinal 1.735 klibe yaklaşık 880 yeni örnek eklendi. Yeni örnekler aynı kişi ve duygudan kelimelerin birleştirilmesiyle yaklaşık 2 sn uzunlukta; temiz bırakıldı ya da gürültü, oda yankısı veya TV sıkıştırması uygulandı; hepsi Demucs'tan geçirildi.
- **Model:** Whisper@12 + LogReg, aynı ayarlar.

**Eski dev seti (tartisma1 + uzgun1) sonucu, macro-F1 (müziksiz ses, global model):**

| Kesim | Eski model | Aug model |
|---|---|---|
| pencere | 0.85 | 0.77 (Kızgın recall'u 0.88'den 0.62'ye düştü) |
| diarization | 0.69 | 0.75 |
| etiket | 0.73 | 0.79 |

**Yorum:** Aug model kısa parçalarda (diarization ve etiket kesimleri) daha iyi, pencerede daha kötü. Bu set Sakin içermediği için ana hedefi ölçemiyor. Karar, halit1'in eklendiği yeni dev setinde verilecek.

**Yeni dev seti (tartisma1 + uzgun1 + halit1; 60 satır: 20 Kızgın, 11 Sakin, 29 Üzgün):**

| Model / ayar (müziksiz ses) | Doğruluk | Macro-F1 | Arousal doğr. | Sakin recall |
|---|---|---|---|---|
| Eski Whisper, pencere, global | **0.65** | **0.49** | **0.85** | 0.00 |
| Aug Whisper, pencere, global | 0.58 | 0.43 | 0.83 | 0.00 |
| Eski Whisper, diarization, global | 0.57 | 0.43 | 0.70 | 0.00 |
| "hep Üzgün" referansı | 0.48 | 0.22 | 0.67 | 0.00 |

**Sonuç: augmentation işe yaramadı.** Hiçbir global Whisper ayarı tek bir Sakin tahmini yapmıyor.

**Karar adımı denemeleri (offline, kayıtlı parça özellikleriyle, dev setinde):**

Denenen yöntemler:

- Konuşmacı normalizasyonu (pencereye konuşmacı RTTM'den atandı).
- Yumuşatılmış normalizasyon (shrinkage): kişi istatistikleri k = 10, 30, 100 sözde-örnekle TurEV ortalamasına çekildi.
- Hiyerarşik karar: enerji seviyesi global modelden, Sakin/Üzgün ayrımı konuşmacı normalizasyonlu modelden.

| Yöntem (eski Whisper, pencere) | Doğruluk | Macro-F1 | Arousal | Kızgın / Sakin / Üzgün recall |
|---|---|---|---|---|
| global | 0.65 | 0.49 | 0.85 | 0.65 / 0.00 / 0.90 |
| konuşmacı norm. | 0.43 | 0.46 | 0.77 | 0.60 / 0.45 / 0.31 |
| shrinkage k=10 | 0.50 | 0.49 | 0.80 | 0.75 / 0.27 / 0.41 |
| hiyerarşik | 0.50 | 0.49 | 0.85 | 0.75 / 0.36 / 0.38 |

- Sakin'i bulan her yöntem, bunu Üzgün'ü kaybederek yapıyor. Macro-F1 0.49'u geçen yok; aug modelde shrinkage k=10 0.51, yani sınırda.
- **Yorum:** TurEV ile eğitilen temsil, gerçek seste düşük enerjili konuşmanın Sakin mi Üzgün mü olduğunu ayıracak bilgi içermiyor. Karar adımıyla oynamak bu bilgiyi yaratamaz. TurEV'in kendisinde de Sakin/Üzgün en çok karışan çiftti.
- **Arousal (enerji) seviyesi ise sağlam:** 0.85. Raporda ana çıktı olarak önerilebilir.

## Tur 3: LoRA ile ince ayar (Kaggle, Tesla T4)

**A. Whisper-small + LoRA** (`finetune_lora.py`)

- **LoRA:** r = 8, alpha = 16, dropout 0.1. 12 encoder katmanının hepsinde q_proj ve v_proj'a eklendi.
- **Giriş ve havuzlama:** 30 sn pencere, son katman gerçek kareler üzerinden ortalandı.
- **Optimizasyon:** AdamW, LoRA lr 2e-4, head lr 1e-3, batch 8, 6 epoch, fp16.
- **Değerlendirme:** TurEV LOSO, en iyi epoch dönüşümlü bir eğitim konuşmacısıyla seçildi.

| Sürüm | macro-F1 (katlama ort. ± std) | UAR | Donmuş Whisper@12 karşılığı |
|---|---|---|---|
| İnce ayarlı head (konuşmacı norm. yok) | 0.495 ± 0.116 | 0.534 | 0.572 |
| İnce ayarlı temsil + LogReg, konuşmacı norm. | **0.689 ± 0.103** | 0.698 | 0.674 |
| İnce ayarlı temsil + LogReg, norm. yok | 0.508 ± 0.146 | 0.542 | 0.572 |

**En iyi epoch:** 1234 → 1, 1358 → 2, 1984 → 2, 6783 → 6, 7895 → 3. Çoğu katlamada 1–2. epoch.

**Yorum:**

1. **Konuşmacı normalizasyonlu sonuç biraz arttı** (0.674 → 0.689, +0.015). Katlamalar arası std yaklaşık 0.10 olduğu için anlamlılığı eşli bootstrap ile kontrol edilmeli.
2. **Normalizasyonsuz sonuçlar düştü** (0.572 → 0.495 / 0.508). Gerçek kayıtlarda normalizasyonsuz (global) model kullanılabildiği için, ince ayar gerçek kullanım açısından zarar verebilir.
3. **En iyi epoch'un erken gelmesi** az sayıda konuşmacıda hızlı ezberlemeye işaret ediyor: model eğitim konuşmacılarının seslerine uyum sağlıyor.

**Sonuç:** 6 konuşmacılık veriyle ince ayar, donmuş temsile göre belirgin bir kazanç sağlamadı.


## Tur 4: Çok dilli eğitim ve metin (dev, 60 satır)

Dev seti artık tartisma1 + uzgun1 + halit1: 60 satır (20 Kızgın, 11 Sakin, 29 Üzgün).
halit1 bir kez test olarak kullanıldıktan sonra dev'e alındı, yani **şu an temiz bir test
seti yok**; aşağıdaki seçimler yeni kliplerle doğrulanmalı.

Çıkış noktası: yalnız TurEV ile eğitilen Whisper@12 + LogReg, müziksiz ses, 2 sn pencere,
global → macro-F1 0.49, Sakin recall 0.00 (her sakin konuşmaya "Üzgün").

### Metin ekleme (`scripts/text_fusion.py`)

Whisper large-v3-turbo ile yazıya döküm (Demucs vokali, kelime zamanlı), satırın ±3 sn
çevresindeki aynı konuşmacı kelimeleri, iki Türkçe BERT:
`savasy/bert-base-turkish-sentiment-cased` (olumlu/olumsuz) ve `coltekin/berturk-tremo`
(6 duygu, nötr yok). Birleştirme: log P_ses + α·log P_metin.

| Ses modeli | Mod | α | Macro-F1 | Doğruluk |
| --- | --- | --- | --- | --- |
| yalnız TurEV | sadece ses | 0 | 0.49 | 0.65 |
| yalnız TurEV | valence | 0.25 | 0.46 | 0.58 |
| yalnız TurEV | tremo | 0.25 | 0.48 | 0.57 |
| yalnız TurEV | gated (metin yalnız Sakin/Üzgün'ü böler) | 0.25 | 0.64 | 0.63 |
| TurEV + MELD | sadece ses | 0 | 0.75 | 0.78 |
| TurEV + MELD | gated | 0.25 | 0.66 | 0.67 |

- Yazıya döküm iyiydi (tek bariz hata, sessizlikte uydurulan "izlediğiniz için teşekkür
  ederim"). Sorun metin modellerinde: özlem/sevgi cümlelerini olumlu okuyorlar
  ("Bir telefon, küçücük bir umut" → %99 olumlu), uzgun1'de doğruluk 1.00 → 0.28.
- Gated modun yalnız-TurEV modeline kazancı kontrol edildi: metne bakmadan sabit
  Sakin kaydırması en iyi 0.55, metinler satırlar arasında karıştırılınca ortalama 0.53
  (1000 denemenin %1'i 0.63'e ulaştı). Yani metin biraz bilgi taşıyor, ama kazancın çoğu
  ses modelinin "hep Üzgün" eğilimini düzeltmekten geliyordu.
- MELD'li ses modeli bu eğilimi zaten düzelttiği için metin artık yalnızca gürültü ekliyor.
  **Sonuç: bırakıldı.** Diyalog bağlamını anlayan bir LLM ile yeniden denenebilir.

### Ek eğitim verisi (`scripts/prepare_extra.py`, `scripts/train_multicorpus.py`)

Her duygudan en fazla 1.500 klip; nötr → Sakin varsayımı. Hiperparametre C, konuşmacıya
göre GroupKFold ile seçildi; sınıflar dengeli ağırlıklı.

| Ek veri | İçerik | Kullanılan |
| --- | --- | --- |
| MELD (GPL-3.0) | Friends dizisi diyalogları, İngilizce | 4.965 klip, 197 konuşmacı (1.198 Kızgın, 1.500 Sakin, 1.500 Mutlu, 767 Üzgün) |
| CREMA-D (ODbL) | 91 oyuncu, 12 cümle, İngilizce | Kızgın/Mutlu/Nötr/Üzgün |

**Gerçek klipler (dev, global, 2 sn pencere):**

| Model | Ses | Macro-F1 | Doğruluk | Arousal | Kızgın / Sakin / Üzgün recall | halit1 / tartisma1 / uzgun1 |
| --- | --- | --- | --- | --- | --- | --- |
| yalnız TurEV | müziksiz | 0.49 | 0.65 | 0.85 | 0.65 / 0.00 / 0.90 | 0.26 / 0.67 / 1.00 |
| **TurEV + MELD** | **müziksiz** | **0.75** | **0.78** | 0.85 | 0.95 / 0.45 / 0.79 | 0.70 / 0.67 / 0.92 |
| TurEV + MELD | ham | 0.81 | 0.82 | 0.88 | 0.90 / 0.73 / 0.79 | 0.78 / 0.67 / 0.92 |
| TurEV + MELD + CREMA-D | müziksiz | 0.72 | 0.73 | 0.83 | 0.85 / 0.45 / 0.76 | 0.70 / 0.50 / 0.88 |
| TurEV + MELD + CREMA-D | ham | 0.67 | 0.70 | 0.80 | 0.60 / 0.64 / 0.79 | 0.52 / 0.58 / 0.92 |
| emotion2vec+ large, zero-shot | müziksiz | 0.47 | 0.38 | 0.65 | 0.35 / 0.55 / 0.34 | 0.39 / 0.33 / 0.40 |
| emotion2vec+ large, zero-shot | ham | 0.53 | 0.45 | 0.68 | 0.35 / 0.55 / 0.48 | 0.35 / 0.42 / 0.56 |
| *hep "Üzgün"* | – | 0.22 | 0.48 | 0.67 | – | – |

- Karşılaştırma için asıl ayar müziksiz ses (önceden seçilmişti): 0.49 → 0.75.
  Ham sesteki 0.81, aynı 60 satırda en iyiyi seçmek olduğu için iyimser.
- Diarization ve etiket sıraları yine 2 sn pencerenin gerisinde; konuşmacı
  normalizasyonlu satırlar (rttm, oracle) tüm modellerde 0.24–0.33.
- emotion2vec+ TurEV'i eğitimde görmüş olsa da bu klipleri görmedi; zero-shot testi geçerli.

**TurEV LOSO** (5 test konuşmacısı, Whisper@12, konuşmacı normalizasyonsuz):

| Test konuşmacısı | yalnız TurEV | TurEV + MELD |
| --- | --- | --- |
| 1234 | 0.481 | 0.476 |
| 1358 | 0.621 | 0.565 |
| 1984 | 0.658 | 0.577 |
| 6783 | 0.461 | 0.407 |
| 7895 | 0.493 | 0.440 |
| **Ortalama** | **0.543 ± 0.081** | **0.493 ± 0.068** |

MELD TurEV'deki skoru düşürüyor, gerçek kliplerde ise belirgin şekilde artırıyor.
Model stüdyo okumasına özgü ipuçlarından gerçek konuşmaya kaydı; hedef gerçek konuşma
olduğu için **TurEV + MELD seçildi**.

### ShEMO eklemek (Farsça radyo tiyatrosu)

ShEMO: 2.633 klip, 87 konuşmacı (1.037 Kızgın, 971 Sakin, 198 Mutlu, 427 Üzgün; korku ve
şaşkınlık atıldı). Model: TurEV + MELD + ShEMO.

| Satır (global) | TurEV + MELD | TurEV + MELD + ShEMO |
| --- | --- | --- |
| **müziksiz, pencere (asıl ayar)** | **0.75** | 0.69 |
| ham, pencere | **0.81** | 0.72 |
| müziksiz, diarization | 0.62 | **0.69** |
| müziksiz, etiket | 0.58 | **0.70** |
| ham, etiket | 0.52 | **0.68** |
| Kızgın / Sakin / Üzgün recall (müziksiz, pencere) | 0.95 / 0.45 / 0.79 | 0.65 / 0.55 / 0.86 |

TurEV LOSO (Whisper@12, normalizasyonsuz): yalnız TurEV 0.543 ± 0.081, + MELD 0.493 ± 0.068,
+ MELD + ShEMO 0.511 ± 0.075 (konuşmacılar: 1234 0.519, 1358 0.600, 1984 0.584, 6783 0.424, 7895 0.427).

- Asıl ayarda 0.06 düşüş; en belirgin kayıp Kızgın recall (0.95 → 0.65).
- Daha uzun parçalarda (diarization, etiket) 0.10–0.16 artış; model kesme yönteminden çok daha
  az etkileniyor (0.52–0.81 yerine 0.68–0.72).
- Asıl ayar önceden seçildiği için **TurEV + MELD ana model olarak kaldı.** Hangisinin daha iyi
  olduğunu yeni test klipleri gösterecek.

### Sonraki adımlar

- Yeni, hiç bakılmamış test klipleri (özellikle sakin ve mutlu sahneler).
- Daha fazla doğal veri: URDU (talk show),
  MSP-Podcast (akademik lisans), TurES / TURK-SER (e-posta ile istendi).
- Türkçe dizi/podcast sesini emotion2vec+ ve bir LLM'in uyuştuğu parçalarla otomatik
  etiketleyip eğitime eklemek.
