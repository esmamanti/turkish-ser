# turkish-ser

Türkçe konuşmadan duygu tanıma (Speech Emotion Recognition). Üç yaklaşım aynı konuşmacıdan bağımsız test düzeninde karşılaştırılıyor:

| Yaklaşım | Özellik | Model |
| --- | --- | --- |
| Klasik | eGeMAPS (openSMILE, 88 özellik) | SVM |
| Derin öğrenme | Log-mel spektrogram | CNN-BiLSTM |
| Ön eğitimli temsil | emotion2vec | Lojistik regresyon |

Taban çizgisi olarak çoğunluk sınıfı tahmini de raporlanır.

## Veri

Ana veri seti [TurEV-DB](https://github.com/Xeonen/TurEV-DB) (Canpolat, Ormanoğlu, Zeyrek, SLTU 2020): 1.735 tek kelimelik kayıt, 6 konuşmacı, 4 duygu (Angry, Calm, Happy, Sad). Lisans CC BY-NC-ND 4.0 olduğu için ses dosyaları bu repoda yoktur.

Bilinen durumlar:

- Konuşmacı 1157'de yalnızca Angry ve Sad var → yalnızca eğitimde kullanılır, test fold'u olmaz.
- Konuşmacı 7895'te yalnızca 29 Happy kayıt var.
- Aynı konuşmacının duyguları arasında 20 dB'yi aşan kayıt seviyesi farkları var → seviye normalizasyonlu ve normalizasyonsuz deneyler karşılaştırılır.

## Kurulum

```powershell
git clone https://github.com/esmamanti/turkish-ser.git
cd turkish-ser
git clone https://github.com/Xeonen/TurEV-DB.git data\raw\turev-db
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Çalıştırma

```powershell
python scripts/01_prepare_turev.py      # manifest + 16 kHz kopya + LOSO split
python scripts/00_eda_turev.py          # akustik inceleme (isteğe bağlı)
```

Sonraki adımlar: `02_extract_features.py`, `03_train_eval.py`, `04_compare.py`.

## Değerlendirme

- Leave-one-speaker-out: test konuşmacıları 1234, 1358, 1984, 6783, 7895 (5 fold).
- Metrikler: Macro-F1, UAR, sınıf bazında recall, konuşmacı başına sonuç, ortalama ± standart sapma, bootstrap güven aralığı.

## Klasör yapısı

```
configs/      deney ayarları
data/         git'e girmez (raw, processed, manifests)
scripts/      numaralı adımlar
src/ser/      ortak kod: data, features, models, eval, collect
annotation/   doğal test seti etiketleme
results/      git'e girmez
```
