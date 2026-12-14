# turkish-ser

Türkçe konuşmadan duygu tanıma. Üç yaklaşım aynı konuşmacıdan bağımsız test düzeninde karşılaştırılır:

| Yaklaşım | Özellik | Model |
| --- | --- | --- |
| Klasik | eGeMAPS (88 özellik) | SVM |
| Derin öğrenme | Log-mel spektrogram | CNN-BiLSTM |
| Ön eğitimli temsil | emotion2vec | Lojistik regresyon |

Taban çizgisi: çoğunluk sınıfı tahmini.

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

## Gerçek kayıt analizi

Çok konuşmacılı, müzikli bir kayıt için tek komut: konuşmacı ayrımı (ham ses, pyannote) →
müzik ayırma (Demucs) → konuşmacı sırası başına duygu tahmini:

```
python scripts/analyze.py kayit.wav --num-speakers 2 --device cuda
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

## Veri

[TurEV-DB](https://github.com/Xeonen/TurEV-DB) (Canpolat, Ormanoğlu, Zeyrek, SLTU 2020): 1.735 tek kelimelik kayıt, 6 konuşmacı, 4 duygu (Angry, Calm, Happy, Sad). Lisans CC BY-NC-ND 4.0, bu yüzden ses dosyaları repoda yoktur.

- Konuşmacı 1157'de yalnızca Angry ve Sad var → yalnızca eğitimde kullanılır.
- Konuşmacı 7895'te yalnızca 29 Happy kayıt var.
- Aynı konuşmacının duyguları arasında 20 dB'yi aşan kayıt seviyesi farkları var → seviye normalizasyonlu ve normalizasyonsuz deneyler karşılaştırılır.

## Değerlendirme

Leave-one-speaker-out, test konuşmacıları 1234, 1358, 1984, 6783, 7895. Metrikler: Macro-F1, UAR, sınıf bazında recall, konuşmacı başına sonuç, ortalama ± standart sapma.
