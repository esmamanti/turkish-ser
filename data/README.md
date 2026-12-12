# data/

Bu klasör git'e girmez. Beklenen yapı:

```
data/
├── raw/turev-db/        # git clone https://github.com/Xeonen/TurEV-DB.git data/raw/turev-db
├── processed/turev_16k/ # scripts/01_prepare_turev.py üretir
├── processed/features/  # scripts/02_extract_features.py üretir
└── manifests/           # turev.csv + splits/turev_loso.json
```

TurEV-DB lisansı: CC BY-NC-ND 4.0 — ses dosyaları yeniden dağıtılmaz.
