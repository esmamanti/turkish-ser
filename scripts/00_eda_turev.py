"""Per-clip acoustic descriptors for dataset inspection (run after 01_prepare_turev.py).

Writes results/eda/turev_acoustic.csv and prints medians per speaker x label.

Usage:
    python scripts/00_eda_turev.py --config configs/data.yaml
"""
import argparse
import sys
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ser.data.audio import load_audio  # noqa: E402
from ser.data.manifest import read_manifest  # noqa: E402


def describe(path: Path, sr: int) -> dict:
    y = load_audio(path, sr=sr)
    rms = librosa.feature.rms(y=y, frame_length=400, hop_length=160)[0]
    db = 20 * np.log10(rms + 1e-9)
    active = db > (db.max() - 30)  # frames within 30 dB of the loudest frame
    f0 = librosa.yin(y, fmin=65, fmax=500, sr=sr, frame_length=1024, hop_length=160)
    n = min(len(f0), len(active))
    f0_active = f0[:n][active[:n]]
    cen = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=400, hop_length=160)[0]
    m = min(len(cen), len(active))
    return {
        "peak_db": float(20 * np.log10(np.max(np.abs(y)) + 1e-9)),
        "rms_db": float(np.mean(db[active])),
        "active_frac": float(active.mean()),
        "f0_med": float(np.median(f0_active)) if len(f0_active) else np.nan,
        "centroid": float(np.mean(cen[:m][active[:m]])),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / args.config, encoding="utf-8"))
    sr = int(cfg["sample_rate"])

    df = read_manifest(ROOT / cfg["manifest"])
    rows = Parallel(n_jobs=-1)(delayed(describe)(ROOT / p, sr) for p in df.path)
    out = pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)

    out_dir = ROOT / "results" / "eda"
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "turev_acoustic.csv", index=False)

    pd.set_option("display.width", 160)
    for col in ["rms_db", "f0_med", "centroid", "duration"]:
        print(f"\nMedian {col} (speaker x label):")
        print(out.pivot_table(index="speaker", columns="label", values=col, aggfunc="median").round(1))
    print(f"\n-> {(out_dir / 'turev_acoustic.csv').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
