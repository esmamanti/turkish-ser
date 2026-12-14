"""Extract utterance-level features once and cache them.

Output: data/features/<dataset>_<feature>[_norm].npz with
    X (n_clips, n_features), paths, feature_names

Usage:
    python scripts/extract_features.py --feature egemaps
    python scripts/extract_features.py --feature egemaps --loudness-norm
    python scripts/extract_features.py --feature emotion2vec
    python scripts/extract_features.py --feature emotion2vec_plus_large
    python scripts/extract_features.py --feature whisper_small      # all layers, shape (n, L, D)
    python scripts/extract_features.py --feature egemaps --loudness-norm --channel telephone
    python scripts/extract_features.py --feature compare --loudness-norm   # ComParE_2016, 6373 functionals
    python scripts/extract_features.py --feature mfcc_ext --loudness-norm  # MFCC + spectral, 7 statistics
"""
import argparse
from pathlib import Path

import numpy as np
import yaml

from ser.dataset import read_manifest
from ser.features import EXTRACTORS

ROOT = Path(__file__).resolve().parents[1]


def feature_path(cfg: dict, feature: str, loudness_norm: bool, channel: str = "clean") -> Path:
    tel = "_tel" if channel == "telephone" else ""
    name = f"{cfg['name']}_{feature}{'_norm' if loudness_norm else ''}{tel}.npz"
    return ROOT / cfg["features_dir"] / name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/turev.yaml")
    ap.add_argument("--feature", required=True, choices=sorted(EXTRACTORS))
    ap.add_argument("--loudness-norm", action="store_true", help="RMS-normalize every clip first")
    ap.add_argument("--device", default="cpu", help="emotion2vec only: cpu or cuda")
    ap.add_argument("--channel", default="clean", choices=["clean", "telephone"],
                    help="telephone: 8 kHz band-pass + mu-law + noise before feature extraction")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / args.config, encoding="utf-8"))

    df = read_manifest(ROOT / cfg["manifest"])
    paths = [ROOT / p for p in df.path]
    kwargs = {"sr": int(cfg["sample_rate"]), "loudness_norm": args.loudness_norm, "channel": args.channel}
    if args.feature not in ("egemaps", "mfcc", "compare", "mfcc_ext"):
        kwargs["device"] = args.device
    X, names = EXTRACTORS[args.feature](paths, **kwargs)

    out = feature_path(cfg, args.feature, args.loudness_norm, args.channel)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X, paths=df.path.to_numpy(), feature_names=np.array(names))
    print(f"{X.shape} -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
