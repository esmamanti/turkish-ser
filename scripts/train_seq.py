"""Neural models on frame-level voice features (eGeMAPS low-level descriptors).

Every 10 ms openSMILE gives 25 descriptors (pitch, loudness, jitter, shimmer,
HNR, formants, spectral slope, MFCC 1-4, ...). The classic approach averages
them over the clip; here a small BiGRU or 1D-CNN models how they change in time.

Usage:
    python scripts/train_seq.py --model gru --loudness-norm --speaker-norm
    python scripts/train_seq.py --model cnn1d --loudness-norm --speaker-norm --seeds 0 1 2 3 4 --mixup 0.4
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from ser.audio import load_audio, rms_normalize
from ser.dataset import read_manifest, read_splits
from ser.models import LLDCNN1D, LLDGRU
from ser.nn_cli import add_train_args, global_standardizer, run_tag, train_config
from ser.nn_train import loso_train, speaker_normalize_seq
from ser.results import save_results
from ser.tasks import map_labels, task_labels

ROOT = Path(__file__).resolve().parents[1]
MAX_T = 250  # 2.5 s at 10 ms; longest TurEV-DB clip is 2.47 s


def extract_lld(paths, sr: int, loudness_norm: bool) -> tuple[np.ndarray, np.ndarray, list[str]]:
    import opensmile

    smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                            feature_level=opensmile.FeatureLevel.LowLevelDescriptors)
    X = np.zeros((len(paths), len(smile.feature_names), MAX_T), dtype=np.float32)
    L = np.zeros(len(paths), dtype=np.int64)
    for i, p in enumerate(tqdm(paths, desc="egemaps LLD")):
        y = load_audio(p, sr=sr)
        if loudness_norm:
            y = rms_normalize(y)
        f = np.nan_to_num(smile.process_signal(y, sr).to_numpy().T.astype(np.float32))  # (F, T)
        n = min(MAX_T, f.shape[1])
        X[i, :, :n] = f[:, :n]
        L[i] = n
    return X, L, list(smile.feature_names)


def main() -> None:
    ap = argparse.ArgumentParser()
    add_train_args(ap)
    ap.add_argument("--model", default="gru", choices=["gru", "cnn1d"])
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / args.config, encoding="utf-8"))
    labels = task_labels(args.task, cfg["labels"])

    df = read_manifest(ROOT / cfg["manifest"])
    cache = ROOT / cfg["features_dir"] / f"{cfg['name']}_egemaps_lld{'_norm' if args.loudness_norm else ''}.npz"
    if cache.exists():
        c = np.load(cache, allow_pickle=True)
        if list(c["paths"]) != list(df.path):
            raise SystemExit(f"{cache.name} does not match the manifest; delete it and re-run")
        X, L = c["X"], c["lengths"]
    else:
        X, L, names = extract_lld([ROOT / p for p in df.path], int(cfg["sample_rate"]), args.loudness_norm)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, X=X, lengths=L, paths=df.path.to_numpy(), feature_names=np.array(names))
    spk = df.speaker.to_numpy()
    if args.speaker_norm:
        X, normalize_fold = speaker_normalize_seq(X, L, spk), None
    else:
        normalize_fold = global_standardizer(L)

    n_feat = X.shape[1]
    build = (lambda: LLDGRU(n_feat, len(labels))) if args.model == "gru" else (lambda: LLDCNN1D(n_feat, len(labels)))
    y = map_labels(args.task, df.label.to_numpy())
    preds, tested, rows = loso_train(build, X, L, y, spk, read_splits(ROOT / cfg["splits"]), labels,
                                     train_config(args), train_only=cfg.get("train_only_speakers", []),
                                     normalize_fold=normalize_fold)
    tag = run_tag(args)
    meta = {"feature": "egemaps_lld", "model": f"lld_{args.model}", "loudness_norm": args.loudness_norm,
            "speaker_norm": args.speaker_norm, "task": args.task, "seeds": args.seeds, "mixup": args.mixup}
    out = ROOT / cfg["results_dir"] / f"{cfg['name']}_egemaps_lld{tag}_{args.model}"
    save_results(out, df, preds, tested, pd.DataFrame(rows), labels, meta, y=y)


if __name__ == "__main__":
    main()
