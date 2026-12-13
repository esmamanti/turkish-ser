"""Leave-one-speaker-out training of a CNN-BiLSTM on log-mel spectrograms (from scratch).

Improvements over the first version can be switched on one by one, so the
effect of each is measurable:
    --loudness-norm         RMS-normalize every clip first
    --speaker-norm          z-score every mel band within each speaker
    --val-speakers 2        two validation speakers for early stopping (was 1)
    --patience 0 --epochs 30  no early stopping at all
    --seeds 0 1 2 3 4       ensemble of five runs
    --mixup 0.4             mixup augmentation

Usage:
    python scripts/train_cnn.py
    python scripts/train_cnn.py --loudness-norm --speaker-norm --seeds 0 1 2 3 4 --mixup 0.4
"""
import argparse
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from ser.audio import load_audio, rms_normalize
from ser.dataset import read_manifest, read_splits
from ser.models import CNNBiLSTM
from ser.nn_cli import add_train_args, global_standardizer, run_tag, train_config
from ser.nn_train import loso_train, speaker_normalize_seq
from ser.results import save_results
from ser.tasks import map_labels, task_labels

ROOT = Path(__file__).resolve().parents[1]
N_MELS, HOP, MAX_FRAMES = 64, 160, 150  # 10 ms hop, clips padded/cropped to 1.5 s


def logmel(path: Path, sr: int, loudness_norm: bool) -> tuple[np.ndarray, int]:
    y = load_audio(path, sr=sr)
    if loudness_norm:
        y = rms_normalize(y)
    m = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=400, hop_length=HOP, n_mels=N_MELS)
    m = librosa.power_to_db(m, ref=1.0, top_db=None).astype(np.float32)
    out = np.zeros((N_MELS, MAX_FRAMES), dtype=np.float32)
    n = min(MAX_FRAMES, m.shape[1])
    start = max(0, (m.shape[1] - MAX_FRAMES) // 2)  # center crop long clips
    out[:, :n] = m[:, start:start + n]
    return out, n


def main() -> None:
    ap = argparse.ArgumentParser()
    add_train_args(ap)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / args.config, encoding="utf-8"))
    labels = task_labels(args.task, cfg["labels"])

    df = read_manifest(ROOT / cfg["manifest"])
    sr = int(cfg["sample_rate"])
    mels, lens = zip(*[logmel(ROOT / p, sr, args.loudness_norm) for p in tqdm(df.path, desc="log-mel")])
    X = np.stack(mels)[:, None]                       # (N, 1, n_mels, T)
    L = np.array(lens, dtype=np.int64)
    spk = df.speaker.to_numpy()
    if args.speaker_norm:
        X, normalize_fold = speaker_normalize_seq(X, L, spk), None
    else:
        normalize_fold = global_standardizer(L)

    y = map_labels(args.task, df.label.to_numpy())
    preds, tested, rows = loso_train(lambda: CNNBiLSTM(n_classes=len(labels), n_mels=N_MELS), X, L, y, spk,
                                     read_splits(ROOT / cfg["splits"]), labels, train_config(args),
                                     train_only=cfg.get("train_only_speakers", []), normalize_fold=normalize_fold)
    meta = {"feature": "logmel", "model": "cnn_bilstm", "loudness_norm": args.loudness_norm,
            "speaker_norm": args.speaker_norm, "task": args.task, "seeds": args.seeds, "mixup": args.mixup,
            "val_speakers": args.val_speakers, "patience": args.patience}
    out = ROOT / cfg["results_dir"] / f"{cfg['name']}_logmel{run_tag(args)}_v2_cnn_bilstm"
    save_results(out, df, preds, tested, pd.DataFrame(rows), labels, meta, y=y)


if __name__ == "__main__":
    main()
