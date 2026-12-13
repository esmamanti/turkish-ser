"""Command-line options and helpers shared by the neural training scripts."""
import argparse

import numpy as np
import torch

from ser.nn_train import TrainConfig
from ser.tasks import TASKS


def add_train_args(ap: argparse.ArgumentParser) -> None:
    """Arguments shared by every neural training script."""
    ap.add_argument("--config", default="configs/turev.yaml")
    ap.add_argument("--loudness-norm", action="store_true")
    ap.add_argument("--speaker-norm", action="store_true", help="z-score each channel within each speaker")
    ap.add_argument("--task", default="emotion4", choices=sorted(TASKS))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=8, help="0 = fixed epochs, no validation speakers")
    ap.add_argument("--val-speakers", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0], help="several seeds = ensemble")
    ap.add_argument("--mixup", type=float, default=0.0)
    ap.add_argument("--no-specaug", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")


def train_config(args) -> TrainConfig:
    return TrainConfig(epochs=args.epochs, patience=args.patience, val_speakers=args.val_speakers,
                       batch_size=args.batch_size, lr=args.lr, seeds=tuple(args.seeds), mixup=args.mixup,
                       spec_augment=not args.no_specaug, device=args.device,
                       amp=args.device.startswith("cuda"))


def run_tag(args) -> str:
    """Suffix describing the training options, so every variant gets its own results folder."""
    parts = ["_norm" if args.loudness_norm else "", "_spknorm" if args.speaker_norm else ""]
    if args.patience == 0:
        parts.append(f"_ep{args.epochs}")
    if len(args.seeds) > 1:
        parts.append(f"_ens{len(args.seeds)}")
    if args.mixup > 0:
        parts.append(f"_mix{args.mixup:g}")
    if args.no_specaug:
        parts.append("_nospec")
    if args.task != "emotion4":
        parts.append(f"_{args.task}")
    return "".join(parts)


def global_standardizer(lengths):
    """Per-channel standardization with statistics of the training rows only (when no speaker norm)."""
    def norm(X, tr):
        valid = (np.arange(X.shape[-1])[None, :] < lengths[:, None])
        Xf = X.reshape(X.shape[0], X.shape[-2], X.shape[-1])
        m = valid[tr][:, None, :]
        n = np.maximum(m.sum(axis=(0, 2)), 1)[None, :, None]
        mu = (Xf[tr] * m).sum(axis=(0, 2))[None, :, None] / n
        sd = np.sqrt((((Xf[tr] - mu) ** 2) * m).sum(axis=(0, 2))[None, :, None] / n + 1e-6)
        return (((Xf - mu) / sd) * valid[:, None, :]).astype(np.float32).reshape(X.shape)
    return norm
