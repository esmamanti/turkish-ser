"""Leave-one-speaker-out training of a CNN-BiLSTM on log-mel spectrograms.

For each fold, one training speaker (not a train-only one) is held out as a
validation speaker for early stopping. The test speaker is only used for the
final prediction with the best checkpoint.

Usage:
    python scripts/train_cnn.py
    python scripts/train_cnn.py --loudness-norm
    python scripts/train_cnn.py --epochs 40 --device cuda
"""
import argparse
import copy
import json
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from ser.audio import load_audio, rms_normalize
from ser.dataset import read_manifest, read_splits
from ser.metrics import summarize
from ser.models import CNNBiLSTM
from ser.results import save_results

ROOT = Path(__file__).resolve().parents[1]
N_MELS, HOP, MAX_FRAMES = 64, 160, 150  # 10 ms hop, clips padded/cropped to 1.5 s


def logmel(path: Path, sr: int, loudness_norm: bool) -> np.ndarray:
    y = load_audio(path, sr=sr)
    if loudness_norm:
        y = rms_normalize(y)
    m = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=400, hop_length=HOP, n_mels=N_MELS)
    m = librosa.power_to_db(m, ref=1.0, top_db=None).astype(np.float32)
    out = np.full((N_MELS, MAX_FRAMES), m.min(), dtype=np.float32)
    n = min(MAX_FRAMES, m.shape[1])
    start = max(0, (m.shape[1] - MAX_FRAMES) // 2)  # center crop long clips
    out[:, :n] = m[:, start:start + n]
    return out


def spec_augment(x: torch.Tensor, max_f: int = 8, max_t: int = 15) -> torch.Tensor:
    """One random frequency mask and one time mask per example (training only)."""
    x = x.clone()
    b = x.shape[0]
    for i in range(b):
        f0 = np.random.randint(0, N_MELS - max_f)
        x[i, :, f0:f0 + np.random.randint(0, max_f + 1), :] = 0
        t0 = np.random.randint(0, MAX_FRAMES - max_t)
        x[i, :, :, t0:t0 + np.random.randint(0, max_t + 1)] = 0
    return x


def run_epoch(model, loader, loss_fn, opt=None, device="cpu"):
    train = opt is not None
    model.train(train)
    preds, total = [], 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        if train:
            xb = spec_augment(xb)
        with torch.set_grad_enabled(train):
            logits = model(xb)
            loss = loss_fn(logits, yb)
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
        total += loss.item() * len(yb)
        preds.append(logits.argmax(1).cpu().numpy())
    return total / len(loader.dataset), np.concatenate(preds)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/turev.yaml")
    ap.add_argument("--loudness-norm", action="store_true")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / args.config, encoding="utf-8"))
    labels = cfg["labels"]
    lab2id = {l: i for i, l in enumerate(labels)}
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    df = read_manifest(ROOT / cfg["manifest"])
    sr = int(cfg["sample_rate"])
    X = np.stack([logmel(ROOT / p, sr, args.loudness_norm) for p in tqdm(df.path, desc="log-mel")])[:, None]
    y = df.label.map(lab2id).to_numpy()
    spk = df.speaker.to_numpy()
    train_only = set(map(str, cfg.get("train_only_speakers", [])))

    preds = np.empty(len(df), dtype=object)
    tested = np.zeros(len(df), dtype=bool)
    fold_rows = []
    for fold in read_splits(ROOT / cfg["splits"]):
        # Validation speaker: first eligible training speaker (deterministic)
        val_spk = next(s for s in fold["train_speakers"] if s not in train_only)
        tr = np.isin(spk, [s for s in fold["train_speakers"] if s != val_spk])
        va = spk == val_spk
        te = np.isin(spk, fold["test_speakers"])

        # Standardize with training statistics only
        mu, sd = X[tr].mean(), X[tr].std() + 1e-6
        norm = lambda a: torch.from_numpy((a - mu) / sd)  # noqa: E731
        dl_tr = DataLoader(TensorDataset(norm(X[tr]), torch.from_numpy(y[tr])), batch_size=args.batch_size, shuffle=True)
        dl_va = DataLoader(TensorDataset(norm(X[va]), torch.from_numpy(y[va])), batch_size=128)
        dl_te = DataLoader(TensorDataset(norm(X[te]), torch.from_numpy(y[te])), batch_size=128)

        counts = np.bincount(y[tr], minlength=len(labels)).astype(np.float32)
        weights = torch.tensor(counts.sum() / (len(labels) * np.maximum(counts, 1)), device=args.device)
        loss_fn = nn.CrossEntropyLoss(weight=weights)
        model = CNNBiLSTM(n_classes=len(labels), n_mels=N_MELS).to(args.device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)

        best = (-1.0, None, 0)
        bad = 0
        for epoch in range(1, args.epochs + 1):
            run_epoch(model, dl_tr, loss_fn, opt, args.device)
            _, pv = run_epoch(model, dl_va, loss_fn, device=args.device)
            f1 = summarize([labels[i] for i in y[va]], [labels[i] for i in pv], labels)["macro_f1"]
            if f1 > best[0]:
                best, bad = (f1, copy.deepcopy(model.state_dict()), epoch), 0
            else:
                bad += 1
                if bad >= args.patience:
                    break
        model.load_state_dict(best[1])
        _, pt = run_epoch(model, dl_te, loss_fn, device=args.device)
        preds[te] = [labels[i] for i in pt]
        tested |= te
        s = summarize(df.label[te].to_numpy(), preds[te], labels)
        fold_rows.append({"fold": fold["fold"], "speaker": ",".join(fold["test_speakers"]),
                          "macro_f1": s["macro_f1"], "uar": s["uar"], "n": s["n"],
                          "params": json.dumps({"val_speaker": val_spk, "best_epoch": best[2],
                                                "val_macro_f1": round(best[0], 3)})})
        print(f"fold {fold['fold']} | speaker {fold['test_speakers'][0]} | val {val_spk} best epoch {best[2]} | "
              f"macro-F1 {s['macro_f1']:.3f} | UAR {s['uar']:.3f}")

    tag = f"{cfg['name']}_logmel{'_norm' if args.loudness_norm else ''}"
    meta = {"feature": "logmel", "model": "cnn_bilstm", "loudness_norm": args.loudness_norm,
            "epochs": args.epochs, "seed": args.seed}
    save_results(ROOT / cfg["results_dir"] / f"{tag}_cnn_bilstm", df, preds, tested, pd.DataFrame(fold_rows), labels, meta)


if __name__ == "__main__":
    main()
