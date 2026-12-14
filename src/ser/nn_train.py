"""Shared leave-one-speaker-out training loop for neural models.

Every neural script (log-mel CNN, LLD sequence models, Whisper fine-tuning)
goes through `loso_train`, so the same tricks can be switched on and off:

- validation speakers for early stopping, or a fixed number of epochs
- an ensemble over several seeds (class probabilities are averaged)
- mixup and SpecAugment-style masking
- class-weighted cross-entropy

Inputs are numpy arrays with the batch on axis 0; `lengths` (frames per clip)
is passed to models whose forward takes it, so padding can be masked.
"""
import copy
import inspect
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from ser.metrics import summarize


@dataclass
class TrainConfig:
    epochs: int = 30
    patience: int = 8          # 0 = no early stopping: train `epochs` on all training speakers
    val_speakers: int = 2
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-3
    seeds: tuple = (0,)
    mixup: float = 0.0         # Beta(alpha, alpha); 0 = off
    spec_augment: bool = True
    label_smoothing: float = 0.0
    device: str = "cpu"
    amp: bool = False          # mixed precision on CUDA


def speaker_normalize_seq(X: np.ndarray, lengths: np.ndarray, spk: np.ndarray) -> np.ndarray:
    """Z-score every feature channel per speaker over real (unpadded) frames; padding becomes 0.

    X: (N, F, T) or (N, 1, F, T); time is the last axis.
    """
    shape = X.shape
    Z = X.reshape(shape[0], shape[-2], shape[-1]).astype(np.float32).copy()
    valid = (np.arange(shape[-1])[None, :] < lengths[:, None])[:, None, :]  # (N, 1, T)
    for s in np.unique(spk):
        idx = np.flatnonzero(spk == s)
        Zs, m = Z[idx], valid[idx]
        n = np.maximum((m.sum(axis=(0, 2))), 1)[None, :, None]
        mu = (Zs * m).sum(axis=(0, 2))[None, :, None] / n
        sd = np.sqrt((((Zs - mu) ** 2) * m).sum(axis=(0, 2))[None, :, None] / n + 1e-6)
        Z[idx] = (Zs - mu) / sd * m
    return Z.reshape(shape)


def mask_augment(x: torch.Tensor, max_f: int = 8, max_t: int = 15) -> torch.Tensor:
    """One random feature-band mask and one time mask per example; last axis = time.

    For raw waveforms (B, samples) only a time mask is applied (up to 5% of the clip).
    """
    x = x.clone()
    if x.dim() == 2:
        T = x.shape[-1]
        for i in range(x.shape[0]):
            t = np.random.randint(0, T // 20 + 1)
            t0 = np.random.randint(0, T - t + 1)
            x[i, t0:t0 + t] = 0
        return x
    F, T = x.shape[-2], x.shape[-1]
    for i in range(x.shape[0]):
        f = np.random.randint(0, min(max_f, F // 4) + 1)
        f0 = np.random.randint(0, F - f + 1)
        x[i, ..., f0:f0 + f, :] = 0
        t = np.random.randint(0, min(max_t, T // 4) + 1)
        t0 = np.random.randint(0, T - t + 1)
        x[i, ..., t0:t0 + t] = 0
    return x


def _takes_lengths(model: nn.Module) -> bool:
    return "lengths" in inspect.signature(model.forward).parameters


def _predict_proba(model, X, L, cfg) -> np.ndarray:
    model.eval()
    use_len = _takes_lengths(model)
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 64):
            xb = torch.from_numpy(X[i:i + 64]).to(cfg.device)
            lb = torch.from_numpy(L[i:i + 64]).to(cfg.device)
            with torch.autocast("cuda", enabled=cfg.amp and cfg.device.startswith("cuda")):
                logits = model(xb, lengths=lb) if use_len else model(xb)
            out.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(out)


def _train_one(build_model, X, L, y, Xva, Lva, yva, n_classes, cfg, seed, labels):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model().to(cfg.device)
    use_len = _takes_lengths(model)
    params = [p for p in model.parameters() if p.requires_grad]
    groups = getattr(model, "param_groups", None)
    opt = torch.optim.AdamW(groups(cfg.lr) if groups else params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    counts = np.bincount(y, minlength=n_classes).astype(np.float32)
    w = torch.tensor(counts.sum() / (n_classes * np.maximum(counts, 1)), device=cfg.device)
    loss_fn = nn.CrossEntropyLoss(weight=w, label_smoothing=cfg.label_smoothing)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and cfg.device.startswith("cuda"))

    best = (-1.0, None, 0)
    bad = 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        order = np.random.permutation(len(X))
        for i in range(0, len(order), cfg.batch_size):
            b = order[i:i + cfg.batch_size]
            xb = torch.from_numpy(X[b]).to(cfg.device)
            yb = torch.from_numpy(y[b]).to(cfg.device)
            lb = torch.from_numpy(L[b]).to(cfg.device)
            if cfg.spec_augment:
                xb = mask_augment(xb)
            lam, perm = 1.0, None
            if cfg.mixup > 0:
                lam = float(np.random.beta(cfg.mixup, cfg.mixup))
                perm = torch.randperm(len(b), device=cfg.device)
                xb = lam * xb + (1 - lam) * xb[perm]
                lb = torch.maximum(lb, lb[perm])
            with torch.autocast("cuda", enabled=cfg.amp and cfg.device.startswith("cuda")):
                logits = model(xb, lengths=lb) if use_len else model(xb)
                loss = lam * loss_fn(logits, yb)
                if perm is not None:
                    loss = loss + (1 - lam) * loss_fn(logits, yb[perm])
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        if Xva is None:
            continue
        pv = _predict_proba(model, Xva, Lva, cfg).argmax(1)
        f1 = summarize([labels[i] for i in yva], [labels[i] for i in pv], labels)["macro_f1"]
        if f1 > best[0]:
            best, bad = (f1, copy.deepcopy(model.state_dict()), epoch), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    if Xva is not None:
        model.load_state_dict(best[1])
        return model, {"best_epoch": best[2], "val_macro_f1": round(best[0], 3)}
    return model, {"epochs": cfg.epochs}


def embed_all(model, X, L, cfg: TrainConfig, batch: int = 32) -> np.ndarray:
    """Pooled embeddings (model.embed) for every row of X."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(X[i:i + batch]).to(cfg.device)
            lb = torch.from_numpy(L[i:i + batch]).to(cfg.device)
            with torch.autocast("cuda", enabled=cfg.amp and cfg.device.startswith("cuda")):
                out.append(model.embed(xb, lengths=lb).float().cpu().numpy())
    return np.concatenate(out)


def loso_train(build_model, X, lengths, y_names, spk, folds, labels, cfg: TrainConfig,
               train_only=(), normalize_fold=None, post_fit=None):
    """Run every fold; returns (predicted label per clip, tested mask, list of fold dicts).

    normalize_fold(X, tr_mask) -> X lets a script standardize with training statistics only.
    post_fit(model, X, lengths, tr_mask, te_mask) -> class probabilities for the test rows
    replaces the model's own head (e.g. a speaker-normalized probe on its embeddings).
    """
    lab2id = {l: i for i, l in enumerate(labels)}
    y = np.array([lab2id[v] for v in y_names], dtype=np.int64)
    lengths = lengths.astype(np.int64)
    preds = np.empty(len(y), dtype=object)
    tested = np.zeros(len(y), dtype=bool)
    fold_rows = []
    for fold in folds:
        tr_all = np.isin(spk, fold["train_speakers"])
        te = np.isin(spk, fold["test_speakers"])
        Xf = normalize_fold(X, tr_all) if normalize_fold else X
        if cfg.patience > 0:
            eligible = [s for s in fold["train_speakers"] if s not in set(train_only)]
            # Rotate the validation speakers with the fold so they are not always the same people
            k = fold["fold"] % len(eligible)
            val = (eligible[k:] + eligible[:k])[:cfg.val_speakers]
            va = np.isin(spk, val)
            tr = tr_all & ~va
            Xva, Lva, yva = Xf[va], lengths[va], y[va]
        else:
            val, tr = [], tr_all
            Xva = Lva = yva = None
        probs, info = 0, []
        for seed in cfg.seeds:
            model, meta = _train_one(build_model, Xf[tr], lengths[tr], y[tr], Xva, Lva, yva,
                                     len(labels), cfg, seed, labels)
            p = post_fit(model, Xf, lengths, tr_all, te) if post_fit else _predict_proba(model, Xf[te], lengths[te], cfg)
            probs = probs + p / len(cfg.seeds)
            info.append(meta)
            del model
            if cfg.device.startswith("cuda"):
                torch.cuda.empty_cache()
        preds[te] = np.asarray(labels, dtype=object)[probs.argmax(1)]
        tested |= te
        s = summarize(np.asarray(y_names)[te], preds[te], labels)
        fold_rows.append({"fold": fold["fold"], "speaker": ",".join(fold["test_speakers"]),
                          "macro_f1": s["macro_f1"], "uar": s["uar"], "n": s["n"],
                          "params": str({"val_speakers": val, "runs": info})})
        print(f"fold {fold['fold']} | speaker {fold['test_speakers'][0]} | val {val} | "
              f"macro-F1 {s['macro_f1']:.3f} | UAR {s['uar']:.3f}")
    return preds, tested, fold_rows
