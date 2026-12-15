"""Fine-tune Whisper's encoder with LoRA for Turkish emotion (made for a 16 GB GPU, e.g. Kaggle).

Why LoRA: only small low-rank matrices next to the attention weights are trained
(~0.6 M parameters for whisper-small), so the pretrained knowledge is kept, memory
stays low and the full 30 s input window can be used. The earlier fine-tune cut the
window to 2.5 s, which damaged Whisper's representation (frozen layer 12: 0.67 at
30 s vs 0.56 at 2.5 s macro-F1); here the input stays the original 30 s.

Model: Whisper encoder (+ LoRA on the attention projections of every layer) ->
mean over the real (non-padded) frames of --pool-layer -> linear head, 4 emotions.

Two modes:
    loso    leave-one-speaker-out, same folds as every other experiment. Per fold one
            training speaker is held out to pick the best epoch. Three results:
              <tag>_head        the fine-tuned head itself (no speaker normalization)
              <tag>_probe       speaker-normalized LogReg on the fine-tuned embeddings
                                (comparable with frozen whisper_small@12 + --speaker-norm)
              <tag>_probe_glob  the same LogReg without speaker normalization
    final   train on all speakers for --epochs and save the adapter to models/lora/<name>,
            so features.py can extract fine-tuned embeddings ("whisper_small_lora")

    python scripts/finetune_lora.py --mode loso --device cuda
    python scripts/finetune_lora.py --mode final --epochs 4 --device cuda
    python scripts/finetune_lora.py --config configs/turev_aug.yaml --mode loso --device cuda   # with augmentation

Requires: pip install peft transformers torch
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ser.audio import load_audio, rms_normalize  # noqa: E402
from ser.dataset import read_manifest, read_splits  # noqa: E402
from ser.metrics import summarize  # noqa: E402
from ser.results import save_results  # noqa: E402

SR = 16000


class Clips(Dataset):
    """Log-mel input of Whisper (80 x 3000 = 30 s, zero-padded) and the real length in encoder frames."""

    def __init__(self, paths, labels, fe, loudness_norm=True, root=ROOT):
        self.paths, self.labels, self.fe = list(paths), list(labels), fe
        self.loudness_norm, self.root = loudness_norm, root

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        y = load_audio(self.root / self.paths[i], sr=SR)
        if self.loudness_norm:
            y = rms_normalize(y)
        y = y[: 30 * SR]
        mel = self.fe(y, sampling_rate=SR, return_tensors="np").input_features[0]
        n = max(1, int(np.ceil(len(y) / SR * 50)))  # encoder output runs at 50 frames/s
        return torch.from_numpy(mel), n, self.labels[i]


class LoraWhisperEmotion(torch.nn.Module):
    def __init__(self, model_id, n_classes, r, alpha, dropout, targets, pool_layer, tiny=False):
        super().__init__()
        from peft import LoraConfig, get_peft_model
        from transformers import WhisperConfig, WhisperModel

        if tiny:  # offline smoke test without downloading weights
            base = WhisperModel(WhisperConfig(d_model=64, encoder_layers=2, decoder_layers=1,
                                              encoder_attention_heads=2, decoder_attention_heads=2,
                                              encoder_ffn_dim=128, decoder_ffn_dim=128))
        else:
            base = WhisperModel.from_pretrained(model_id)
        cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout,
                         target_modules=rf"encoder\.layers\.\d+\.self_attn\.({'|'.join(targets)})")
        self.model = get_peft_model(base, cfg)
        n_layers = base.config.encoder_layers
        self.pool_layer = n_layers if pool_layer < 0 else min(pool_layer, n_layers)
        self.head = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(base.config.d_model, n_classes))

    def embed(self, mel, n):
        enc = self.model.base_model.model.encoder
        hs = enc(mel, output_hidden_states=True).hidden_states[self.pool_layer]   # (B, 1500, D)
        mask = (torch.arange(hs.shape[1], device=hs.device)[None] < n[:, None]).unsqueeze(-1).to(hs.dtype)
        return (hs * mask).sum(1) / mask.sum(1)

    def forward(self, mel, n):
        return self.head(self.embed(mel, n))

    def trainable_state(self):
        return {k: v.detach().clone() for k, v in self.state_dict().items() if "lora_" in k or k.startswith("head.")}


def loader(ds, bs, shuffle, workers):
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=workers, pin_memory=True,
                      persistent_workers=workers > 0)


def run_epoch(model, dl, opt, scaler, device, class_w):
    model.train()
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_w)
    total = 0.0
    for mel, n, y in dl:
        mel, n, y = mel.to(device), n.to(device), y.to(device)
        with torch.autocast(device_type=device.split(":")[0], dtype=torch.float16, enabled=device.startswith("cuda")):
            loss = loss_fn(model(mel, n), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        total += loss.item() * len(y)
    return total / len(dl.dataset)


@torch.no_grad()
def infer(model, dl, device):
    """Return (probabilities, embeddings) for every clip of the loader, in order."""
    model.eval()
    P, E = [], []
    for mel, n, _ in dl:
        mel, n = mel.to(device), n.to(device)
        with torch.autocast(device_type=device.split(":")[0], dtype=torch.float16, enabled=device.startswith("cuda")):
            e = model.embed(mel, n)
            P.append(torch.softmax(model.head(e).float(), -1).cpu().numpy())
        E.append(e.float().cpu().numpy())
    return np.concatenate(P), np.concatenate(E)


def speaker_z(E, spk):
    out = np.empty_like(E)
    for s in np.unique(spk):
        m = spk == s
        out[m] = (E[m] - E[m].mean(0)) / (E[m].std(0) + 1e-6)
    return out


def build(args, n_classes, device):
    model = LoraWhisperEmotion(args.model_id, n_classes, args.r, args.alpha, args.lora_dropout,
                               args.targets.split(","), args.pool_layer, tiny=args.tiny_test).to(device)
    lora = [p for n, p in model.named_parameters() if "lora_" in n]
    opt = torch.optim.AdamW([{"params": lora, "lr": args.lr},
                             {"params": model.head.parameters(), "lr": args.head_lr}], weight_decay=1e-2)
    return model, opt


def train_fold(args, ds_tr, ds_val, y_tr, n_classes, device):
    """Train up to --epochs; keep the epoch with the best validation macro-F1 (or the last one without validation)."""
    torch.manual_seed(args.seed)
    model, opt = build(args, n_classes, device)
    scaler = torch.amp.GradScaler(enabled=device.startswith("cuda"))
    counts = np.bincount(y_tr, minlength=n_classes).astype(np.float32)
    class_w = torch.tensor(counts.sum() / (n_classes * np.maximum(counts, 1)), device=device)
    dl_tr = loader(ds_tr, args.batch_size, True, args.workers)
    dl_val = loader(ds_val, args.batch_size, False, args.workers) if ds_val is not None else None
    best, best_f1, best_ep = None, -1.0, args.epochs
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        loss = run_epoch(model, dl_tr, opt, scaler, device, class_w)
        msg = f"  epoch {ep}/{args.epochs} loss {loss:.3f}"
        if dl_val is not None:
            P, _ = infer(model, dl_val, device)
            f1 = f1_score(ds_val.labels, P.argmax(1), average="macro")
            msg += f" | val macro-F1 {f1:.3f}"
            if f1 > best_f1:
                best, best_f1, best_ep = model.trainable_state(), f1, ep
        print(msg + f" | {time.time() - t0:.0f} s", flush=True)
    if best is not None:
        model.load_state_dict(best, strict=False)
    return model, best_ep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/turev.yaml")
    ap.add_argument("--mode", choices=["loso", "final"], default="loso")
    ap.add_argument("--model-id", default="openai/whisper-small")
    ap.add_argument("--r", type=int, default=8, help="LoRA rank")
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--lora-dropout", type=float, default=0.1)
    ap.add_argument("--targets", default="q_proj,v_proj", help="attention projections that get LoRA")
    ap.add_argument("--pool-layer", type=int, default=-1, help="hidden state to pool (-1 = last encoder layer)")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4, help="LoRA learning rate")
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--no-loudness-norm", action="store_true")
    ap.add_argument("--folds", help="comma-separated fold numbers to run (default: all)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--name", help="output name (default: from the settings)")
    ap.add_argument("--tiny-test", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    from transformers import WhisperFeatureExtractor

    cfg = yaml.safe_load(open(ROOT / args.config, encoding="utf-8"))
    labels = list(cfg["labels"])
    df = read_manifest(ROOT / cfg["manifest"])
    if "aug" not in df.columns:
        df["aug"] = "orig"
    y_all = df.label.map({l: i for i, l in enumerate(labels)}).to_numpy()
    spk = df.speaker.astype(str).to_numpy()
    fe = WhisperFeatureExtractor() if args.tiny_test else WhisperFeatureExtractor.from_pretrained(args.model_id)
    ln = not args.no_loudness_norm
    mk = lambda idx: Clips(df.path.to_numpy()[idx], y_all[idx], fe, ln)  # noqa: E731
    name = args.name or f"{cfg['name']}_whisper_small_lora_r{args.r}"

    if args.mode == "final":
        idx = np.arange(len(df))
        model, _ = train_fold(args, mk(idx), None, y_all[idx], len(labels), args.device)
        out = ROOT / "models" / "lora" / name
        model.model.save_pretrained(out)  # LoRA adapter only (a few MB)
        torch.save(model.head.state_dict(), out / "head.pt")
        (out / "train_info.json").write_text(json.dumps({**vars(args), "labels": labels}, indent=2), encoding="utf-8")
        print(f"-> {out}")
        return

    folds = read_splits(ROOT / cfg["splits"])
    if args.folds:
        keep = {int(f) for f in args.folds.split(",")}
        folds = [f for f in folds if f["fold"] in keep]
    train_only = set(map(str, cfg.get("train_only_speakers", [])))
    preds = {k: np.empty(len(df), dtype=object) for k in ("head", "probe", "probe_glob")}
    tested = np.zeros(len(df), dtype=bool)
    rows = {k: [] for k in preds}
    for fold in folds:
        test_spk = [str(s) for s in fold["test_speakers"]]
        tr_spk = [str(s) for s in fold["train_speakers"]]
        # One training speaker (rotating, never a train-only one) picks the best epoch
        cand = [s for s in tr_spk if s not in train_only]
        val_spk = cand[fold["fold"] % len(cand)]
        te = np.where(np.isin(spk, test_spk) & (df.aug == "orig").to_numpy())[0]
        tr = np.where(np.isin(spk, tr_spk) & (spk != val_spk))[0]
        va = np.where((spk == val_spk) & (df.aug == "orig").to_numpy())[0]
        print(f"fold {fold['fold']} | test {test_spk} | val {val_spk} | train {len(tr)} clips", flush=True)
        model, best_ep = train_fold(args, mk(tr), mk(va), y_all[tr], len(labels), args.device)
        print(f"  best epoch {best_ep}", flush=True)

        # Head predictions on the test speaker; embeddings of train (orig) + test for the probes
        P_te, E_te = infer(model, loader(mk(te), args.batch_size, False, args.workers), args.device)
        tr_orig = np.where(np.isin(spk, tr_spk) & (df.aug == "orig").to_numpy())[0]
        _, E_tr = infer(model, loader(mk(tr_orig), args.batch_size, False, args.workers), args.device)
        preds["head"][te] = np.array(labels, dtype=object)[P_te.argmax(1)]
        for key, z in (("probe", True), ("probe_glob", False)):
            Xtr = speaker_z(E_tr, spk[tr_orig]) if z else E_tr
            Xte = speaker_z(E_te, spk[te]) if z else E_te
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced"))
            clf.fit(Xtr, df.label.to_numpy()[tr_orig])
            preds[key][te] = clf.predict(Xte)
        tested[te] = True
        for k in preds:
            s = summarize(df.label.to_numpy()[te], preds[k][te], labels)
            rows[k].append({"fold": fold["fold"], "speaker": ",".join(test_spk), "macro_f1": s["macro_f1"],
                            "uar": s["uar"], "n": s["n"], "best_epoch": best_ep})
            print(f"  {k:10s} macro-F1 {s['macro_f1']:.3f}", flush=True)
        del model
        torch.cuda.empty_cache()

    meta = {"feature": "whisper_small_lora", "model": "lora", "loudness_norm": ln, "task": "emotion4",
            **{k: v for k, v in vars(args).items() if k not in ("device", "workers", "tiny_test")}}
    for k in preds:
        save_results(ROOT / cfg["results_dir"] / f"{name}_{k}", df, preds[k], tested,
                     pd.DataFrame(rows[k]), labels, {**meta, "variant": k})


if __name__ == "__main__":
    main()
