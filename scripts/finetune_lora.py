"""Fine-tune a pretrained speech encoder with LoRA for Turkish emotion (made for a 16 GB GPU, e.g. Kaggle).

Two model families:
  Whisper (log-mel input)          openai/whisper-small: multilingual, has seen Turkish,
                                   trained for speech recognition, not for emotion
  wav2vec2 / HuBERT (raw waveform) English models ALREADY fine-tuned for emotion, e.g.
                                   audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim (MSP-Podcast)
                                   superb/wav2vec2-base-superb-er, superb/hubert-large-superb-er (IEMOCAP)
The second family answers "can an English-trained emotion model be fine-tuned with
Turkish data?": compare zero-shot, frozen + LogReg, and this LoRA fine-tune.

Why LoRA: only small low-rank matrices next to the attention projections of every
encoder layer are trained (well under 1 % of the weights), so the pretrained knowledge
is kept and memory stays low. Whisper keeps its original 30 s input window (cutting it
to 2.5 s damaged the representation: frozen layer 12 0.67 at 30 s vs 0.56 at 2.5 s).

Model: encoder (+ LoRA) -> mean over the real (non-padded) frames of --pool-layer
-> dropout -> linear head, 4 emotions; class-weighted cross-entropy, AdamW, fp16.

Modes:
    loso    leave-one-speaker-out, same folds as every other experiment. Per fold one
            training speaker is held out to pick the best epoch. Three results:
              <tag>_head        the fine-tuned head itself (no speaker normalization)
              <tag>_probe       speaker-normalized LogReg on the fine-tuned embeddings
              <tag>_probe_glob  the same LogReg without speaker normalization
    final   train on all speakers for --epochs and save the adapter to models/lora/<name>

    python scripts/finetune_lora.py --mode loso --device cuda                     # Whisper
    python scripts/finetune_lora.py --model-id audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim --mode loso --device cuda
    python scripts/finetune_lora.py --mode final --epochs 4 --device cuda

Requires: pip install peft transformers torch
"""
import argparse
import json
import re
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
from ser.dataset import read_manifest  # noqa: E402
from ser.dataset import read_splits  # noqa: E402
from ser.metrics import summarize  # noqa: E402
from ser.results import save_results  # noqa: E402

SR = 16000
MAX_WAV_SEC = 10  # wav2vec2 family: longer clips are cut (TurEV words are ~1 s)
SHORT_NAMES = {
    "openai/whisper-small": "whisper_small",
    "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim": "w2v2_msp_dim",
    "superb/wav2vec2-base-superb-er": "w2v2_superb_er",
    "superb/hubert-large-superb-er": "hubert_large_superb_er",
}


def short_name(model_id: str) -> str:
    return SHORT_NAMES.get(model_id, re.sub(r"[^a-z0-9]+", "_", model_id.split("/")[-1].lower()))


class Clips(Dataset):
    """Whisper: log-mel (80 x 3000 = 30 s, zero-padded) and the length in encoder frames.
    wav2vec2 family: normalized waveform and its length in samples (padded in collate)."""

    def __init__(self, paths, labels, fe, whisper, loudness_norm=True, root=ROOT):
        self.paths, self.labels, self.fe, self.whisper = list(paths), list(labels), fe, whisper
        self.loudness_norm, self.root = loudness_norm, root

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        y = load_audio(self.root / self.paths[i], sr=SR)
        if self.loudness_norm:
            y = rms_normalize(y)
        if self.whisper:
            y = y[: 30 * SR]
            mel = self.fe(y, sampling_rate=SR, return_tensors="np").input_features[0]
            return torch.from_numpy(mel), max(1, int(np.ceil(len(y) / SR * 50))), self.labels[i]  # 50 frames/s
        y = y[: MAX_WAV_SEC * SR]
        x = self.fe(y, sampling_rate=SR, return_tensors="np").input_values[0].astype(np.float32)
        return torch.from_numpy(x), len(x), self.labels[i]


def collate(batch):
    xs, ns, ys = zip(*batch)
    if xs[0].dim() == 2:  # log-mel, all the same size
        x = torch.stack(xs)
    else:                 # waveforms of different lengths: zero-pad to the longest
        x = torch.zeros(len(xs), max(ns))
        for i, w in enumerate(xs):
            x[i, : len(w)] = w
    return x, torch.tensor(ns), torch.tensor(ys)


def tiny_base(kind: str):
    """Small random models for an offline smoke test (no weight download)."""
    from transformers import Wav2Vec2Config, Wav2Vec2Model, WhisperConfig, WhisperModel

    if kind == "whisper":
        return WhisperModel(WhisperConfig(d_model=64, encoder_layers=2, decoder_layers=1, encoder_attention_heads=2,
                                          decoder_attention_heads=2, encoder_ffn_dim=128, decoder_ffn_dim=128))
    return Wav2Vec2Model(Wav2Vec2Config(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                                        conv_dim=(32, 32, 32), conv_stride=(5, 8, 8), conv_kernel=(10, 8, 8),
                                        feat_extract_norm="layer", num_conv_pos_embeddings=16))


class LoraEmotion(torch.nn.Module):
    def __init__(self, model_id, n_classes, r, alpha, dropout, targets, pool_layer, tiny=False):
        super().__init__()
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModel, WhisperModel

        self.whisper = "whisper" in model_id.lower()
        if tiny:
            base = tiny_base("whisper" if self.whisper else "wav2vec2")
        else:
            base = WhisperModel.from_pretrained(model_id) if self.whisper else AutoModel.from_pretrained(model_id)
        if not self.whisper:
            # LayerDrop randomly skips layers in training, which also shortens hidden_states; keep every layer
            base.config.layerdrop = 0.0
        # Whisper names its attention "self_attn", wav2vec2/HuBERT "attention"; only encoder layers get LoRA
        cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout,
                         target_modules=rf"encoder\.layers\.\d+\.(self_attn|attention)\.({'|'.join(targets)})")
        self.model = get_peft_model(base, cfg)
        conf = base.config
        n_layers = conf.encoder_layers if self.whisper else conf.num_hidden_layers
        self.pool_layer = n_layers if pool_layer < 0 else min(pool_layer, n_layers)
        # Models whose CNN uses layer norm expect an attention mask for padded batches
        self.use_mask = not self.whisper and getattr(conf, "feat_extract_norm", "group") == "layer"
        hidden = conf.d_model if self.whisper else conf.hidden_size
        self.head = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(hidden, n_classes))

    def embed(self, x, n):
        base = self.model.base_model.model
        if self.whisper:
            hs = base.encoder(x, output_hidden_states=True).hidden_states[self.pool_layer]
            frames = n
        else:
            mask = (torch.arange(x.shape[1], device=x.device)[None] < n[:, None]).long() if self.use_mask else None
            hs = base(x, attention_mask=mask, output_hidden_states=True).hidden_states[self.pool_layer]
            frames = base._get_feat_extract_output_lengths(n).clamp(min=1)
        mask = (torch.arange(hs.shape[1], device=hs.device)[None] < frames[:, None]).unsqueeze(-1).to(hs.dtype)
        return (hs * mask).sum(1) / mask.sum(1)

    def forward(self, x, n):
        return self.head(self.embed(x, n))

    def trainable_state(self):
        return {k: v.detach().clone() for k, v in self.state_dict().items() if "lora_" in k or k.startswith("head.")}


def loader(ds, bs, shuffle, workers):
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=workers, pin_memory=True,
                      persistent_workers=workers > 0, collate_fn=collate)


def autocast(device):
    return torch.autocast(device_type=device.split(":")[0], dtype=torch.float16, enabled=device.startswith("cuda"))


def run_epoch(model, dl, opt, scaler, device, class_w):
    model.train()
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_w)
    total = 0.0
    for x, n, y in dl:
        x, n, y = x.to(device), n.to(device), y.to(device)
        with autocast(device):
            loss = loss_fn(model(x, n).float(), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        scaler.step(opt)
        scaler.update()
        total += loss.item() * len(y)
    return total / len(dl.dataset)


@torch.no_grad()
def infer(model, dl, device):
    """Return (probabilities, embeddings) for every clip of the loader, in order."""
    model.eval()
    P, E = [], []
    for x, n, _ in dl:
        x, n = x.to(device), n.to(device)
        with autocast(device):
            e = model.embed(x, n)
            P.append(torch.softmax(model.head(e).float(), -1).cpu().numpy())
        E.append(e.float().cpu().numpy())
    return np.concatenate(P), np.concatenate(E)


def speaker_z(E, spk):
    out = np.empty_like(E)
    for s in np.unique(spk):
        m = spk == s
        out[m] = (E[m] - E[m].mean(0)) / (E[m].std(0) + 1e-6)
    return out


def train_fold(args, ds_tr, ds_val, y_tr, n_classes, device):
    """Train up to --epochs; keep the epoch with the best validation macro-F1 (or the last one without validation)."""
    torch.manual_seed(args.seed)
    model = LoraEmotion(args.model_id, n_classes, args.r, args.alpha, args.lora_dropout,
                        args.targets.split(","), args.pool_layer, tiny=args.tiny_test).to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  trainable parameters: {n_train / 1e6:.2f} M", flush=True)
    lora = [p for n, p in model.named_parameters() if "lora_" in n]
    opt = torch.optim.AdamW([{"params": lora, "lr": args.lr},
                             {"params": model.head.parameters(), "lr": args.head_lr}], weight_decay=1e-2)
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
    ap.add_argument("--name", help="output name (default: <dataset>_<model>_lora_r<r>)")
    ap.add_argument("--tiny-test", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    from transformers import AutoFeatureExtractor, Wav2Vec2FeatureExtractor, WhisperFeatureExtractor

    whisper = "whisper" in args.model_id.lower()
    cfg = yaml.safe_load(open(ROOT / args.config, encoding="utf-8"))
    labels = list(cfg["labels"])
    df = read_manifest(ROOT / cfg["manifest"])
    if "aug" not in df.columns:
        df["aug"] = "orig"
    orig = (df.aug == "orig").to_numpy()
    y_all = df.label.map({l: i for i, l in enumerate(labels)}).to_numpy()
    spk = df.speaker.astype(str).to_numpy()
    if args.tiny_test:
        fe = WhisperFeatureExtractor() if whisper else Wav2Vec2FeatureExtractor(do_normalize=True)
    else:
        fe = AutoFeatureExtractor.from_pretrained(args.model_id)
    ln = not args.no_loudness_norm
    mk = lambda idx: Clips(df.path.to_numpy()[idx], y_all[idx], fe, whisper, ln)  # noqa: E731
    name = args.name or f"{cfg['name']}_{short_name(args.model_id)}_lora_r{args.r}"
    print(f"{args.model_id} -> {name}", flush=True)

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
        te = np.where(np.isin(spk, test_spk) & orig)[0]
        tr = np.where(np.isin(spk, tr_spk) & (spk != val_spk))[0]
        va = np.where((spk == val_spk) & orig)[0]
        print(f"fold {fold['fold']} | test {test_spk} | val {val_spk} | train {len(tr)} clips", flush=True)
        model, best_ep = train_fold(args, mk(tr), mk(va), y_all[tr], len(labels), args.device)
        print(f"  best epoch {best_ep}", flush=True)

        # Head predictions on the test speaker; embeddings of train (orig) + test for the probes
        P_te, E_te = infer(model, loader(mk(te), args.batch_size, False, args.workers), args.device)
        tr_orig = np.where(np.isin(spk, tr_spk) & orig)[0]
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
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    meta = {"feature": f"{short_name(args.model_id)}_lora", "model": "lora", "loudness_norm": ln, "task": "emotion4",
            **{k: v for k, v in vars(args).items() if k not in ("device", "workers", "tiny_test")}}
    for k in preds:
        save_results(ROOT / cfg["results_dir"] / f"{name}_{k}", df, preds[k], tested,
                     pd.DataFrame(rows[k]), labels, {**meta, "variant": k})


if __name__ == "__main__":
    main()
