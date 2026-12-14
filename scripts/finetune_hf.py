"""Fine-tune a pretrained speech encoder for Turkish emotion (leave-one-speaker-out).

Works with Whisper (multilingual, includes Turkish) and with wav2vec2 / HuBERT /
WavLM checkpoints, including English models already fine-tuned for emotion:
    openai/whisper-small                                  multilingual ASR, no emotion training
    microsoft/wavlm-base-plus                             English, no emotion training
    superb/wav2vec2-base-superb-er                        English, emotion (IEMOCAP, 4 classes)
    superb/hubert-large-superb-er                         English, emotion (IEMOCAP, 4 classes)
    audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim English, emotion (MSP-Podcast, A/V/D)

Only the top --train-layers encoder layers and a new attention-pooling head are
trained; the rest stays frozen (0 = frozen encoder, head only).

Two results are saved per run:
    ..._ft<N>          predictions of the fine-tuned head
    ..._ft<N>_probe    speaker-normalized logistic regression on the fine-tuned
                       embeddings (same recipe as train_eval.py --speaker-norm), so the
                       comparison with frozen features + speaker normalization is fair

Usage:
    python scripts/finetune_hf.py --model-id openai/whisper-small --train-layers 2 --loudness-norm
    python scripts/finetune_hf.py --model-id superb/wav2vec2-base-superb-er --train-layers 2 --loudness-norm
    python scripts/finetune_hf.py --model-id openai/whisper-small --train-layers 0 --window-sec 30   # 30 s input, slow
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from ser.audio import load_audio, rms_normalize
from ser.dataset import read_manifest, read_splits
from ser.models import SpeechEncoderEmotion, WhisperEmotion
from ser.nn_cli import add_train_args, run_tag, train_config
from ser.nn_train import _predict_proba, embed_all, loso_train
from ser.results import save_results
from ser.tasks import map_labels, task_labels

ROOT = Path(__file__).resolve().parents[1]


def prepare_inputs(paths, model_id: str, sr: int, loudness_norm: bool, window_sec: float):
    """Whisper: log-mel (N, n_mels, frames), lengths in frames. Others: waveform (N, samples), lengths in samples."""
    from transformers import AutoFeatureExtractor

    fe = AutoFeatureExtractor.from_pretrained(model_id)
    whisper = "whisper" in model_id.lower()
    n_samples = int(sr * window_sec)
    X, L = [], []
    for p in tqdm(paths, desc="inputs"):
        y = load_audio(p, sr=sr)
        if loudness_norm:
            y = rms_normalize(y)
        y = y[:n_samples]
        if whisper:
            frames = int(window_sec * 100)
            X.append(fe(y, sampling_rate=sr, return_tensors="np").input_features[0][:, :frames].astype(np.float32))
            L.append(min(frames, int(np.ceil(len(y) / sr * 100))))
        else:
            v = fe(y, sampling_rate=sr, return_tensors="np").input_values[0].astype(np.float32)
            pad = np.zeros(n_samples, dtype=np.float32)
            pad[: len(v)] = v
            X.append(pad)
            L.append(len(v))
    return np.stack(X), np.array(L, dtype=np.int64)


def speaker_z(E: np.ndarray, spk: np.ndarray) -> np.ndarray:
    out = np.empty_like(E)
    for s in np.unique(spk):
        m = spk == s
        sd = E[m].std(axis=0)
        out[m] = (E[m] - E[m].mean(axis=0)) / np.where(sd > 1e-8, sd, 1.0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    add_train_args(ap)
    ap.add_argument("--model-id", default="openai/whisper-small")
    ap.add_argument("--train-layers", type=int, default=2)
    ap.add_argument("--window-sec", type=float, default=2.5,
                    help="input length; Whisper normally uses 30 s, shorter windows are much faster")
    ap.add_argument("--encoder-lr-scale", type=float, default=0.05,
                    help="encoder learning rate = --lr x this (the head uses --lr)")
    ap.set_defaults(epochs=15, patience=4, batch_size=16)
    args = ap.parse_args()
    if args.speaker_norm:
        raise SystemExit("--speaker-norm is applied in the probe result (..._probe) automatically")
    cfg = yaml.safe_load(open(ROOT / args.config, encoding="utf-8"))
    labels = task_labels(args.task, cfg["labels"])
    lab2id = {l: i for i, l in enumerate(labels)}

    df = read_manifest(ROOT / cfg["manifest"])
    spk = df.speaker.to_numpy()
    X, L = prepare_inputs([ROOT / p for p in df.path], args.model_id, int(cfg["sample_rate"]),
                          args.loudness_norm, args.window_sec)
    y = map_labels(args.task, df.label.to_numpy())
    y_id = np.array([lab2id[v] for v in y])
    tcfg = train_config(args)

    if "whisper" in args.model_id.lower():
        build = lambda: WhisperEmotion(args.model_id, len(labels), train_layers=args.train_layers,  # noqa: E731
                                       max_frames=int(args.window_sec * 100),
                                       encoder_lr_scale=args.encoder_lr_scale)
    else:
        build = lambda: SpeechEncoderEmotion(args.model_id, len(labels), train_layers=args.train_layers,  # noqa: E731
                                             encoder_lr_scale=args.encoder_lr_scale)

    head_probs = {}  # test-row index -> summed head probabilities over seeds

    def post_fit(model, Xf, lengths, tr, te):
        """Keep the head's prediction and return a speaker-normalized probe on the embeddings."""
        hp = _predict_proba(model, Xf[te], lengths[te], tcfg)
        for i, row in zip(np.flatnonzero(te), hp):
            head_probs[i] = head_probs.get(i, 0) + row
        E = speaker_z(embed_all(model, Xf, lengths, tcfg), spk)
        search = GridSearchCV(
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
            {"logisticregression__C": [0.01, 0.1, 1]}, scoring="f1_macro",
            cv=GroupKFold(n_splits=min(4, len(set(spk[tr])))), n_jobs=-1)
        search.fit(E[tr], y_id[tr], groups=spk[tr])
        proba = np.zeros((te.sum(), len(labels)))
        proba[:, search.classes_] = search.predict_proba(E[te])
        return proba

    preds, tested, rows = loso_train(build, X, L, y, spk, read_splits(ROOT / cfg["splits"]), labels, tcfg,
                                     train_only=cfg.get("train_only_speakers", []), post_fit=post_fit)

    name = args.model_id.split("/")[-1].replace("-", "_").replace(".", "_")
    win = "" if args.window_sec == 2.5 else f"_win{args.window_sec:g}"
    base = ROOT / cfg["results_dir"] / f"{cfg['name']}_{name}{run_tag(args)}{win}_ft{args.train_layers}"
    meta = {"feature": name, "model": f"finetune_top{args.train_layers}", "loudness_norm": args.loudness_norm,
            "task": args.task, "seeds": args.seeds, "epochs": args.epochs, "window_sec": args.window_sec}

    # 1) the fine-tuned head itself (no speaker normalization)
    head_pred = np.empty(len(df), dtype=object)
    for i, p in head_probs.items():
        head_pred[i] = labels[int(np.argmax(p))]
    from ser.metrics import summarize
    head_rows = []
    for r in rows:
        te = df.speaker.isin(r["speaker"].split(",")).to_numpy()
        s = summarize(y[te], head_pred[te], labels)
        head_rows.append({**r, "macro_f1": s["macro_f1"], "uar": s["uar"]})
    save_results(base, df, head_pred, tested, pd.DataFrame(head_rows), labels,
                 {**meta, "speaker_norm": False}, y=y)
    # 2) speaker-normalized probe on the fine-tuned embeddings
    save_results(base.with_name(base.name + "_probe"), df, preds, tested, pd.DataFrame(rows), labels,
                 {**meta, "speaker_norm": True}, y=y)


if __name__ == "__main__":
    main()
