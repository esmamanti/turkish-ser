"""Fine-tune the top layers of the Whisper encoder for emotion (leave-one-speaker-out).

Only the top `--train-layers` encoder layers, the final layer norm and a small
attention-pooling head are trained; the rest stays frozen. Inputs are cut to
2.5 s (positional embeddings are shortened accordingly) instead of Whisper's
30 s padding. Needs a GPU in practice (RTX 3060 6 GB: whisper-small, batch 16).

Usage:
    python scripts/finetune_whisper.py --train-layers 2
    python scripts/finetune_whisper.py --train-layers 4 --loudness-norm --seeds 0 1 2
    python scripts/finetune_whisper.py --train-layers 0          # frozen encoder, only the head (sanity check)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from ser.audio import load_audio, rms_normalize
from ser.dataset import read_manifest, read_splits
from ser.models import WhisperEmotion
from ser.nn_cli import add_train_args, run_tag, train_config
from ser.nn_train import loso_train
from ser.results import save_results
from ser.tasks import map_labels, task_labels

ROOT = Path(__file__).resolve().parents[1]
MAX_FRAMES = 250  # 2.5 s of 10 ms log-mel frames


def whisper_mels(paths, model_id: str, sr: int, loudness_norm: bool) -> tuple[np.ndarray, np.ndarray]:
    from transformers import WhisperFeatureExtractor

    fe = WhisperFeatureExtractor.from_pretrained(model_id)
    X, L = [], []
    for p in tqdm(paths, desc="whisper log-mel"):
        y = load_audio(p, sr=sr)
        if loudness_norm:
            y = rms_normalize(y)
        y = y[: int(sr * MAX_FRAMES / 100)]
        m = fe(y, sampling_rate=sr, return_tensors="np").input_features[0][:, :MAX_FRAMES]
        X.append(m.astype(np.float32))
        L.append(min(MAX_FRAMES, int(np.ceil(len(y) / sr * 100))))
    return np.stack(X), np.array(L, dtype=np.int64)


def main() -> None:
    ap = argparse.ArgumentParser()
    add_train_args(ap)
    ap.add_argument("--model-id", default="openai/whisper-small")
    ap.add_argument("--train-layers", type=int, default=2)
    ap.add_argument("--encoder-lr-scale", type=float, default=0.05,
                    help="encoder learning rate = --lr x this (the head uses --lr)")
    ap.set_defaults(epochs=15, patience=4, batch_size=16)
    args = ap.parse_args()
    if args.speaker_norm:
        raise SystemExit("--speaker-norm is not used here: Whisper sees log-mel, normalize the embeddings instead")
    cfg = yaml.safe_load(open(ROOT / args.config, encoding="utf-8"))
    labels = task_labels(args.task, cfg["labels"])

    df = read_manifest(ROOT / cfg["manifest"])
    X, L = whisper_mels([ROOT / p for p in df.path], args.model_id, int(cfg["sample_rate"]), args.loudness_norm)
    y = map_labels(args.task, df.label.to_numpy())
    build = lambda: WhisperEmotion(args.model_id, len(labels), train_layers=args.train_layers,  # noqa: E731
                                   max_frames=MAX_FRAMES, encoder_lr_scale=args.encoder_lr_scale)
    preds, tested, rows = loso_train(build, X, L, y, df.speaker.to_numpy(), read_splits(ROOT / cfg["splits"]),
                                     labels, train_config(args), train_only=cfg.get("train_only_speakers", []))
    name = args.model_id.split("/")[-1].replace("-", "_")
    meta = {"feature": name, "model": f"finetune_top{args.train_layers}", "loudness_norm": args.loudness_norm,
            "speaker_norm": False, "task": args.task, "seeds": args.seeds, "epochs": args.epochs}
    out = ROOT / cfg["results_dir"] / f"{cfg['name']}_{name}{run_tag(args)}_ft{args.train_layers}"
    save_results(out, df, preds, tested, pd.DataFrame(rows), labels, meta, y=y)


if __name__ == "__main__":
    main()
