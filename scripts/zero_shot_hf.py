"""Zero-shot test of an English emotion classifier on TurEV-DB (no Turkish training).

The model's angry / happy / neutral / sad outputs are mapped to Angry / Happy /
Calm / Sad (neutral -> Calm is an assumption). Only LOSO test speakers are scored.

Usage:
    python scripts/zero_shot_hf.py --model-id superb/wav2vec2-base-superb-er
    python scripts/zero_shot_hf.py --model-id superb/hubert-large-superb-er --loudness-norm
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from tqdm import tqdm

from ser.audio import load_audio, rms_normalize
from ser.dataset import read_manifest, read_splits
from ser.metrics import summarize
from ser.results import save_results

ROOT = Path(__file__).resolve().parents[1]
MAP = {"ang": "Angry", "hap": "Happy", "neu": "Calm", "sad": "Sad"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/turev.yaml")
    ap.add_argument("--model-id", default="superb/wav2vec2-base-superb-er")
    ap.add_argument("--loudness-norm", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / args.config, encoding="utf-8"))
    labels = cfg["labels"]

    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
    fe = AutoFeatureExtractor.from_pretrained(args.model_id)
    model = AutoModelForAudioClassification.from_pretrained(args.model_id).to(args.device).eval()
    names = [str(model.config.id2label[i]).lower()[:3] for i in range(model.config.num_labels)]
    print("model classes:", [model.config.id2label[i] for i in range(model.config.num_labels)])
    keep = [i for i, n in enumerate(names) if n in MAP]
    if len(keep) < 4:
        raise SystemExit("The model does not have angry / happy / neutral / sad classes")

    df = read_manifest(ROOT / cfg["manifest"])
    folds = read_splits(ROOT / cfg["splits"])
    tested = df.speaker.isin({s for f in folds for s in f["test_speakers"]}).to_numpy()
    preds = np.empty(len(df), dtype=object)
    for i in tqdm(np.flatnonzero(tested), desc="zero-shot"):
        y = load_audio(ROOT / df.path.iloc[i], sr=int(cfg["sample_rate"]))
        if args.loudness_norm:
            y = rms_normalize(y)
        inputs = fe(y, sampling_rate=int(cfg["sample_rate"]), return_tensors="pt").to(args.device)
        with torch.no_grad():
            logits = model(**inputs).logits[0].cpu().numpy()
        best = max(keep, key=lambda k: logits[k])
        preds[i] = MAP[names[best]]

    rows = []
    for fold in folds:
        te = df.speaker.isin(fold["test_speakers"]).to_numpy()
        s = summarize(df.label[te].to_numpy(), preds[te], labels)
        rows.append({"fold": fold["fold"], "speaker": ",".join(fold["test_speakers"]),
                     "macro_f1": s["macro_f1"], "uar": s["uar"], "n": s["n"], "params": "{}"})
        print(f"speaker {fold['test_speakers'][0]} | macro-F1 {s['macro_f1']:.3f} | UAR {s['uar']:.3f}")
    name = args.model_id.split("/")[-1].replace("-", "_")
    meta = {"feature": name, "model": "zero_shot", "loudness_norm": args.loudness_norm,
            "speaker_norm": False, "task": "emotion4", "note": "neutral mapped to Calm"}
    out = ROOT / cfg["results_dir"] / f"{cfg['name']}_{name}{'_norm' if args.loudness_norm else ''}_zeroshot"
    save_results(out, df, preds, tested, pd.DataFrame(rows), labels, meta)


if __name__ == "__main__":
    main()
