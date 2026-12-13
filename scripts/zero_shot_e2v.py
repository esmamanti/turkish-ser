"""Zero-shot test: emotion2vec+ with its own classifier head, no training on TurEV-DB.

The model's angry / happy / neutral / sad scores are mapped to Angry / Happy /
Calm / Sad (neutral -> Calm is an assumption: TurEV-DB has no neutral class);
other classes are ignored and the arg-max is taken over these four.
Only the test speakers of the LOSO splits are scored, so numbers are
comparable with train_eval.py.

Usage:
    python scripts/zero_shot_e2v.py --model-id emotion2vec/emotion2vec_plus_large
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from ser.audio import load_audio, rms_normalize
from ser.dataset import read_manifest, read_splits
from ser.metrics import summarize
from ser.results import save_results

ROOT = Path(__file__).resolve().parents[1]
MAP = {"angry": "Angry", "happy": "Happy", "neutral": "Calm", "sad": "Sad"}


def english(label: str) -> str:
    """emotion2vec+ labels look like '生气/angry'; keep the English part."""
    return str(label).split("/")[-1].strip().lower()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/turev.yaml")
    ap.add_argument("--model-id", default="emotion2vec/emotion2vec_plus_large")
    ap.add_argument("--hub", default="hf")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--loudness-norm", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / args.config, encoding="utf-8"))
    labels = cfg["labels"]

    from funasr import AutoModel
    model = AutoModel(model=args.model_id, hub=args.hub, device=args.device, disable_update=True)

    df = read_manifest(ROOT / cfg["manifest"])
    folds = read_splits(ROOT / cfg["splits"])
    test_spk = sorted({s for f in folds for s in f["test_speakers"]})
    tested = df.speaker.isin(test_spk).to_numpy()

    preds = np.empty(len(df), dtype=object)
    printed = False
    for i in tqdm(np.flatnonzero(tested), desc="zero-shot"):
        y = load_audio(ROOT / df.path.iloc[i], sr=int(cfg["sample_rate"]))
        if args.loudness_norm:
            y = rms_normalize(y)
        res = model.generate(y, granularity="utterance", extract_embedding=False)[0]
        names = [english(l) for l in res["labels"]]
        if not printed:
            print("model classes:", names)
            missing = [k for k in MAP if k not in names]
            if missing:
                raise SystemExit(f"Model has no {missing} class; cannot map to TurEV-DB labels")
            printed = True
        scores = {MAP[n]: s for n, s in zip(names, res["scores"]) if n in MAP}
        preds[i] = max(scores, key=scores.get)

    rows = []
    for fold in folds:
        te = df.speaker.isin(fold["test_speakers"]).to_numpy()
        s = summarize(df.label[te].to_numpy(), preds[te], labels)
        rows.append({"fold": fold["fold"], "speaker": ",".join(fold["test_speakers"]),
                     "macro_f1": s["macro_f1"], "uar": s["uar"], "n": s["n"], "params": "{}"})
        print(f"speaker {fold['test_speakers'][0]} | macro-F1 {s['macro_f1']:.3f} | UAR {s['uar']:.3f}")

    name = args.model_id.split("/")[-1]
    meta = {"feature": name, "model": "zero_shot", "loudness_norm": args.loudness_norm,
            "speaker_norm": False, "task": "emotion4", "note": "neutral mapped to Calm"}
    out = ROOT / cfg["results_dir"] / f"{cfg['name']}_{name}{'_norm' if args.loudness_norm else ''}_zeroshot"
    save_results(out, df, preds, tested, pd.DataFrame(rows), labels, meta)


if __name__ == "__main__":
    main()
