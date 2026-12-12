"""Leave-one-speaker-out training and evaluation on cached features.

Every model sees exactly the folds in data/manifests/splits/. Scaling and
hyper-parameter search are fitted on the training speakers of each fold only;
the held-out speaker is used once, for the final prediction.

Usage:
    python scripts/train_eval.py --feature egemaps --model majority
    python scripts/train_eval.py --feature egemaps --model svm
    python scripts/train_eval.py --feature egemaps --model svm --loudness-norm
    python scripts/train_eval.py --feature emotion2vec --model logreg
    python scripts/train_eval.py --feature emotion2vec --model logreg --speaker-norm
    python scripts/train_eval.py --feature emotion2vec --model logreg --task arousal

--speaker-norm z-scores every feature within each speaker using that speaker's
own clips. --ref-mode chooses which clips give the statistics (all, random,
neutral, skewed; see reference_mask) to test how much of the gain survives
when the reference audio is small or mostly neutral, as in a real call.

    python scripts/train_eval.py --feature emotion2vec --model logreg --speaker-norm --ref-mode skewed --ref-k 20
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ser.dataset import read_manifest, read_splits
from ser.metrics import summarize
from ser.results import save_results
from ser.tasks import TASKS, map_labels, task_labels

ROOT = Path(__file__).resolve().parents[1]

MODELS = {
    "majority": (lambda: DummyClassifier(strategy="most_frequent"), {}),
    "svm": (
        lambda: make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced")),
        {"svc__C": [0.1, 1, 10], "svc__gamma": ["scale", 0.01, 0.001]},
    ),
    "logreg": (
        lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        {"logisticregression__C": [0.01, 0.1, 1]},
    ),
}


def reference_mask(speakers, labels, mode: str, k: int, neutral: str, rng) -> np.ndarray:
    """Pick, per speaker, the clips whose statistics are used for normalization.

    all      every clip of the speaker (upper bound: emotions are balanced in TurEV-DB)
    random   k random clips, labels unused (small unlabeled enrollment)
    neutral  k clips of the neutral class (enrollment with calm speech)
    skewed   k clips, ~70% neutral and the rest other emotions (a typical call)
    A speaker with too few suitable clips falls back to all of its clips.
    """
    ref = np.zeros(len(speakers), dtype=bool)
    for s in np.unique(speakers):
        idx = np.flatnonzero(speakers == s)
        if mode == "all":
            pick = idx
        elif mode == "random":
            pick = rng.choice(idx, size=min(k, len(idx)), replace=False)
        else:
            neu = idx[labels[idx] == neutral]
            oth = idx[labels[idx] != neutral]
            n_neu = k if mode == "neutral" else int(round(0.7 * k))
            n_oth = 0 if mode == "neutral" else k - n_neu
            if len(neu) < n_neu or len(oth) < n_oth:
                pick = idx
            else:
                pick = np.concatenate([rng.choice(neu, n_neu, replace=False),
                                       rng.choice(oth, n_oth, replace=False)])
        ref[pick] = True
    return ref


def speaker_normalize(X: np.ndarray, speakers: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Standardize features per speaker with mean and std of that speaker's reference clips."""
    out = np.empty_like(X)
    for s in np.unique(speakers):
        m = speakers == s
        r = m & ref
        mu, sd = X[r].mean(axis=0), X[r].std(axis=0)
        out[m] = (X[m] - mu) / np.where(sd > 1e-8, sd, 1.0)
    return out


def fit(model_name: str, X, y, groups):
    build, grid = MODELS[model_name]
    if not grid:
        return build().fit(X, y), {}
    # Inner CV grouped by speaker so tuning never sees a speaker twice
    inner = GroupKFold(n_splits=min(4, len(set(groups))))
    search = GridSearchCV(build(), grid, scoring="f1_macro", cv=inner, n_jobs=-1)
    search.fit(X, y, groups=groups)
    return search.best_estimator_, search.best_params_


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/turev.yaml")
    ap.add_argument("--feature", required=True)
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--loudness-norm", action="store_true")
    ap.add_argument("--speaker-norm", action="store_true", help="z-score features within each speaker")
    ap.add_argument("--ref-mode", default="all", choices=["all", "random", "neutral", "skewed"],
                    help="which clips of a speaker give the normalization statistics")
    ap.add_argument("--ref-k", type=int, default=20, help="reference clips per speaker (not for --ref-mode all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task", default="emotion4", choices=sorted(TASKS),
                    help="emotion4, or binary arousal (High/Low) / valence (Positive/Negative)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / args.config, encoding="utf-8"))
    labels = task_labels(args.task, cfg["labels"])

    df = read_manifest(ROOT / cfg["manifest"])
    tag = f"{cfg['name']}_{args.feature}{'_norm' if args.loudness_norm else ''}"
    feats = np.load(ROOT / cfg["features_dir"] / f"{tag}.npz", allow_pickle=True)
    if list(feats["paths"]) != list(df.path):
        raise SystemExit("Feature file does not match the manifest; re-run extract_features.py")
    X = np.nan_to_num(feats["X"])
    emotion = df.label.to_numpy()
    y = map_labels(args.task, emotion)
    spk = df.speaker.to_numpy()
    if args.speaker_norm:
        ref = reference_mask(spk, emotion, args.ref_mode, args.ref_k, cfg.get("neutral_label", "Calm"),
                             np.random.default_rng(args.seed))
        X = speaker_normalize(X, spk, ref)

    preds = np.empty(len(df), dtype=object)
    tested = np.zeros(len(df), dtype=bool)
    fold_rows = []
    for fold in read_splits(ROOT / cfg["splits"]):
        tr = np.isin(spk, fold["train_speakers"])
        te = np.isin(spk, fold["test_speakers"])
        model, params = fit(args.model, X[tr], y[tr], spk[tr])
        preds[te] = model.predict(X[te])
        tested |= te
        s = summarize(y[te], preds[te], labels)
        fold_rows.append({"fold": fold["fold"], "speaker": ",".join(fold["test_speakers"]),
                          "macro_f1": s["macro_f1"], "uar": s["uar"], "n": s["n"],
                          "params": json.dumps(params)})
        print(f"fold {fold['fold']} | speaker {fold['test_speakers'][0]} | "
              f"macro-F1 {s['macro_f1']:.3f} | UAR {s['uar']:.3f}")

    folds = pd.DataFrame(fold_rows)
    meta = {"feature": args.feature, "model": args.model, "loudness_norm": args.loudness_norm,
            "speaker_norm": args.speaker_norm, "task": args.task}
    spk_tag = ""
    if args.speaker_norm:
        meta.update({"ref_mode": args.ref_mode, "ref_k": args.ref_k, "seed": args.seed})
        spk_tag = "_spknorm" if args.ref_mode == "all" else f"_spknorm-{args.ref_mode}{args.ref_k}-s{args.seed}"
    task_tag = "" if args.task == "emotion4" else f"_{args.task}"
    name = f"{tag}{spk_tag}_{args.model}{task_tag}"
    save_results(ROOT / cfg["results_dir"] / name, df, preds, tested, folds, labels, meta, y=y)


if __name__ == "__main__":
    main()
