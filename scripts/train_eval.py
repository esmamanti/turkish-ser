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
    python scripts/train_eval.py --feature egemaps,emotion2vec --model logreg --loudness-norm --speaker-norm
    python scripts/train_eval.py --feature egemaps,emotion2vec --model svm,logreg --fusion late --loudness-norm --speaker-norm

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


def fit(model_name: str, X, y, groups, proba: bool = False):
    build, grid = MODELS[model_name]
    est = build()
    if proba and model_name == "svm":
        est.set_params(svc__probability=True)  # needed for late fusion
    if not grid:
        return est.fit(X, y), {}
    # Inner CV grouped by speaker so tuning never sees a speaker twice
    inner = GroupKFold(n_splits=min(4, len(set(groups))))
    search = GridSearchCV(est, grid, scoring="f1_macro", cv=inner, n_jobs=-1)
    search.fit(X, y, groups=groups)
    return search.best_estimator_, search.best_params_


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/turev.yaml")
    ap.add_argument("--feature", required=True,
                    help="one feature, or several joined by commas for fusion: egemaps,emotion2vec")
    ap.add_argument("--model", required=True,
                    help=f"one of {sorted(MODELS)}; for --fusion late one per feature, e.g. svm,logreg")
    ap.add_argument("--fusion", default="early", choices=["early", "late"],
                    help="early: concatenate features; late: average class probabilities of per-feature models")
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
    features = args.feature.split(",")
    models = args.model.split(",")
    late = args.fusion == "late" and len(features) > 1
    if late and len(models) != len(features):
        raise SystemExit("--fusion late needs one model per feature, e.g. --model svm,logreg")
    if not late and len(models) != 1:
        raise SystemExit("Give a single --model unless --fusion late")
    for m in models:
        if m not in MODELS:
            raise SystemExit(f"Unknown model {m}; choose from {sorted(MODELS)}")
    norm_tag = "_norm" if args.loudness_norm else ""
    blocks = []
    for f in features:
        feats = np.load(ROOT / cfg["features_dir"] / f"{cfg['name']}_{f}{norm_tag}.npz", allow_pickle=True)
        if list(feats["paths"]) != list(df.path):
            raise SystemExit(f"Feature file for {f} does not match the manifest; re-run extract_features.py")
        blocks.append(np.nan_to_num(feats["X"]).astype(np.float32))
    tag = f"{cfg['name']}_{'+'.join(features)}{norm_tag}"
    emotion = df.label.to_numpy()
    y = map_labels(args.task, emotion)
    spk = df.speaker.to_numpy()
    if args.speaker_norm:
        ref = reference_mask(spk, emotion, args.ref_mode, args.ref_k, cfg.get("neutral_label", "Calm"),
                             np.random.default_rng(args.seed))
        blocks = [speaker_normalize(B, spk, ref) for B in blocks]
    X = np.hstack(blocks)  # early fusion (a single block stays as it is)

    preds = np.empty(len(df), dtype=object)
    tested = np.zeros(len(df), dtype=bool)
    fold_rows = []
    for fold in read_splits(ROOT / cfg["splits"]):
        tr = np.isin(spk, fold["train_speakers"])
        te = np.isin(spk, fold["test_speakers"])
        if late:
            probs, params = 0, {}
            for f, m, B in zip(features, models, blocks):
                est, p = fit(m, B[tr], y[tr], spk[tr], proba=True)
                order = [list(est.classes_).index(c) for c in labels]
                probs = probs + est.predict_proba(B[te])[:, order] / len(blocks)
                params[f] = p
            preds[te] = np.asarray(labels, dtype=object)[np.argmax(probs, axis=1)]
        else:
            model, params = fit(models[0], X[tr], y[tr], spk[tr])
            preds[te] = model.predict(X[te])
        tested |= te
        s = summarize(y[te], preds[te], labels)
        fold_rows.append({"fold": fold["fold"], "speaker": ",".join(fold["test_speakers"]),
                          "macro_f1": s["macro_f1"], "uar": s["uar"], "n": s["n"],
                          "params": json.dumps(params)})
        print(f"fold {fold['fold']} | speaker {fold['test_speakers'][0]} | "
              f"macro-F1 {s['macro_f1']:.3f} | UAR {s['uar']:.3f}")

    folds = pd.DataFrame(fold_rows)
    meta = {"feature": args.feature, "model": args.model, "fusion": args.fusion if len(features) > 1 else None, "loudness_norm": args.loudness_norm,
            "speaker_norm": args.speaker_norm, "task": args.task}
    spk_tag = ""
    if args.speaker_norm:
        meta.update({"ref_mode": args.ref_mode, "ref_k": args.ref_k, "seed": args.seed})
        spk_tag = "_spknorm" if args.ref_mode == "all" else f"_spknorm-{args.ref_mode}{args.ref_k}-s{args.seed}"
    task_tag = "" if args.task == "emotion4" else f"_{args.task}"
    model_tag = "+".join(models) + ("_late" if late else "")
    name = f"{tag}{spk_tag}_{model_tag}{task_tag}"
    save_results(ROOT / cfg["results_dir"] / name, df, preds, tested, folds, labels, meta, y=y)


if __name__ == "__main__":
    main()
