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

--speaker-norm z-scores every feature within each speaker, using only that
speaker's own clips (no labels). For a test speaker this needs a handful of
unlabeled recordings of the same person, which a call-center setting has.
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


def speaker_normalize(X: np.ndarray, speakers: np.ndarray) -> np.ndarray:
    """Standardize features per speaker with that speaker's own mean and std."""
    out = np.empty_like(X)
    for s in np.unique(speakers):
        m = speakers == s
        mu, sd = X[m].mean(axis=0), X[m].std(axis=0)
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
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / args.config, encoding="utf-8"))
    labels = cfg["labels"]

    df = read_manifest(ROOT / cfg["manifest"])
    tag = f"{cfg['name']}_{args.feature}{'_norm' if args.loudness_norm else ''}"
    feats = np.load(ROOT / cfg["features_dir"] / f"{tag}.npz", allow_pickle=True)
    if list(feats["paths"]) != list(df.path):
        raise SystemExit("Feature file does not match the manifest; re-run extract_features.py")
    X = np.nan_to_num(feats["X"])
    y = df.label.to_numpy()
    spk = df.speaker.to_numpy()
    if args.speaker_norm:
        X = speaker_normalize(X, spk)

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
            "speaker_norm": args.speaker_norm}
    name = f"{tag}{'_spknorm' if args.speaker_norm else ''}_{args.model}"
    save_results(ROOT / cfg["results_dir"] / name, df, preds, tested, folds, labels, meta)


if __name__ == "__main__":
    main()
