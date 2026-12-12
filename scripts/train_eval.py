"""Leave-one-speaker-out training and evaluation on cached features.

Every model sees exactly the folds in data/manifests/splits/. Scaling and
hyper-parameter search are fitted on the training speakers of each fold only;
the held-out speaker is used once, for the final prediction.

Usage:
    python scripts/train_eval.py --feature egemaps --model majority
    python scripts/train_eval.py --feature egemaps --model svm
    python scripts/train_eval.py --feature egemaps --model svm --loudness-norm
    python scripts/train_eval.py --feature emotion2vec --model logreg
"""
import argparse
import json
from datetime import datetime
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
from ser.metrics import bootstrap_ci, confusion, summarize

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
    pooled = summarize(y[tested], preds[tested], labels)
    ci = bootstrap_ci(y[tested], preds[tested], labels)
    result = {
        "feature": args.feature, "model": args.model, "loudness_norm": args.loudness_norm,
        "macro_f1_mean": float(folds.macro_f1.mean()), "macro_f1_std": float(folds.macro_f1.std()),
        "uar_mean": float(folds.uar.mean()), "uar_std": float(folds.uar.std()),
        "pooled": pooled, "pooled_macro_f1_ci95": ci,
    }

    out = ROOT / cfg["results_dir"] / f"{tag}_{args.model}"
    out.mkdir(parents=True, exist_ok=True)
    folds.to_csv(out / "folds.csv", index=False)
    pd.DataFrame({"path": df.path[tested], "speaker": spk[tested], "label": y[tested],
                  "pred": preds[tested]}).to_csv(out / "predictions.csv", index=False)
    pd.DataFrame(confusion(y[tested], preds[tested], labels), index=labels, columns=labels) \
        .to_csv(out / "confusion.csv")
    result["created"] = datetime.now().isoformat(timespec="seconds")
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"\n{args.model} on {tag}")
    print(f"macro-F1 {result['macro_f1_mean']:.3f} ± {result['macro_f1_std']:.3f} | "
          f"UAR {result['uar_mean']:.3f} ± {result['uar_std']:.3f} (mean ± std over speakers)")
    print(f"pooled macro-F1 {pooled['macro_f1']:.3f}, 95% CI [{ci[0]:.3f}, {ci[1]:.3f}]")
    print("recall:", {k: round(v, 2) for k, v in pooled["recall"].items()})
    print(f"-> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
