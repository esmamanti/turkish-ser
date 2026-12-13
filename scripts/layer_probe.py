"""Which encoder layer carries the most emotion information?

For a layer-wise feature file (n, L, D) from extract_features.py, train a
logistic regression on every layer separately with the usual
leave-one-speaker-out folds and report macro-F1 / UAR per layer.

Output: results/analysis/layers_<feature>[_norm][_spknorm].{csv,png}

Usage:
    python scripts/layer_probe.py --feature whisper_small --loudness-norm --speaker-norm
    python scripts/layer_probe.py --feature wavlm_base_plus --loudness-norm --speaker-norm --task valence
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ser.dataset import read_manifest, read_splits
from ser.metrics import summarize
from ser.tasks import TASKS, map_labels, task_labels

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def speaker_z(X: np.ndarray, spk: np.ndarray) -> np.ndarray:
    out = np.empty_like(X)
    for s in np.unique(spk):
        m = spk == s
        sd = X[m].std(axis=0)
        out[m] = (X[m] - X[m].mean(axis=0)) / np.where(sd > 1e-8, sd, 1.0)
    return out


def loso(X, y, spk, folds, labels):
    preds = np.empty(len(y), dtype=object)
    tested = np.zeros(len(y), dtype=bool)
    per_fold = []
    for fold in folds:
        tr = np.isin(spk, fold["train_speakers"])
        te = np.isin(spk, fold["test_speakers"])
        search = GridSearchCV(
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
            {"logisticregression__C": [0.01, 0.1, 1]}, scoring="f1_macro",
            cv=GroupKFold(n_splits=min(4, len(set(spk[tr])))), n_jobs=-1)
        search.fit(X[tr], y[tr], groups=spk[tr])
        preds[te] = search.predict(X[te])
        tested |= te
        per_fold.append(summarize(y[te], preds[te], labels)["macro_f1"])
    pooled = summarize(y[tested], preds[tested], labels)
    return float(np.mean(per_fold)), float(np.std(per_fold, ddof=1)), pooled["macro_f1"], pooled["uar"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/turev.yaml")
    ap.add_argument("--feature", required=True)
    ap.add_argument("--loudness-norm", action="store_true")
    ap.add_argument("--speaker-norm", action="store_true")
    ap.add_argument("--task", default="emotion4", choices=sorted(TASKS))
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / args.config, encoding="utf-8"))
    labels = task_labels(args.task, cfg["labels"])

    df = read_manifest(ROOT / cfg["manifest"])
    norm = "_norm" if args.loudness_norm else ""
    f = np.load(ROOT / cfg["features_dir"] / f"{cfg['name']}_{args.feature}{norm}.npz", allow_pickle=True)
    if list(f["paths"]) != list(df.path):
        raise SystemExit("Feature file does not match the manifest")
    X = np.nan_to_num(f["X"]).astype(np.float32)
    if X.ndim != 3:
        raise SystemExit("This feature is not layer-wise (expected shape n x layers x dim)")
    spk = df.speaker.to_numpy()
    y = map_labels(args.task, df.label.to_numpy())
    folds = read_splits(ROOT / cfg["splits"])

    rows = []
    for k in range(X.shape[1]):
        Xk = speaker_z(X[:, k], spk) if args.speaker_norm else X[:, k]
        mean, std, pooled_f1, pooled_uar = loso(Xk, y, spk, folds, labels)
        rows.append({"layer": k, "macro_f1": round(mean, 3), "macro_f1_std": round(std, 3),
                     "pooled_macro_f1": round(pooled_f1, 3), "pooled_uar": round(pooled_uar, 3)})
        print(f"layer {k:2d} | macro-F1 {mean:.3f} ± {std:.3f} | pooled UAR {pooled_uar:.3f}")
    res = pd.DataFrame(rows)

    out = ROOT / cfg["results_dir"] / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"layers_{args.feature}{norm}{'_spknorm' if args.speaker_norm else ''}" \
          f"{'' if args.task == 'emotion4' else '_' + args.task}"
    res.to_csv(out / f"{tag}.csv", index=False)

    best = res.loc[res.macro_f1.idxmax()]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.errorbar(res.layer, res.macro_f1, yerr=res.macro_f1_std, marker="o", capsize=3)
    ax.axvline(best.layer, color="grey", ls="--", lw=0.8)
    ax.set_xlabel("Katman (0 = giriş)")
    ax.set_ylabel("Macro-F1 (konuşmacı ort.)")
    ax.set_title(f"{args.feature}: katman bazında duygu bilgisi ({args.task})")
    fig.tight_layout()
    fig.savefig(out / f"{tag}.png", dpi=150)
    print(f"\nbest layer {int(best.layer)}: macro-F1 {best.macro_f1:.3f}"
          f"\nuse it with: --feature {args.feature}@{int(best.layer)}\n-> {out / tag}.csv")


if __name__ == "__main__":
    main()
