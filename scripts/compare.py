"""Collect every experiment under results/ into one table and figure.

- results/summary.csv : one row per experiment, sorted by pooled macro-F1
- results/paired_vs_best.csv : paired bootstrap of the macro-F1 difference
  between the best experiment and each other one, on the same test clips
- results/confusion_matrices.png : row-normalized confusion matrices

Usage:
    python scripts/compare.py
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

from ser.metrics import summarize

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def paired_bootstrap(a: pd.DataFrame, b: pd.DataFrame, labels, n_boot=2000, seed=0):
    """Mean and 95% interval of macro-F1(a) - macro-F1(b) over resampled clips."""
    m = a.merge(b, on=["path", "label"], suffixes=("_a", "_b"))
    y, pa, pb = m.label.to_numpy(), m.pred_a.to_numpy(), m.pred_b.to_numpy()
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        diffs.append(summarize(y[i], pa[i], labels)["macro_f1"] - summarize(y[i], pb[i], labels)["macro_f1"])
    diffs = np.asarray(diffs)
    return float(diffs.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)), float((diffs <= 0).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/turev.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / args.config, encoding="utf-8"))
    labels = cfg["labels"]
    res_dir = ROOT / cfg["results_dir"]

    rows, preds = [], {}
    for mfile in sorted(res_dir.glob(f"{cfg['name']}_*/metrics.json")):
        m = json.loads(mfile.read_text(encoding="utf-8"))
        name = mfile.parent.name.removeprefix(f"{cfg['name']}_")
        rows.append({
            "experiment": name, "feature": m["feature"], "model": m["model"], "loudness_norm": m["loudness_norm"],
            "speaker_norm": m.get("speaker_norm", False),
            "macro_f1": round(m["macro_f1_mean"], 3), "macro_f1_std": round(m["macro_f1_std"], 3),
            "uar": round(m["uar_mean"], 3), "uar_std": round(m["uar_std"], 3),
            "pooled_macro_f1": round(m["pooled"]["macro_f1"], 3),
            "ci95": f"[{m['pooled_macro_f1_ci95'][0]:.3f}, {m['pooled_macro_f1_ci95'][1]:.3f}]",
            **{f"recall_{k}": round(v, 2) for k, v in m["pooled"]["recall"].items()},
        })
        preds[name] = pd.read_csv(mfile.parent / "predictions.csv")
    if not rows:
        raise SystemExit(f"No results found in {res_dir}")

    # Rank by pooled macro-F1: the paired test below is computed on the same pooled predictions
    summary = pd.DataFrame(rows).sort_values("pooled_macro_f1", ascending=False)
    summary.to_csv(res_dir / "summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(summary.drop(columns=["feature", "model", "loudness_norm", "speaker_norm"]).to_string(index=False))

    best = summary.experiment.iloc[0]
    paired = []
    for name in summary.experiment.iloc[1:]:
        mean, lo, hi, p = paired_bootstrap(preds[best], preds[name], labels)
        paired.append({"best": best, "other": name, "diff_macro_f1": round(mean, 3),
                       "ci95": f"[{lo:.3f}, {hi:.3f}]", "p_diff_le_0": round(p, 4)})
    if paired:
        paired = pd.DataFrame(paired)
        paired.to_csv(res_dir / "paired_vs_best.csv", index=False)
        print(f"\nPaired bootstrap vs best ({best}):")
        print(paired.drop(columns="best").to_string(index=False))

    n = len(summary)
    cols = min(3, n)
    fig, axes = plt.subplots(int(np.ceil(n / cols)), cols, figsize=(4.2 * cols, 3.8 * np.ceil(n / cols)), squeeze=False)
    for ax, name in zip(axes.flat, summary.experiment):
        cm = pd.read_csv(res_dir / f"{cfg['name']}_{name}" / "confusion.csv", index_col=0).to_numpy(dtype=float)
        cm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                        color="white" if cm[i, j] > 0.5 else "black", fontsize=9)
        ax.set_xticks(range(len(labels)), labels, rotation=30)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(res_dir / "confusion_matrices.png", dpi=150)
    print(f"\n-> {res_dir / 'summary.csv'}\n-> {res_dir / 'confusion_matrices.png'}")


if __name__ == "__main__":
    main()
