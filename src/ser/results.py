"""Write and print experiment results in one format for every approach."""
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ser.metrics import bootstrap_ci, confusion, summarize


def save_results(out: Path, df: pd.DataFrame, preds: np.ndarray, tested: np.ndarray,
                 folds: pd.DataFrame, labels: list[str], meta: dict, y: np.ndarray | None = None) -> dict:
    """Save folds.csv, predictions.csv, confusion.csv and metrics.json under `out`.

    `y` holds the targets of the task (defaults to the emotion labels in df).
    """
    y = df.label.to_numpy() if y is None else np.asarray(y, dtype=object)
    pooled = summarize(y[tested], preds[tested], labels)
    ci = bootstrap_ci(y[tested], preds[tested], labels)
    result = {
        **meta,
        "macro_f1_mean": float(folds.macro_f1.mean()), "macro_f1_std": float(folds.macro_f1.std()),
        "uar_mean": float(folds.uar.mean()), "uar_std": float(folds.uar.std()),
        "pooled": pooled, "pooled_macro_f1_ci95": ci,
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    out.mkdir(parents=True, exist_ok=True)
    folds.to_csv(out / "folds.csv", index=False)
    pd.DataFrame({"path": df.path[tested], "speaker": df.speaker[tested], "emotion": df.label[tested], "label": y[tested],
                  "pred": preds[tested]}).to_csv(out / "predictions.csv", index=False)
    pd.DataFrame(confusion(y[tested], preds[tested], labels), index=labels, columns=labels) \
        .to_csv(out / "confusion.csv")
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"\n{out.name}")
    print(f"macro-F1 {result['macro_f1_mean']:.3f} ± {result['macro_f1_std']:.3f} | "
          f"UAR {result['uar_mean']:.3f} ± {result['uar_std']:.3f} (mean ± std over speakers)")
    print(f"pooled macro-F1 {pooled['macro_f1']:.3f}, 95% CI [{ci[0]:.3f}, {ci[1]:.3f}]")
    print("recall:", {k: round(v, 2) for k, v in pooled["recall"].items()})
    print(f"-> {out}")
    return result
