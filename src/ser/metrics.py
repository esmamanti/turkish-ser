"""Evaluation metrics used for every approach."""
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, recall_score


def summarize(y_true, y_pred, labels: list[str]) -> dict:
    """Macro-F1, UAR (= macro recall) and per-class recall over the labels present in y_true."""
    present = [l for l in labels if l in set(y_true)]
    per_class = recall_score(y_true, y_pred, labels=present, average=None, zero_division=0)
    return {
        "n": int(len(y_true)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "uar": float(np.mean(per_class)),
        "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
        "recall": {l: float(r) for l, r in zip(present, per_class)},
    }


def confusion(y_true, y_pred, labels: list[str]) -> np.ndarray:
    """Rows = true label, columns = predicted label."""
    return confusion_matrix(y_true, y_pred, labels=labels)


def bootstrap_ci(y_true, y_pred, labels: list[str], metric: str = "macro_f1",
                 n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% percentile interval of a metric by resampling clips with replacement."""
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        vals.append(summarize(y_true[idx], y_pred[idx], labels)[metric])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
