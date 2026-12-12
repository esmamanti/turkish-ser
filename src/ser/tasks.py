"""Label mappings for the classification tasks.

emotion4  the four TurEV-DB categories
arousal   High (Angry, Happy) vs Low (Calm, Sad)
valence   Positive (Happy, Calm) vs Negative (Angry, Sad)

Calm is placed on the positive side, as in the usual valence-arousal
circumplex (low arousal, pleasant).
"""
import numpy as np

TASKS = {
    "emotion4": None,
    "arousal": {"Angry": "High", "Happy": "High", "Calm": "Low", "Sad": "Low"},
    "valence": {"Happy": "Positive", "Calm": "Positive", "Angry": "Negative", "Sad": "Negative"},
}


def task_labels(task: str, base_labels: list[str]) -> list[str]:
    mapping = TASKS[task]
    if mapping is None:
        return list(base_labels)
    return list(dict.fromkeys(mapping[l] for l in base_labels))


def map_labels(task: str, labels) -> np.ndarray:
    mapping = TASKS[task]
    labels = np.asarray(labels, dtype=object)
    if mapping is None:
        return labels
    return np.array([mapping[l] for l in labels], dtype=object)
