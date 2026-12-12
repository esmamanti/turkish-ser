"""Manifest helpers: every experiment reads data only through a manifest CSV.

Required columns: path, speaker, label. Optional: word, duration, dataset.
"""
import json
from pathlib import Path

import pandas as pd

REQUIRED = ("path", "speaker", "label")


def read_manifest(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"speaker": str})
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Manifest {path} is missing columns: {missing}")
    return df


def read_splits(path: str | Path) -> list[dict]:
    """Return a list of folds: {"fold": int, "test_speakers": [...], "train_speakers": [...]}."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)["folds"]
