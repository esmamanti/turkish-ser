"""Utterance-level feature extractors.

Every extractor takes a list of audio paths and returns a 2-D float32 array
(n_clips, n_features). Audio is always loaded through ser.audio so that
resampling and optional loudness normalization are identical for all methods.
"""
from pathlib import Path
from typing import Iterable

import numpy as np
from tqdm import tqdm

import zlib

from ser.audio import load_audio, rms_normalize, telephone


def _load(path: str | Path, sr: int, loudness_norm: bool, channel: str = "clean") -> np.ndarray:
    y = load_audio(path, sr=sr)
    if channel == "telephone":
        # Seed from the file name so every run degrades a clip the same way
        y = telephone(y, sr, seed=zlib.crc32(Path(path).name.encode()))
    return rms_normalize(y) if loudness_norm else y


def egemaps(paths: Iterable[str | Path], sr: int = 16000, loudness_norm: bool = False, channel: str = "clean") -> tuple[np.ndarray, list[str]]:
    """eGeMAPSv02 functionals (88 features) via openSMILE."""
    import opensmile

    smile = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals,
    )
    rows = []
    for p in tqdm(list(paths), desc="egemaps"):
        y = _load(p, sr, loudness_norm, channel)
        rows.append(smile.process_signal(y, sr).to_numpy()[0])
    return np.asarray(rows, dtype=np.float32), list(smile.feature_names)


def emotion2vec(
    paths: Iterable[str | Path],
    sr: int = 16000,
    loudness_norm: bool = False,
    channel: str = "clean",
    model_id: str = "emotion2vec/emotion2vec_base",
    hub: str = "hf",
    device: str = "cpu",
) -> tuple[np.ndarray, list[str]]:
    """Mean-pooled emotion2vec utterance embeddings (768-d for the base model).

    The model is frozen; only the downstream classifier is trained.
    Requires: pip install funasr torch torchaudio
    Model files are cached under HF_HOME / MODELSCOPE_CACHE (set these to D:).
    """
    from funasr import AutoModel

    model = AutoModel(model=model_id, hub=hub, device=device, disable_update=True)
    rows = []
    for p in tqdm(list(paths), desc="emotion2vec"):
        y = _load(p, sr, loudness_norm, channel)
        res = model.generate(y, granularity="utterance", extract_embedding=True)
        rows.append(np.asarray(res[0]["feats"], dtype=np.float32).reshape(-1))
    X = np.stack(rows)
    return X, [f"e2v_{i}" for i in range(X.shape[1])]


def mfcc_stats(paths: Iterable[str | Path], sr: int = 16000, loudness_norm: bool = False,
               channel: str = "clean", n_mfcc: int = 13) -> tuple[np.ndarray, list[str]]:
    """Classic MFCC baseline: 13 MFCCs + deltas + delta-deltas, mean and std over time (78 features)."""
    import librosa

    rows = []
    for p in tqdm(list(paths), desc="mfcc"):
        y = _load(p, sr, loudness_norm, channel)
        m = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, n_fft=400, hop_length=160)
        width = min(9, m.shape[1] if m.shape[1] % 2 else m.shape[1] - 1)
        d1 = librosa.feature.delta(m, width=max(3, width))
        d2 = librosa.feature.delta(m, order=2, width=max(3, width))
        feats = np.vstack([m, d1, d2])
        rows.append(np.concatenate([feats.mean(axis=1), feats.std(axis=1)]))
    names = [f"{kind}{i}_{stat}" for stat in ("mean", "std") for kind in ("mfcc", "d", "dd") for i in range(n_mfcc)]
    return np.asarray(rows, dtype=np.float32), names


EXTRACTORS = {"egemaps": egemaps, "emotion2vec": emotion2vec, "mfcc": mfcc_stats}
