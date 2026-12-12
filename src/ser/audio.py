"""Audio loading helpers shared by every feature extractor."""
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


def load_audio(path: str | Path, sr: int = 16000, mono: bool = True) -> np.ndarray:
    """Read a file as float32, mix to mono and resample to `sr`."""
    y, file_sr = sf.read(str(path), dtype="float32", always_2d=False)
    if mono and y.ndim > 1:
        y = y.mean(axis=1)
    if file_sr != sr:
        y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)
    return y.astype(np.float32)


def rms_normalize(y: np.ndarray, target_dbfs: float = -25.0, eps: float = 1e-9) -> np.ndarray:
    """Scale a clip so its RMS level equals `target_dbfs`.

    TurEV-DB shows large recording-gain differences between emotion sessions
    of the same speaker, so loudness can become a shortcut. Experiments run
    with and without this step to measure that effect.
    """
    rms = np.sqrt(np.mean(y ** 2)) + eps
    gain = 10 ** (target_dbfs / 20) / rms
    out = y * gain
    peak = np.max(np.abs(out))
    if peak > 0.999:  # avoid clipping after the gain
        out = out / peak * 0.999
    return out.astype(np.float32)
