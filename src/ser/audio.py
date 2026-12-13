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


def telephone(y: np.ndarray, sr: int = 16000, snr_db: float | None = 25.0, seed: int = 0) -> np.ndarray:
    """Simulate a narrowband phone channel and return audio at the original rate.

    Steps: resample to 8 kHz, band-pass 300-3400 Hz, G.711 mu-law encode/decode,
    optional white noise at `snr_db`, resample back to `sr`.
    """
    from scipy.signal import butter, resample_poly, sosfiltfilt

    x = resample_poly(y, 8000, sr) if sr != 8000 else y.copy()
    sos = butter(4, [300, 3400], btype="bandpass", fs=8000, output="sos")
    x = sosfiltfilt(sos, x)
    # G.711 mu-law (mu = 255) with 8-bit quantization
    mu = 255.0
    x = np.clip(x, -1.0, 1.0)
    enc = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    enc = np.round((enc + 1) / 2 * mu) / mu * 2 - 1
    x = np.sign(enc) * ((1 + mu) ** np.abs(enc) - 1) / mu
    if snr_db is not None:
        rng = np.random.default_rng(seed)
        p_sig = np.mean(x ** 2) + 1e-12
        x = x + rng.normal(0, np.sqrt(p_sig / 10 ** (snr_db / 10)), size=x.shape)
    out = resample_poly(x, sr, 8000) if sr != 8000 else x
    return out.astype(np.float32)
