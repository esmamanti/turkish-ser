"""Make TurEV-DB clips look more like real recordings (TV series, calls).

TurEV-DB has ~1 s single words recorded in a studio; the real pipeline classifies
2 s windows of running speech, often mixed with music and room sound. These
helpers close that gap without new labels:

    concat_words   2-3 words of the same speaker and emotion -> one ~2 s utterance
    add_noise      white / pink / brown noise, or a background file (e.g. music) at a SNR
    reverb         synthetic room impulse response (exponential decay)
    compress       broadcast-style dynamic range compression + limiter
"""
import numpy as np


def concat_words(clips: list[np.ndarray], sr: int, rng, gap=(0.05, 0.25)) -> np.ndarray:
    """Join clips with short random pauses, as in continuous speech."""
    parts = []
    for i, c in enumerate(clips):
        if i:
            parts.append(np.zeros(int(rng.uniform(*gap) * sr), dtype=np.float32))
        parts.append(c.astype(np.float32))
    return np.concatenate(parts)


def colored_noise(n: int, color: str, rng) -> np.ndarray:
    """white (flat), pink (1/f) or brown (1/f^2) noise with unit RMS."""
    white = rng.standard_normal(n)
    if color != "white":
        spec = np.fft.rfft(white)
        f = np.fft.rfftfreq(n)
        f[0] = f[1] if n > 1 else 1.0
        spec /= np.sqrt(f) if color == "pink" else f
        white = np.fft.irfft(spec, n)
    return (white / (np.sqrt(np.mean(white ** 2)) + 1e-12)).astype(np.float32)


def add_noise(y: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Mix `noise` (looped / cut to length) under `y` at the given speech-to-noise ratio."""
    if len(noise) < len(y):
        noise = np.tile(noise, int(np.ceil(len(y) / len(noise))))
    noise = noise[: len(y)]
    p_y = np.mean(y ** 2) + 1e-12
    p_n = np.mean(noise ** 2) + 1e-12
    return (y + noise * np.sqrt(p_y / (p_n * 10 ** (snr_db / 10)))).astype(np.float32)


def reverb(y: np.ndarray, sr: int, rng, rt60=(0.2, 0.7), wet=(0.2, 0.5)) -> np.ndarray:
    """Convolve with a synthetic room response: decaying noise tail with the given RT60."""
    t60 = rng.uniform(*rt60)
    n = int(t60 * sr)
    t = np.arange(n) / sr
    ir = rng.standard_normal(n) * np.exp(-6.9 * t / t60)  # -60 dB at t60
    ir[0] = 1.0
    wet_y = np.convolve(y, ir / np.sqrt(np.sum(ir ** 2)))[: len(y)]
    w = rng.uniform(*wet)
    out = (1 - w) * y + w * wet_y
    return (out * np.sqrt(np.mean(y ** 2) / (np.mean(out ** 2) + 1e-12))).astype(np.float32)


def compress(y: np.ndarray, sr: int, threshold_db: float = -25.0, ratio: float = 4.0) -> np.ndarray:
    """Simple feed-forward compressor (10 ms frames) followed by a soft limiter."""
    hop = int(0.01 * sr)
    n = int(np.ceil(len(y) / hop))
    frames = np.pad(y, (0, n * hop - len(y))).reshape(n, hop)
    level = 20 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-9)
    over = np.maximum(level - threshold_db, 0)
    gain_db = -over * (1 - 1 / ratio)
    gain = np.repeat(10 ** (gain_db / 20), hop)[: len(y)]
    out = y * gain
    out = np.tanh(out * 2.0) / 2.0  # soft limiter
    return (out * np.sqrt(np.mean(y ** 2) / (np.mean(out ** 2) + 1e-12))).astype(np.float32)
