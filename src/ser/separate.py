"""Music removal: keep only the voice with Demucs (htdemucs, "vocals" stem).

The output has exactly the same length as the input, so every time stamp
(e.g. from diarization on the original audio) still points to the same moment.
Requires: pip install demucs   (model weights are downloaded on first use)
"""
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from ser.audio import load_audio

DEMUCS_SR = 44100


class DemucsSeparator:
    """Load Demucs once; calling it returns the vocals of a mono signal at the same rate and length."""

    def __init__(self, device: str | None = None, model_name: str = "htdemucs"):
        import torch
        from demucs.pretrained import get_model

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = get_model(model_name).to(self.device).eval()

    def __call__(self, y: np.ndarray, sr: int) -> np.ndarray:
        from demucs.apply import apply_model

        g = np.gcd(sr, DEMUCS_SR)
        x = resample_poly(y, DEMUCS_SR // g, sr // g).astype(np.float32)
        wav = self.torch.from_numpy(np.stack([x, x]))           # Demucs expects stereo
        ref = wav.mean(0)
        mean, std = ref.mean(), ref.std() + 1e-8
        with self.torch.no_grad():
            # split=True processes the signal in overlapping chunks to keep GPU memory low
            src = apply_model(self.model, ((wav - mean) / std)[None], device=self.device,
                              split=True, overlap=0.25, progress=False)[0]
        vocals = (src[self.model.sources.index("vocals")] * std + mean).mean(0).cpu().numpy()
        out = resample_poly(vocals, sr // g, DEMUCS_SR // g).astype(np.float32)
        return np.pad(out, (0, max(0, len(y) - len(out))))[: len(y)]   # exact original length


def demucs_vocals(path: str | Path, out_path: str | Path, sr: int = 16000, device: str | None = None,
                  model_name: str = "htdemucs") -> Path:
    """Write the vocals stem of `path` as `sr` Hz mono WAV to `out_path` and return it."""
    y = load_audio(path, sr=sr)
    out = DemucsSeparator(device, model_name)(y, sr)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_path, out, sr)
    return out_path
