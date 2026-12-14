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


def demucs_vocals(path: str | Path, out_path: str | Path, sr: int = 16000, device: str | None = None,
                  model_name: str = "htdemucs") -> Path:
    """Write the vocals stem of `path` as `sr` Hz mono WAV to `out_path` and return it."""
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = get_model(model_name).to(device).eval()

    y = load_audio(path, sr=DEMUCS_SR)                      # mono float32 at 44.1 kHz
    wav = torch.from_numpy(np.stack([y, y]))                # Demucs expects stereo
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    with torch.no_grad():
        # split=True processes the signal in overlapping chunks to keep GPU memory low
        sources = apply_model(model, ((wav - mean) / std)[None], device=device,
                              split=True, overlap=0.25, progress=False)[0]
    vocals = (sources[model.sources.index("vocals")] * std + mean).mean(0).cpu().numpy()

    g = np.gcd(sr, DEMUCS_SR)
    out = resample_poly(vocals, sr // g, DEMUCS_SR // g).astype(np.float32)
    n = int(round(len(y) * sr / DEMUCS_SR))                  # keep the exact original length
    out = np.pad(out, (0, max(0, n - len(out))))[:n]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_path, out, sr)
    return out_path
