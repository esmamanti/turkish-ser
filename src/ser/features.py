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
from functools import partial

from ser.audio import load_audio, rms_normalize, telephone


def _load(path: str | Path, sr: int, loudness_norm: bool, channel: str = "clean") -> np.ndarray:
    y = load_audio(path, sr=sr)
    if channel == "telephone":
        # Seed from the file name so every run degrades a clip the same way
        y = telephone(y, sr, seed=zlib.crc32(Path(path).name.encode()))
    return rms_normalize(y) if loudness_norm else y


def egemaps(paths: Iterable[str | Path], sr: int = 16000, loudness_norm: bool = False, channel: str = "clean",
            feature_set: str = "eGeMAPSv02") -> tuple[np.ndarray, list[str]]:
    """openSMILE functionals: eGeMAPSv02 (88 features) by default, or ComParE_2016 (6373)."""
    import opensmile

    smile = opensmile.Smile(
        feature_set=getattr(opensmile.FeatureSet, feature_set),
        feature_level=opensmile.FeatureLevel.Functionals,
    )
    rows = []
    for p in tqdm(list(paths), desc=feature_set):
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


def emotion2vec_scores(
    paths: Iterable[str | Path],
    sr: int = 16000,
    loudness_norm: bool = False,
    channel: str = "clean",
    model_id: str = "emotion2vec/emotion2vec_plus_large",
    hub: str = "hf",
    device: str = "cpu",
) -> tuple[np.ndarray, list[str]]:
    """emotion2vec+ class scores for angry, neutral, happy, sad (its own head, no training).

    Used for zero-shot tests: ser.classifiers.ScorePassThrough turns these columns into
    Angry / Calm / Happy / Sad probabilities (neutral -> Calm, as in zero_shot_e2v.py).
    """
    from funasr import AutoModel

    want = ["angry", "neutral", "happy", "sad"]
    model = AutoModel(model=model_id, hub=hub, device=device, disable_update=True)
    rows = []
    for p in tqdm(list(paths), desc="emotion2vec+ scores"):
        y = _load(p, sr, loudness_norm, channel)
        res = model.generate(y, granularity="utterance", extract_embedding=False)[0]
        names = [str(l).split("/")[-1].strip().lower() for l in res["labels"]]
        rows.append([float(res["scores"][names.index(k)]) for k in want])
    return np.asarray(rows, dtype=np.float32), want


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


def mfcc_ext(paths: Iterable[str | Path], sr: int = 16000, loudness_norm: bool = False,
             channel: str = "clean", n_mfcc: int = 20) -> tuple[np.ndarray, list[str]]:
    """Richer spectral statistics: MFCC + deltas, spectral contrast, flatness, rolloff, ZCR.

    Each frame-level descriptor is summarized with mean, std, 10/50/90th percentiles,
    skewness and kurtosis, so the classifier sees the shape of the distribution, not
    only its centre.
    """
    import librosa
    from scipy.stats import kurtosis, skew

    hop, nfft = 160, 512
    rows, names = [], None
    for p in tqdm(list(paths), desc="mfcc_ext"):
        y = _load(p, sr, loudness_norm, channel)
        m = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, n_fft=nfft, hop_length=hop)
        width = min(9, m.shape[1] if m.shape[1] % 2 else m.shape[1] - 1)
        d1 = librosa.feature.delta(m, width=max(3, width))
        S = np.abs(librosa.stft(y, n_fft=nfft, hop_length=hop))
        blocks = {
            "mfcc": m, "dmfcc": d1,
            "contrast": librosa.feature.spectral_contrast(S=S, sr=sr, n_bands=6),
            "flatness": librosa.feature.spectral_flatness(S=S),
            "rolloff": librosa.feature.spectral_rolloff(S=S, sr=sr) / (sr / 2),
            "zcr": librosa.feature.zero_crossing_rate(y, frame_length=nfft, hop_length=hop),
        }
        F = np.vstack(list(blocks.values()))
        q = np.percentile(F, [10, 50, 90], axis=1)
        stats = [F.mean(1), F.std(1), q[0], q[1], q[2], skew(F, axis=1), kurtosis(F, axis=1)]
        rows.append(np.nan_to_num(np.concatenate(stats)))
        if names is None:
            base = [f"{k}{i}" for k, v in blocks.items() for i in range(v.shape[0])]
            names = [f"{b}_{st}" for st in ("mean", "std", "p10", "p50", "p90", "skew", "kurt") for b in base]
    return np.asarray(rows, dtype=np.float32), names


def hf_layers(
    paths: Iterable[str | Path],
    sr: int = 16000,
    loudness_norm: bool = False,
    channel: str = "clean",
    model_id: str = "microsoft/wavlm-base-plus",
    device: str = "cpu",
    window_sec: float | None = None,
    adapter_dir: str | Path | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Mean-pooled hidden states of EVERY layer of a Hugging Face speech encoder.

    Returns X with shape (n_clips, n_layers + 1, hidden_size); index 0 is the
    input embedding layer. Pick a layer later with "<feature>@<k>" in train_eval.
    Whisper: only the encoder is used; frames past the real audio length (the
    input is padded to 30 s) are excluded from the mean. With `window_sec` the
    encoder runs on that window instead of 30 s (positional embeddings are cut),
    which is how finetune_hf.py feeds Whisper; useful to compare the two.
    With `adapter_dir` a LoRA adapter from finetune_lora.py is merged into the model
    first, giving the fine-tuned encoder's embeddings (needs: pip install peft).
    Requires: pip install transformers torch
    """
    import torch
    from transformers import AutoFeatureExtractor, AutoModel

    is_whisper = "whisper" in model_id.lower()
    fe = AutoFeatureExtractor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id)
    if adapter_dir is not None:
        from peft import PeftModel

        adapter_dir = Path(adapter_dir)
        if not adapter_dir.is_absolute():
            adapter_dir = Path(__file__).resolve().parents[2] / adapter_dir
        if not adapter_dir.exists():
            raise SystemExit(f"LoRA adapter yok: {adapter_dir} (önce finetune_lora.py --mode final)")
        model = PeftModel.from_pretrained(model, str(adapter_dir)).merge_and_unload()
    encoder = model.get_encoder() if is_whisper else model
    max_frames = None
    if is_whisper and window_sec:
        from ser.models import shorten_whisper_encoder

        max_frames = int(window_sec * 100)
        shorten_whisper_encoder(encoder, max_frames // 2)
    encoder.to(device).eval()

    rows = []
    for p in tqdm(list(paths), desc=model_id.split("/")[-1]):
        y = _load(p, sr, loudness_norm, channel)
        if max_frames:
            y = y[: int(sr * max_frames / 100)]
        inputs = fe(y, sampling_rate=sr, return_tensors="pt")
        with torch.no_grad():
            if is_whisper:
                feats = inputs.input_features[..., :max_frames] if max_frames else inputs.input_features
                out = encoder(feats.to(device), output_hidden_states=True)
                n = max(1, int(np.ceil(len(y) / sr * 50)))  # encoder runs at 50 frames/s
            else:
                out = encoder(inputs.input_values.to(device), output_hidden_states=True)
                n = None
        layers = [h[0, :n].mean(dim=0).cpu().numpy() for h in out.hidden_states]
        rows.append(np.stack(layers))
    X = np.stack(rows).astype(np.float32)
    return X, [f"dim{i}" for i in range(X.shape[2])]


EXTRACTORS = {
    "egemaps": egemaps,
    "mfcc": mfcc_stats,
    # Larger hand-crafted sets
    "compare": partial(egemaps, feature_set="ComParE_2016"),
    "mfcc_ext": mfcc_ext,
    "emotion2vec": emotion2vec,
    "emotion2vec_plus_base": partial(emotion2vec, model_id="emotion2vec/emotion2vec_plus_base"),
    "emotion2vec_plus_large": partial(emotion2vec, model_id="emotion2vec/emotion2vec_plus_large"),
    "emotion2vec_plus_large_scores": emotion2vec_scores,
    "wavlm_base_plus": partial(hf_layers, model_id="microsoft/wavlm-base-plus"),
    "whisper_small": partial(hf_layers, model_id="openai/whisper-small"),
    "whisper_medium": partial(hf_layers, model_id="openai/whisper-medium"),
    # Whisper on a 2.5 s window, as in fine-tuning (diagnostic for the shortened input)
    "whisper_small_short": partial(hf_layers, model_id="openai/whisper-small", window_sec=2.5),
    # Whisper-small with the LoRA adapter of finetune_lora.py --mode final merged in
    "whisper_small_lora": partial(hf_layers, model_id="openai/whisper-small",
                                  adapter_dir="models/lora/turev_whisper_small_lora_r8"),
    # English emotion model (audEERING, MSP-Podcast) after LoRA fine-tuning on Turkish
    "w2v2_msp_dim_lora": partial(hf_layers, model_id="audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim",
                                 adapter_dir="models/lora/turev_w2v2_msp_dim_lora_r8"),
    # English models already fine-tuned for emotion (IEMOCAP / MSP-Podcast); none saw TurEV-DB
    "w2v2_superb_er": partial(hf_layers, model_id="superb/wav2vec2-base-superb-er"),
    "hubert_large_superb_er": partial(hf_layers, model_id="superb/hubert-large-superb-er"),
    "w2v2_msp_dim": partial(hf_layers, model_id="audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"),
}
