"""Build an augmented TurEV-DB that looks more like the real pipeline's input.

For every speaker and emotion, N new ~2 s utterances are made from random words
of that speaker and emotion, then degraded with one of:
    clean      only the concatenation
    noise      white / pink / brown noise at 5-20 dB SNR
    music      a random stretch of a file from --music-dir at 0-15 dB SNR (optional)
    room       synthetic reverberation
    tv         compression + light noise (broadcast-like)
With --demucs every degraded utterance is also passed through Demucs, exactly as
analyze.py does with real recordings, so the model learns Demucs artefacts too.

The original clips are kept in the manifest (aug = orig). Every new clip belongs to
one speaker, so the speaker-wise LOSO folds stay valid.

    python scripts/augment_turev.py --per-class 40 --demucs --device cuda
    python scripts/extract_features.py --config configs/turev_aug.yaml --feature whisper_small --loudness-norm --device cuda
    python scripts/predict.py --config configs/turev_aug.yaml train --feature whisper_small@12

Outputs: data/processed/turev_aug/*.wav and data/manifests/turev_aug.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ser.audio import load_audio  # noqa: E402
from ser.augment import add_noise, colored_noise, compress, concat_words, reverb  # noqa: E402

SR = 16000


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="data/manifests/turev.csv")
    ap.add_argument("--out-dir", default="data/processed/turev_aug")
    ap.add_argument("--out-manifest", default="data/manifests/turev_aug.csv")
    ap.add_argument("--per-class", type=int, default=40, help="new utterances per speaker and emotion")
    ap.add_argument("--target-sec", type=float, default=1.8, help="stop adding words once this long (s)")
    ap.add_argument("--music-dir", type=Path, help="folder of background music/noise files (optional)")
    ap.add_argument("--demucs", action="store_true", help="pass every new utterance through Demucs")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    df = pd.read_csv(ROOT / args.manifest, dtype={"speaker": str})
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    music = sorted(p for p in args.music_dir.rglob("*") if p.suffix.lower() in (".wav", ".flac", ".mp3", ".ogg")) \
        if args.music_dir else []
    kinds = ["clean", "noise", "room", "tv"] + (["music"] if music else [])
    cache = {}

    def clip(path: str) -> np.ndarray:
        if path not in cache:
            cache[path] = load_audio(ROOT / path, sr=SR)
        return cache[path]

    sep = None
    if args.demucs:
        from ser.separate import DemucsSeparator
        sep = DemucsSeparator(device=args.device)

    rows = []
    groups = list(df.groupby(["speaker", "label"]))
    for (spk, lab), g in tqdm(groups, desc="augment"):
        paths = g.path.tolist()
        for i in range(args.per_class):
            # Add random words until the utterance is about 2 s, like the inference windows
            order = rng.permutation(len(paths))
            pick, total = [], 0.0
            for j in order:
                pick.append(j)
                total += len(clip(paths[j])) / SR + 0.15
                if total >= args.target_sec:
                    break
            y = concat_words([clip(paths[j]) for j in pick], SR, rng)
            kind = kinds[i % len(kinds)]
            if kind == "noise":
                y = add_noise(y, colored_noise(len(y), rng.choice(["white", "pink", "brown"]), rng), rng.uniform(5, 20))
            elif kind == "room":
                y = reverb(y, SR, rng)
            elif kind == "tv":
                y = add_noise(compress(y, SR), colored_noise(len(y), "pink", rng), rng.uniform(15, 25))
            elif kind == "music":
                m = load_audio(music[int(rng.integers(len(music)))], sr=SR)
                start = int(rng.integers(0, max(1, len(m) - len(y))))
                y = add_noise(y, m[start:], rng.uniform(0, 15))
            peak = np.max(np.abs(y))
            if peak > 0.99:
                y = y / peak * 0.99
            if sep is not None:
                y = sep(y, SR)
            name = f"{spk}_{lab}_{i:03d}_{kind}.wav"
            sf.write(out_dir / name, y, SR)
            words = "+".join(Path(paths[j]).stem.split("_", 1)[-1] for j in pick)
            rows.append({"path": f"{args.out_dir}/{name}", "speaker": spk, "label": lab, "word": words,
                         "duration": round(len(y) / SR, 2), "dataset": "turev-aug", "aug": kind})

    orig = df.assign(aug="orig")
    out = pd.concat([orig, pd.DataFrame(rows)], ignore_index=True)
    out.to_csv(ROOT / args.out_manifest, index=False)
    print(f"{len(rows)} yeni + {len(orig)} orijinal = {len(out)} klip -> {args.out_manifest}")
    print(out[out.aug != "orig"].groupby("aug").duration.describe()[["count", "mean"]].round(2))


if __name__ == "__main__":
    main()
