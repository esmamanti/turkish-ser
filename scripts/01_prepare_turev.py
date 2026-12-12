"""Build the TurEV-DB manifest, a 16 kHz copy of the audio and the LOSO splits.

File names look like  <speaker>_<emotion code>_<word>.wav  inside
"Sound Source/<Emotion>/". The emotion code (kz/sk/mt/hl) must agree with
the folder; any file where it does not is reported and dropped.

Usage:
    python scripts/01_prepare_turev.py --config configs/data.yaml
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import soundfile as sf
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ser.data.audio import load_audio  # noqa: E402

CODE_TO_LABEL = {"kz": "Angry", "sk": "Calm", "mt": "Happy", "hl": "Sad"}
# Known typos in TurEV-DB word names
WORD_FIXES = {"ogul1": "ogul"}


def parse_files(raw_dir: Path) -> pd.DataFrame:
    rows, problems = [], []
    for wav in sorted((raw_dir / "Sound Source").glob("*/*.wav")):
        folder_label = wav.parent.name
        parts = wav.stem.split("_")
        if len(parts) < 3:
            problems.append((wav.name, "unexpected file name"))
            continue
        speaker, code, word = parts[0], parts[1], "_".join(parts[2:])
        code_label = CODE_TO_LABEL.get(code)
        if code_label != folder_label:
            problems.append((wav.name, f"code {code} != folder {folder_label}"))
            continue
        rows.append({
            "src_path": wav.as_posix(),
            "speaker": speaker,
            "label": folder_label,
            "word": WORD_FIXES.get(word, word),
        })
    for name, why in problems:
        print(f"[skip] {name}: {why}")
    return pd.DataFrame(rows)


def make_loso_splits(df: pd.DataFrame, train_only: list[str]) -> dict:
    """One fold per test speaker; train-only speakers never appear in a test set."""
    speakers = sorted(df.speaker.unique())
    test_speakers = [s for s in speakers if s not in train_only]
    folds = []
    for i, s in enumerate(test_speakers):
        folds.append({
            "fold": i,
            "test_speakers": [s],
            "train_speakers": [x for x in speakers if x != s],
        })
    return {"scheme": "leave-one-speaker-out", "train_only_speakers": train_only, "folds": folds}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / args.config, encoding="utf-8"))

    raw_dir = ROOT / cfg["raw_dir"]
    out_dir = ROOT / cfg["processed_dir"]
    sr = int(cfg["sample_rate"])
    if not (raw_dir / "Sound Source").exists():
        sys.exit(f"Not found: {raw_dir / 'Sound Source'} — clone TurEV-DB into {cfg['raw_dir']} first.")

    df = parse_files(raw_dir)
    print(f"{len(df)} files, {df.speaker.nunique()} speakers, {df.word.nunique()} words")

    durations, paths = [], []
    for r in tqdm(df.itertuples(), total=len(df), desc="resample"):
        y = load_audio(r.src_path, sr=sr)
        dst = out_dir / r.label / f"{r.speaker}_{r.word}.wav"
        dst.parent.mkdir(parents=True, exist_ok=True)
        sf.write(dst, y, sr, subtype="PCM_16")
        durations.append(len(y) / sr)
        paths.append(dst.relative_to(ROOT).as_posix())
    df["path"] = paths
    df["duration"] = [round(d, 3) for d in durations]
    df["dataset"] = "turev-db"

    manifest = ROOT / cfg["manifest"]
    manifest.parent.mkdir(parents=True, exist_ok=True)
    df[["path", "speaker", "label", "word", "duration", "dataset"]].to_csv(manifest, index=False)

    splits = make_loso_splits(df, [str(s) for s in cfg.get("train_only_speakers", [])])
    split_path = ROOT / cfg["splits"]
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text(json.dumps(splits, indent=2), encoding="utf-8")

    print("\nRecordings per speaker x label:")
    print(pd.crosstab(df.speaker, df.label, margins=True))
    print(f"\nManifest -> {manifest.relative_to(ROOT)}")
    print(f"Splits   -> {split_path.relative_to(ROOT)} ({len(splits['folds'])} folds)")


if __name__ == "__main__":
    main()
