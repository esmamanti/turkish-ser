"""Download an extra (non-Turkish) emotion corpus and convert it to the TurEV layout.

Why: TurEV has only 1,735 single words from 6 acted speakers. Studies on other
languages show arousal transfers across languages with little data, while
valence (Calm vs Sad, the weak point on our real clips) needs much more data.
Adding other corpora to training is the cheapest way to get more of it.

Corpora (both are downloaded from Hugging Face mirrors, stay in data/, never pushed):
    cremad   CREMA-D, English, 91 acted speakers, 12 sentences          (ODbL)
             ANG -> Angry, HAP -> Happy, NEU -> Calm, SAD -> Sad      (DIS, FEA dropped)
    meld     MELD, English, dialogues from the TV series Friends       (GPL-3.0)
             anger -> Angry, joy -> Happy, neutral -> Calm, sadness -> Sad
             closest to our real clips (TV drama, conversation, background sound)
    kazemo   KazEmoTTS, Kazakh (Turkic), 3 professional narrators, read studio speech (CC BY-NC 4.0)
             huggingface.co/datasets/issai/KazEmoTTS, EmoKaz.zip (10.5 GB; only the chosen clips are unpacked)
             angry -> Angry, happy -> Happy, neutral -> Calm, sad -> Sad   (scared, surprised dropped)
    shemo    ShEMO, Persian, 87 speakers, semi-natural radio plays        (free for academic use)
             downloaded from github.com/mansourehk/ShEMO (female.zip, male.zip)
             A -> Angry, H -> Happy, N -> Calm, S -> Sad                (F fear, W surprise dropped)

Neutral -> Calm is an assumption (TurEV has no neutral class), as in zero_shot_e2v.py.
At most --per-class clips per emotion are kept (random, seed 0), so one class
(MELD neutral) does not swamp the rest.

Writes
    data/processed/<corpus>_16k/<Label>/<id>.wav   16 kHz mono
    data/manifests/<corpus>.csv                    path, speaker, label, word, duration, dataset
    configs/<corpus>.yaml                          for extract_features.py

    python scripts/prepare_extra.py meld
    python scripts/prepare_extra.py cremad
    python scripts/extract_features.py --config configs/meld.yaml --feature whisper_small --loudness-norm --device cuda
"""
import argparse
import re
import shutil
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))
from ser.audio import load_audio  # noqa: E402

SR = 16000
LABELS = ["Angry", "Calm", "Happy", "Sad"]
CREMAD_MAP = {"ANG": "Angry", "HAP": "Happy", "NEU": "Calm", "SAD": "Sad"}
SHEMO_MAP = {"A": "Angry", "H": "Happy", "N": "Calm", "S": "Sad"}
SHEMO_URL = "https://github.com/mansourehk/ShEMO/raw/HEAD/{}.zip"
MELD_MAP = {"anger": "Angry", "joy": "Happy", "neutral": "Calm", "sadness": "Sad"}


def cremad(raw: Path, repo: str) -> pd.DataFrame:
    """Rows (src, speaker, label, word) from the original file names, e.g. 1001_DFA_ANG_XX.wav."""
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=repo, repo_type="dataset", local_dir=raw, allow_patterns=["*.wav"])
    rows = []
    for p in raw.rglob("*.wav"):
        m = re.match(r"(\d{4})_([A-Z]{3})_([A-Z]{3})_", p.name)
        if m and m.group(3) in CREMAD_MAP:
            rows.append({"src": p, "speaker": f"cremad_{m.group(1)}", "label": CREMAD_MAP[m.group(3)],
                         "word": m.group(2), "id": p.stem})
    if not rows:
        raise SystemExit(f"{raw} içinde CREMA-D adlı (1001_DFA_ANG_XX.wav) dosya bulunamadı; --repo ile başka kopya dene")
    return pd.DataFrame(rows)


KAZEMO_MAP = {"angry": "Angry", "happy": "Happy", "neutral": "Calm", "sad": "Sad"}
AUDIO_EXT = (".wav", ".flac", ".mp3", ".ogg")


def kazemo(raw: Path, repo: str, per_class: int) -> pd.DataFrame:
    """Pick clips straight from EmoKaz.zip without unpacking all 10.5 GB.

    The emotion is the first of angry/happy/neutral/sad found in the file name or its folders;
    the speaker is a narrator folder (F1, M1, M2) if there is one, otherwise the part of the
    file name before the emotion (e.g. 399172782_angry_69890 -> 399172782).
    """
    import zipfile

    raw.mkdir(parents=True, exist_ok=True)
    z = raw / "EmoKaz.zip"
    if not z.exists():
        from huggingface_hub import hf_hub_download

        try:
            hf_hub_download(repo, "EmoKaz.zip", repo_type="dataset", local_dir=raw)
        except Exception as e:  # gated dataset: accept the terms on the page and log in first
            raise SystemExit(f"İndirilemedi ({type(e).__name__}). huggingface.co/datasets/{repo} sayfasında "
                             f"erişim koşullarını kabul et, 'huggingface-cli login' ile giriş yap ve tekrar dene; "
                             f"ya da EmoKaz.zip'i elle indirip {raw} klasörüne koy.")
    rows = []
    with zipfile.ZipFile(z) as f:
        names = [n for n in f.namelist() if n.lower().endswith(AUDIO_EXT)]
        for n in names:
            parts = re.split(r"[/\\_\-.]", n.lower())
            emo = next((p for p in parts if p in KAZEMO_MAP), None)
            if emo is None:
                continue
            folders = n.split("/")[:-1]
            narrator = next((d for d in folders if re.fullmatch(r"[FMfm]\d", d)), None)
            stem = Path(n).stem
            spk = narrator.upper() if narrator else stem.lower().split(emo)[0].strip("_-") or "unknown"
            rows.append({"member": n, "speaker": f"kazemo_{spk}", "label": KAZEMO_MAP[emo],
                         "word": "", "id": stem})
        if not rows:
            raise SystemExit(f"{z} içinde duygu adı geçen ses dosyası bulunamadı; ilk dosyalar: {names[:5]}")
        df = pd.DataFrame(rows)
        rng = np.random.default_rng(0)
        keep = []
        for lab in LABELS:
            idx = np.flatnonzero(df.label.to_numpy() == lab)
            keep.extend(rng.permutation(idx)[: per_class * 2])
        df = df.iloc[sorted(keep)].reset_index(drop=True)
        out = raw / "audio"
        for m in tqdm(df.member, desc="zip'ten çıkarılıyor"):
            if not (out / m).exists():
                f.extract(m, out)
    df["src"] = [out / m for m in df.member]
    print(f"  konuşmacılar: {sorted(df.speaker.unique())[:10]}")
    return df.drop(columns="member")


def shemo(raw: Path) -> pd.DataFrame:
    """Rows from file names [sex][speaker][emotion][utterance], e.g. F03S02.wav = female 03, sadness."""
    import urllib.request
    import zipfile

    raw.mkdir(parents=True, exist_ok=True)
    for part in ("female", "male"):
        z = raw / f"{part}.zip"
        if not z.exists():
            print(f"  indiriliyor: {SHEMO_URL.format(part)}")
            urllib.request.urlretrieve(SHEMO_URL.format(part), z)
        with zipfile.ZipFile(z) as f:
            f.extractall(raw / "audio")
    rows = []
    for p in (raw / "audio").rglob("*.wav"):
        m = re.match(r"([FM])(\d{2})([AFHNSW])(\d{2})", p.stem)
        if m and m.group(3) in SHEMO_MAP:
            rows.append({"src": p, "speaker": f"shemo_{m.group(1)}{m.group(2)}", "label": SHEMO_MAP[m.group(3)],
                         "word": "", "id": p.stem})
    if not rows:
        raise SystemExit(f"{raw / 'audio'} içinde ShEMO adlı (F03S02.wav) dosya bulunamadı; "
                         f"female.zip ve male.zip'i elle indirip {raw} klasörüne koy")
    return pd.DataFrame(rows)


def meld(raw: Path, repo: str, splits: list[str]) -> pd.DataFrame:
    """Rows from the MELD csvs; audio is <split>/dia<D>_utt<U>.flac inside archive/<split>.tar.gz."""
    from huggingface_hub import hf_hub_download

    frames = []
    for split in splits:
        csv = Path(hf_hub_download(repo, f"{split}.csv", repo_type="dataset", local_dir=raw))
        tgz = Path(hf_hub_download(repo, f"archive/{split}.tar.gz", repo_type="dataset", local_dir=raw))
        out = raw / "audio"
        if not (out / split).exists():
            print(f"  açılıyor: {tgz.name}")
            with tarfile.open(tgz) as t:
                try:
                    t.extractall(out, filter="data")
                except TypeError:  # Python without tar filters
                    t.extractall(out)
        df = pd.read_csv(csv)
        df["emo"] = df["Emotion"].astype(str).str.lower().str.strip()
        df = df[df.emo.isin(MELD_MAP)]
        ids = "dia" + df.Dialogue_ID.astype(str) + "_utt" + df.Utterance_ID.astype(str)
        spk_col = "Speaker" if "Speaker" in df.columns else None
        frames.append(pd.DataFrame({
            "src": [out / split / f"{i}.flac" for i in ids],
            # Friends characters recur in every episode; without the column, one dialogue = one group
            "speaker": ("meld_" + df[spk_col].astype(str).str.replace(r"\W+", "_", regex=True)) if spk_col
            else ("meld_" + split + "_dia" + df.Dialogue_ID.astype(str)),
            "label": df.emo.map(MELD_MAP).to_numpy(),
            "word": df["Utterance"].astype(str).str.slice(0, 80).to_numpy(),
            "id": (split + "_" + ids).to_numpy()}))
    rows = pd.concat(frames, ignore_index=True)
    missing = ~rows.src.map(Path.exists)
    if missing.any():
        print(f"  ! {int(missing.sum())} ses dosyası arşivde yok, atlandı")
    return rows[~missing].reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corpus", choices=["cremad", "meld", "shemo", "kazemo"])
    ap.add_argument("--per-class", type=int, default=1500, help="most clips kept per emotion")
    ap.add_argument("--min-sec", type=float, default=0.6)
    ap.add_argument("--max-sec", type=float, default=12.0)
    ap.add_argument("--meld-splits", nargs="*", default=["train", "dev"], help="MELD test is left out")
    ap.add_argument("--repo", help="Hugging Face dataset repo (default: MahiA/CREMA-D or ajyy/MELD_audio)")
    ap.add_argument("--delete-raw", action="store_true",
                    help="delete the downloaded originals in data/raw/<corpus> afterwards (they are kept by default)")
    args = ap.parse_args()

    name = args.corpus
    raw = ROOT / "data" / "raw" / name
    proc = ROOT / "data" / "processed" / f"{name}_16k"
    print(f"== {name}: indiriliyor -> {raw}")
    if name == "cremad":
        rows = cremad(raw, args.repo or "MahiA/CREMA-D")
    elif name == "shemo":
        rows = shemo(raw)
    elif name == "kazemo":
        rows = kazemo(raw, args.repo or "issai/KazEmoTTS", args.per_class)
    else:
        rows = meld(raw, args.repo or "ajyy/MELD_audio", args.meld_splits)
    print("  bulunan:", rows.label.value_counts().to_dict())

    rng = np.random.default_rng(0)
    keep = []
    for lab in LABELS:
        idx = np.flatnonzero(rows.label.to_numpy() == lab)
        keep.extend(rng.permutation(idx)[: args.per_class * 2])  # extra margin for clips dropped by length
    rows = rows.iloc[sorted(keep)].reset_index(drop=True)

    out_rows, kept = [], {k: 0 for k in LABELS}
    for r in tqdm(list(rows.itertuples()), desc="16 kHz wav"):
        if kept[r.label] >= args.per_class:
            continue
        try:
            y = load_audio(r.src, sr=SR)
        except Exception as e:  # a few MELD files are broken
            print(f"  ! okunamadı {r.src.name}: {e}")
            continue
        dur = len(y) / SR
        if not args.min_sec <= dur <= args.max_sec:
            continue
        dst = proc / r.label / f"{r.id}.wav"
        dst.parent.mkdir(parents=True, exist_ok=True)
        sf.write(dst, y, SR)
        kept[r.label] += 1
        out_rows.append({"path": dst.relative_to(ROOT).as_posix(), "speaker": r.speaker, "label": r.label,
                         "word": r.word, "duration": round(dur, 2), "dataset": name})

    man = pd.DataFrame(out_rows).sort_values("path").reset_index(drop=True)
    man_path = ROOT / "data" / "manifests" / f"{name}.csv"
    man_path.parent.mkdir(parents=True, exist_ok=True)
    man.to_csv(man_path, index=False)
    cfg = {"processed_dir": proc.relative_to(ROOT).as_posix(), "manifest": man_path.relative_to(ROOT).as_posix(),
           "sample_rate": SR, "labels": LABELS, "name": name, "features_dir": "data/features",
           "results_dir": "results", "neutral_label": "Calm"}
    (ROOT / "configs" / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"  tutulan: {kept} | {man.speaker.nunique()} konuşmacı | {man.duration.sum() / 3600:.1f} saat")
    print(f"-> {man_path.relative_to(ROOT)}, configs/{name}.yaml")
    if args.delete_raw:
        shutil.rmtree(raw, ignore_errors=True)
        print(f"  {raw.relative_to(ROOT)} silindi")
    else:
        print(f"  ham indirme {raw.relative_to(ROOT)} içinde duruyor; yer açmak için --delete-raw ile tekrar çalıştır")
    print(f"\nsonraki: python scripts/extract_features.py --config configs/{name}.yaml "
          f"--feature whisper_small --loudness-norm --device cuda")


if __name__ == "__main__":
    main()
