"""Evaluate diarization and emotion prediction on a hand-labelled real recording.

The labels file (CSV, one row per stretch of speech you listened to):

    baslangic,bitis,konusmaci,duygu,not
    0.0,2.3,1,Uzgun,
    22.3,24.6,ikisi,,ust uste konusma

konusmaci: any name per person (1, 2, kadin, erkek...); "ikisi" = overlapped speech.
duygu: Kizgin / Sakin / Mutlu / Uzgun (empty = not scored).

What is measured:
  diarization   share of labelled single-speaker time that the RTTM gives to the
                right person (best one-to-one mapping of names), per RTTM given
  emotion       accuracy and macro-F1 over the labelled rows, for every combination of
                  audio     each --audio file (e.g. raw and Demucs)
                  model     each --model (.joblib from predict.py train)
                  grouping  oracle  = speaker normalization with the TRUE speakers
                            rttm    = speaker normalization with the diarization speakers
                            global  = no speaker normalization
                The oracle row shows how good emotion gets once diarization is perfect.

Usage:
    python scripts/eval_clip.py --labels data/test/tartisma1/etiketler.csv \\
        --audio data/test/tartisma1/tartisma1.wav data/test/tartisma1/tartisma1_demucs.wav \\
        --rttm results/diarization/tartisma1_demucs.rttm --device cuda

Writes results/clip_eval/<labels folder>/summary.csv and segments.csv.
"""
import argparse
import sys
import tempfile
from itertools import permutations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from predict import build_features  # noqa: E402
from train_eval import speaker_normalize  # noqa: E402
from ser.audio import load_audio  # noqa: E402

TR2EN = {"kizgin": "Angry", "kızgın": "Angry", "sakin": "Calm", "mutlu": "Happy", "uzgun": "Sad", "üzgün": "Sad"}
EN2TR = {"Angry": "Kizgin", "Calm": "Sakin", "Happy": "Mutlu", "Sad": "Uzgun"}
OVERLAP = "ikisi"


def read_labels(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"konusmaci": str, "duygu": str}).fillna({"duygu": "", "konusmaci": ""})
    df["konusmaci"] = df.konusmaci.str.strip()
    df["emotion"] = df.duygu.str.strip().str.lower().map(TR2EN)
    bad = df[(df.duygu.str.strip() != "") & df.emotion.isna()]
    if len(bad):
        raise SystemExit(f"Bilinmeyen duygu: {sorted(set(bad.duygu))} (Kizgin/Sakin/Mutlu/Uzgun)")
    return df


def read_rttm(path: Path) -> list[tuple[float, float, str]]:
    rows = [l.split() for l in open(path, encoding="utf-8") if l.startswith("SPEAKER")]
    return [(float(r[3]), float(r[3]) + float(r[4]), r[7]) for r in rows]


def overlap(a0, a1, b0, b1) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def rttm_speaker_of(row, turns) -> str:
    """Diarization speaker that covers most of a labelled row ("-" if none)."""
    cover = {}
    for s, e, k in turns:
        cover[k] = cover.get(k, 0.0) + overlap(row.baslangic, row.bitis, s, e)
    k = max(cover, key=cover.get) if cover else "-"
    return k if cover.get(k, 0) > 0 else "-"


def diarization_score(labels: pd.DataFrame, turns) -> tuple[float, dict]:
    """Share of labelled single-speaker time given to the right person, best name mapping."""
    solo = labels[labels.konusmaci != OVERLAP]
    true_names = sorted(set(solo.konusmaci))
    sys_names = sorted({k for _, _, k in turns})
    time = {(t, k): 0.0 for t in true_names for k in sys_names}
    for r in solo.itertuples():
        for s, e, k in turns:
            time[(r.konusmaci, k)] += overlap(r.baslangic, r.bitis, s, e)
    total = float((solo.bitis - solo.baslangic).sum())
    best, best_map = 0.0, {}
    pad = sys_names + ["-"] * max(0, len(true_names) - len(sys_names))
    for perm in permutations(pad, len(true_names)):
        got = sum(time.get((t, k), 0.0) for t, k in zip(true_names, perm))
        if got > best:
            best, best_map = got, dict(zip(true_names, perm))
    return best / total if total else 0.0, best_map


def cut_pieces(y, sr, rows: pd.DataFrame, max_len: float, out_dir: Path) -> list[tuple[int, Path, float]]:
    """(row index, piece wav, piece seconds): every labelled row cut into pieces of at most max_len s."""
    pieces = []
    for i, r in rows.iterrows():
        t = r.baslangic
        while t < r.bitis - 1e-6:
            t2 = min(r.bitis, t + max_len)
            if t2 - t >= 0.3:
                p = out_dir / f"r{i:03d}_{t:07.2f}.wav"
                sf.write(p, y[int(t * sr): int(t2 * sr)], sr)
                pieces.append((i, p, t2 - t))
            t = t2
    return pieces


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--audio", type=Path, nargs="+", required=True, help="one or more versions of the same clip")
    ap.add_argument("--rttm", type=Path, nargs="*", default=[], help="diarization output(s) to score")
    ap.add_argument("--model", type=Path, nargs="*", help="predict.py .joblib files (default: all in models/)")
    ap.add_argument("--max-len", type=float, default=3.0, help="longest piece fed to the model (s)")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    labels = read_labels(args.labels)
    models = args.model or sorted((ROOT / "models").glob("*.joblib"))
    if not models:
        raise SystemExit("models/ içinde model yok; önce: python scripts/predict.py train --feature whisper_small@12")
    out_dir = ROOT / "results" / "clip_eval" / args.labels.parent.name
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Diarization
    rttms = {p.stem: read_rttm(p) for p in args.rttm}
    print("== Konuşmacı ayrımı (etiketli tek-konuşmacılı sürenin doğru kişiye verilen payı)")
    for name, turns in rttms.items():
        score, mapping = diarization_score(labels, turns)
        print(f"  {name:30s} {score:6.1%}   eşleme: {mapping}")
    n_ov = (labels.konusmaci == OVERLAP).sum()
    if n_ov:
        print(f"  ({n_ov} satır üst üste konuşma: duygu puanına girmez)")

    # 2) Emotion
    scored = labels[(labels.konusmaci != OVERLAP) & labels.emotion.notna()].copy()
    print(f"\n== Duygu: {len(scored)} etiketli satır | dağılım "
          f"{scored.emotion.map(EN2TR).value_counts().to_dict()}")
    groupings = {"oracle": scored.konusmaci.to_numpy()}
    for name, turns in rttms.items():
        groupings[f"rttm:{name}"] = np.array([rttm_speaker_of(r, turns) for r in scored.itertuples()])
    groupings["global"] = None

    rows, seg_rows = [], []
    for audio in args.audio:
        if not audio.is_file():
            raise SystemExit(f"Dosya bulunamadı: {audio}")
        for mp in models:
            bundle = joblib.load(mp)
            sr, lab = bundle["sr"], bundle["labels"]
            y = load_audio(audio, sr=sr)
            with tempfile.TemporaryDirectory() as tmp:
                pieces = cut_pieces(y, sr, scored, args.max_len, Path(tmp))
                X = build_features(bundle["feature"], [p for _, p, _ in pieces], sr, args.device)
            row_of = np.array([i for i, _, _ in pieces])
            dur = np.array([d for _, _, d in pieces])
            for gname, spk_of_row in groupings.items():
                if spk_of_row is None:
                    model, Xn = bundle["global_model"], X
                else:
                    spk = pd.Series(spk_of_row, index=scored.index)[row_of].to_numpy()
                    model = bundle["speaker_model"]
                    Xn = speaker_normalize(X, spk, np.ones(len(X), dtype=bool))
                order = [list(model.classes_).index(c) for c in lab]
                P = model.predict_proba(Xn)[:, order]
                pred = {}
                for i in scored.index:  # duration-weighted mean over the pieces of a row
                    m = row_of == i
                    pred[i] = lab[int(np.argmax((P[m] * dur[m, None]).sum(0)))] if m.any() else "Calm"
                yt = scored.emotion.to_numpy()
                yp = np.array([pred[i] for i in scored.index])
                rows.append({"audio": audio.stem, "model": mp.stem.replace("turev_", ""), "grouping": gname,
                             "accuracy": float((yt == yp).mean()),
                             "macro_f1": float(f1_score(yt, yp, labels=sorted(set(yt)), average="macro"))})
                for i, p in zip(scored.index, yp):
                    seg_rows.append({"audio": audio.stem, "model": rows[-1]["model"], "grouping": gname,
                                     "baslangic": scored.at[i, "baslangic"], "bitis": scored.at[i, "bitis"],
                                     "konusmaci": scored.at[i, "konusmaci"],
                                     "gercek": EN2TR[scored.at[i, "emotion"]], "tahmin": EN2TR[p]})

    summary = pd.DataFrame(rows).sort_values(["accuracy", "macro_f1"], ascending=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    pd.DataFrame(seg_rows).to_csv(out_dir / "segments.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\n-> {out_dir}")


if __name__ == "__main__":
    main()
