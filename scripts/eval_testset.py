"""Evaluate the whole real-recording test set (every folder in data/test/) at once.

Each test clip lives in data/test/<name>/ with
    <name>.wav        original audio (with music)
    etiketler.csv     hand labels (see eval_clip.py for the format)
and has been run through analyze.py, which made results/analiz/<name>/ with
    konusmacilar.rttm   diarization on the original audio
    ses_muziksiz.wav    Demucs vocals

For every model x audio version (ham / muziksiz) x grouping (global / rttm / oracle)
the labelled rows of ALL clips are pooled and scored (accuracy, macro-F1, per-class
recall), next to the "always predict the most common class" baseline.

The piece-level features and class probabilities are saved as well, so changes to
the decision step (normalization, calibration) can be tried later without
re-extracting features.

    python scripts/eval_testset.py --device cuda

Outputs in results/testset/: summary.csv, rows.csv, pieces_<model>_<audio>.npz
"""
import argparse
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from eval_clip import EN2TR, OVERLAP, cut_pieces, diarization_score, read_labels, read_rttm, rttm_speaker_of  # noqa: E402
from predict import build_features  # noqa: E402
from train_eval import speaker_normalize  # noqa: E402
from ser.audio import load_audio  # noqa: E402


def load_clips(test_dir: Path) -> list[dict]:
    clips = []
    for d in sorted(p for p in test_dir.iterdir() if (p / "etiketler.csv").exists()):
        name = d.name
        labels = read_labels(d / "etiketler.csv")
        scored = labels[(labels.konusmaci != OVERLAP) & labels.emotion.notna()].copy()
        ana = ROOT / "results" / "analiz" / name
        clip = {"name": name, "labels": labels, "scored": scored,
                "audio": {"ham": d / f"{name}.wav", "muziksiz": ana / "ses_muziksiz.wav"},
                "rttm": ana / "konusmacilar.rttm"}
        missing = [str(p) for p in [clip["audio"]["ham"], clip["audio"]["muziksiz"], clip["rttm"]] if not p.exists()]
        if missing:
            print(f"! {name} atlandı, eksik: {missing}  (önce: python scripts/analyze.py {d / (name + '.wav')})")
            continue
        clips.append(clip)
    return clips


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-dir", type=Path, default=ROOT / "data" / "test")
    ap.add_argument("--model", type=Path, nargs="*", help="predict.py .joblib files (default: all in models/)")
    ap.add_argument("--max-len", type=float, default=3.0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    clips = load_clips(args.test_dir)
    if not clips:
        raise SystemExit("Değerlendirilecek klip yok")
    models = args.model or sorted((ROOT / "models").glob("*.joblib"))
    out_dir = ROOT / "results" / "testset"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("== Klipler")
    for c in clips:
        score, _ = diarization_score(c["labels"], read_rttm(c["rttm"]))
        dist = c["scored"].emotion.map(EN2TR).value_counts().to_dict()
        print(f"  {c['name']:12s} {len(c['scored']):3d} satır {dist} | konuşmacı ayrımı {score:.1%}")

    # Pooled rows: speaker names get the clip as prefix so clips never share a speaker
    all_rows = pd.concat([c["scored"].assign(clip=c["name"]) for c in clips], ignore_index=True)
    all_rows["true_spk"] = all_rows["clip"] + ":" + all_rows["konusmaci"]
    rttm_spk = []
    for c in clips:
        turns = read_rttm(c["rttm"])
        rttm_spk += [f"{c['name']}:{rttm_speaker_of(r, turns)}" for r in c["scored"].itertuples()]
    all_rows["rttm_spk"] = rttm_spk
    y_true = all_rows.emotion.to_numpy()
    classes = sorted(set(y_true))
    majority = pd.Series(y_true).mode()[0]

    results, row_out = [], all_rows[["clip", "baslangic", "bitis", "konusmaci"]].copy()
    row_out["gercek"] = all_rows.emotion.map(EN2TR)

    def score(name: dict, yp: np.ndarray) -> None:
        rec = recall_score(y_true, yp, labels=classes, average=None, zero_division=0)
        per_clip = {f"acc_{c['name']}": float((y_true[all_rows["clip"] == c["name"]] == yp[all_rows["clip"] == c["name"]]).mean())
                    for c in clips}
        results.append({**name, "accuracy": float((y_true == yp).mean()),
                        "macro_f1": float(f1_score(y_true, yp, labels=classes, average="macro")),
                        **{f"recall_{EN2TR[k]}": float(r) for k, r in zip(classes, rec)}, **per_clip})

    score({"model": "-", "audio": "-", "grouping": f"hep {EN2TR[majority]}"}, np.full(len(y_true), majority))

    for mp in models:
        bundle = joblib.load(mp)
        sr, lab = bundle["sr"], bundle["labels"]
        mname = mp.stem.replace("turev_", "")
        for aname in ("ham", "muziksiz"):
            feats, row_of, dur = [], [], []
            offset = 0
            for c in clips:
                y = load_audio(c["audio"][aname], sr=sr)
                with tempfile.TemporaryDirectory() as tmp:
                    pieces = cut_pieces(y, sr, c["scored"].reset_index(drop=True), args.max_len, Path(tmp))
                    feats.append(build_features(bundle["feature"], [p for _, p, _ in pieces], sr, args.device))
                row_of += [offset + i for i, _, _ in pieces]
                dur += [d for _, _, d in pieces]
                offset += len(c["scored"])
            X, row_of, dur = np.vstack(feats), np.array(row_of), np.array(dur)
            groupings = {"global": None, "rttm": all_rows.rttm_spk.to_numpy(), "oracle": all_rows.true_spk.to_numpy()}
            probs = {}
            for gname, spk_rows in groupings.items():
                if spk_rows is None:
                    model, Xn = bundle["global_model"], X
                else:
                    model = bundle["speaker_model"]
                    Xn = speaker_normalize(X, spk_rows[row_of], np.ones(len(X), dtype=bool))
                order = [list(model.classes_).index(c) for c in lab]
                P = model.predict_proba(Xn)[:, order]
                probs[gname] = P
                R = np.zeros((len(all_rows), len(lab)))
                np.add.at(R, row_of, P * dur[:, None])     # duration-weighted mean per labelled row
                yp = np.asarray(lab, dtype=object)[R.argmax(1)]
                score({"model": mname, "audio": aname, "grouping": gname}, yp)
                row_out[f"{mname}|{aname}|{gname}"] = [EN2TR[p] for p in yp]
            # Saved for offline experiments with the decision step
            np.savez_compressed(out_dir / f"pieces_{mname}_{aname}.npz", X=X, row_of=row_of, dur=dur,
                                labels=np.array(lab), **{f"P_{g}": p for g, p in probs.items()},
                                y_rows=y_true.astype(str), clip=all_rows["clip"].to_numpy().astype(str),
                                true_spk=all_rows.true_spk.to_numpy().astype(str),
                                rttm_spk=all_rows.rttm_spk.to_numpy().astype(str))

    summary = pd.DataFrame(results).sort_values(["macro_f1", "accuracy"], ascending=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    row_out.to_csv(out_dir / "rows.csv", index=False)
    print(f"\n== Duygu ({len(all_rows)} satır, tüm klipler birlikte)")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\n-> {out_dir}")


if __name__ == "__main__":
    main()
