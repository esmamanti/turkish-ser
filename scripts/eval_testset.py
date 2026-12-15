"""Evaluate the real-recording clips of a set folder (data/dev or data/test) at once.

Each clip lives in data/<set>/<name>/ with
    <name>.wav        original audio (with music)
    etiketler.csv     hand labels (see eval_clip.py for the format)
and has been run through analyze.py, which made results/analiz/<name>/ with
    konusmacilar.rttm   diarization on the original audio
    ses_muziksiz.wav    Demucs vocals

How the audio is cut into pieces for the emotion model ("kesim"):
    pencere       no speaker separation: fixed windows over the whole clip
    diarization   speaker turns of the RTTM (overlapped speech skipped), as analyze.py does
    etiket        the labelled rows themselves (upper bound: a real system has no labels)
Normalization ("gruplama"): global (none); rttm = per diarization speaker;
oracle = per true speaker (only with kesim=etiket).

Every labelled row is predicted from the duration-weighted probabilities of the
pieces that overlap it in time; a row no piece covers counts as wrong. The baseline
"always the most common class" is listed too.

Clips whose speaker labels were copied from diarization (a note containing
"diarization" in etiketler.csv) are left out of the speaker-separation score,
since scoring diarization against its own output would always give 100 %.

    python scripts/eval_testset.py --set dev --device cuda

Outputs in results/testset_<set>/: summary.csv, rows.csv, pieces_*.npz
"""
import argparse
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.metrics import f1_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from eval_clip import EN2TR, OVERLAP, diarization_score, read_labels, read_rttm  # noqa: E402
from predict import build_features, solo_intervals, speech_check  # noqa: E402
from train_eval import speaker_normalize  # noqa: E402
from ser.audio import load_audio  # noqa: E402

NONE = "Yok"  # prediction of a row that no piece covers
HIGH = ("Angry", "Happy")


def load_clips(set_dir: Path) -> list[dict]:
    clips = []
    for d in sorted(p for p in set_dir.iterdir() if (p / "etiketler.csv").exists()):
        name = d.name
        labels = read_labels(d / "etiketler.csv")
        ana = ROOT / "results" / "analiz" / name
        clip = {"name": name, "labels": labels,
                "scored": labels[(labels.konusmaci != OVERLAP) & labels.emotion.notna()].reset_index(drop=True),
                "auto_speakers": labels["not"].fillna("").astype(str).str.contains("diarization").any(),
                "audio": {"ham": d / f"{name}.wav", "muziksiz": ana / "ses_muziksiz.wav"},
                "rttm": ana / "konusmacilar.rttm"}
        if labels["not"].fillna("").astype(str).str.contains("taslak").any():
            print(f"! {name}: etiketlerde hâlâ 'taslak' satırlar var; dinleyip düzeltmeden sonuç güvenilmez")
        missing = [str(p) for p in [*clip["audio"].values(), clip["rttm"]] if not p.exists()]
        if missing:
            print(f"! {name} atlandı, eksik: {missing}\n  önce: python scripts/analyze.py {d / (name + '.wav')}")
            continue
        clips.append(clip)
    return clips


def windows(start: float, end: float, length: float, hop: float) -> list[tuple[float, float]]:
    out, t = [], start
    while t < end - 1e-6:
        out.append((t, min(end, t + length)))
        if t + length >= end:
            break
        t += hop
    return out


def make_pieces(clip: dict, kesim: str, args) -> list[tuple[float, float, str]]:
    """(start, end, speaker) pieces of one clip; speaker is "" when unknown."""
    name = clip["name"]
    if kesim == "pencere":
        dur = sf.info(str(clip["audio"]["ham"])).duration
        return [(s, e, "") for s, e in windows(0.0, dur, args.window, args.hop)]
    if kesim == "diarization":
        turns = solo_intervals(read_rttm(clip["rttm"]), 0.3)
        return [(s, e, f"{name}:{k}") for s0, e0, k in turns for s, e in windows(s0, e0, args.max_len, args.max_len)]
    return [(s, e, f"{name}:{r.konusmaci}") for r in clip["scored"].itertuples()
            for s, e in windows(r.baslangic, r.bitis, args.max_len, args.max_len)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="dev", help="folder under data/: dev or test")
    ap.add_argument("--model", type=Path, nargs="*", help="predict.py .joblib files (default: all in models/)")
    ap.add_argument("--window", type=float, default=2.0, help="kesim=pencere: window length (s)")
    ap.add_argument("--hop", type=float, default=1.0, help="kesim=pencere: step between windows (s)")
    ap.add_argument("--max-len", type=float, default=3.0, help="longest piece for the other cuts (s)")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    clips = load_clips(ROOT / "data" / args.set)
    if not clips:
        raise SystemExit(f"data/{args.set} içinde değerlendirilecek klip yok")
    models = args.model or sorted((ROOT / "models").glob("*.joblib"))
    out_dir = ROOT / "results" / f"testset_{args.set}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"== Klipler ({args.set})")
    for c in clips:
        dist = c["scored"].emotion.map(EN2TR).value_counts().to_dict()
        if c["auto_speakers"]:
            diar = "konuşmacı etiketi diarization'dan: ayrım puanlanmadı"
        else:
            diar = f"konuşmacı ayrımı {diarization_score(c['labels'], read_rttm(c['rttm']))[0]:.1%}"
        print(f"  {c['name']:12s} {len(c['scored']):3d} satır {dist} | {diar}")

    rows = pd.concat([c["scored"].assign(clip=c["name"]) for c in clips], ignore_index=True)
    y_true = rows.emotion.to_numpy()
    classes = sorted(set(y_true))
    majority = pd.Series(y_true).mode()[0]
    row_out = rows[["clip", "baslangic", "bitis", "konusmaci"]].copy()
    row_out["gercek"] = rows.emotion.map(EN2TR)
    results = []

    def score(name: dict, yp: np.ndarray) -> None:
        rec = recall_score(y_true, yp, labels=classes, average=None, zero_division=0)
        per_clip = {f"acc_{c['name']}": float((y_true[rows["clip"] == c["name"]] == yp[rows["clip"] == c["name"]]).mean())
                    for c in clips}
        # Arousal: Angry/Happy = high, Calm/Sad = low (a missing prediction counts as wrong)
        hi_t = np.isin(y_true, HIGH)
        hi_p = np.where(yp == NONE, ~hi_t, np.isin(yp, HIGH))
        aro_ok = hi_t == hi_p
        aro_uar = np.mean([aro_ok[hi_t == v].mean() for v in (True, False) if (hi_t == v).any()])
        results.append({**name, "accuracy": float((y_true == yp).mean()),
                        "macro_f1": float(f1_score(y_true, yp, labels=classes, average="macro")),
                        "arousal_acc": float(aro_ok.mean()), "arousal_uar": float(aro_uar),
                        "kapsam": float((yp != NONE).mean()),
                        **{f"recall_{EN2TR[k]}": float(r) for k, r in zip(classes, rec)}, **per_clip})

    score({"model": "-", "audio": "-", "kesim": "-", "gruplama": f"hep {EN2TR[majority]}"},
          np.full(len(y_true), majority, dtype=object))

    for mp in models:
        bundle = joblib.load(mp)
        sr, lab = bundle["sr"], bundle["labels"]
        mname = mp.stem.replace("turev_", "")
        for aname in ("ham", "muziksiz"):
            for kesim in ("pencere", "diarization", "etiket"):
                # Cut, drop silent pieces, extract features
                pieces, feats = [], []
                for c in clips:
                    y = load_audio(c["audio"][aname], sr=sr)
                    with tempfile.TemporaryDirectory() as tmp:
                        paths = []
                        for j, (s, e, k) in enumerate(make_pieces(c, kesim, args)):
                            if e - s < 0.3:
                                continue
                            p = Path(tmp) / f"p{j:05d}.wav"
                            sf.write(p, y[int(s * sr): int(e * sr)], sr)
                            if speech_check(p, sr) is None:
                                paths.append(p)
                                pieces.append((c["name"], s, e, k))
                        if paths:
                            feats.append(build_features(bundle["feature"], paths, sr, args.device))
                X = np.vstack(feats)
                pclip = np.array([p[0] for p in pieces])
                ps, pe = np.array([p[1] for p in pieces]), np.array([p[2] for p in pieces])
                pspk = np.array([p[3] for p in pieces])
                # Row x piece overlap in seconds (only within the same clip)
                W = np.zeros((len(rows), len(pieces)))
                for i, r in rows.iterrows():
                    m = pclip == r["clip"]
                    W[i, m] = np.clip(np.minimum(pe[m], r["bitis"]) - np.maximum(ps[m], r["baslangic"]), 0, None)
                groupings = ["global"] + (["rttm"] if kesim == "diarization" else []) + \
                            (["oracle"] if kesim == "etiket" else [])
                saved = {}
                for g in groupings:
                    if g == "global":
                        model, Xn = bundle["global_model"], X
                    else:
                        model = bundle["speaker_model"]
                        Xn = speaker_normalize(X, pspk, np.ones(len(X), dtype=bool))
                    order = [list(model.classes_).index(k) for k in lab]
                    P = model.predict_proba(Xn)[:, order]
                    saved[f"P_{g}"] = P
                    R = W @ P
                    yp = np.where(W.sum(1) > 0, np.asarray(lab, dtype=object)[R.argmax(1)], NONE)
                    score({"model": mname, "audio": aname, "kesim": kesim, "gruplama": g}, yp)
                    row_out[f"{mname}|{aname}|{kesim}|{g}"] = [EN2TR.get(p, p) for p in yp]
                # Saved for offline experiments with the decision step
                np.savez_compressed(out_dir / f"pieces_{mname}_{aname}_{kesim}.npz", X=X, W=W, labels=np.array(lab),
                                    piece_clip=pclip, piece_start=ps, piece_end=pe, piece_spk=pspk,
                                    y_rows=y_true.astype(str), row_clip=rows["clip"].to_numpy().astype(str),
                                    row_spk=(rows["clip"] + ":" + rows["konusmaci"]).to_numpy().astype(str), **saved)

    summary = pd.DataFrame(results).sort_values(["macro_f1", "accuracy"], ascending=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    row_out.to_csv(out_dir / "rows.csv", index=False)
    print(f"\n== Duygu ({len(rows)} satır, tüm klipler birlikte)")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\n-> {out_dir}")


if __name__ == "__main__":
    main()
