"""Two-stage (hierarchical) emotion classifier, LOSO.

Stage 1 decides arousal: High (Angry, Happy) or Low (Calm, Sad).
Stage 2 has one expert per arousal group that separates the two emotions inside it.
The flat 4-class model mixed Calm and Sad most often, so the Low expert can use
its own feature set (e.g. voice quality only).

Every model is a LogReg tuned with speaker-grouped inner CV on the training
speakers of the fold; features are loudness-normalized and speaker-normalized.

Usage:
    python scripts/train_hierarchical.py
    python scripts/train_hierarchical.py --low-features egemaps_vq
    python scripts/train_hierarchical.py --low-features egemaps_vq --oracle-arousal   # upper bound
    python scripts/train_hierarchical.py --arousal-features whisper_small@12        # Whisper decides arousal

Feature sets: base (= compare + mfcc_ext), egemaps, egemaps_vq (pitch, formants and
voice-quality descriptors of eGeMAPS), compare_vq (F0, voicing, jitter, shimmer, HNR
from ComParE).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_eval import select_layers, speaker_normalize  # noqa: E402
from ser.dataset import read_manifest, read_splits  # noqa: E402
from ser.metrics import summarize  # noqa: E402
from ser.results import save_results  # noqa: E402

HIGH = ("Angry", "Happy")
VQ_EGEMAPS = ("jitter", "shimmer", "HNR", "H1-H2", "H1-A3", "alpha", "hammarberg", "slope",
              "F0semitone", "F1", "F2", "F3")
VQ_COMPARE = ("F0final", "voicingFinalUnclipped", "jitterLocal", "jitterDDP", "shimmerLocal", "logHNR")


def fit(X, y, groups):
    est = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
    search = GridSearchCV(est, {"logisticregression__C": [0.001, 0.01, 0.1, 1]}, scoring="f1_macro",
                          cv=GroupKFold(n_splits=min(4, len(set(groups)))), n_jobs=-1)
    return search.fit(X, y, groups=groups).best_estimator_


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/turev.yaml")
    ap.add_argument("--low-features", default="egemaps_vq",
                    choices=["base", "egemaps", "egemaps_vq", "compare_vq"],
                    help="features of the Calm-vs-Sad expert")
    ap.add_argument("--arousal-features", default="base",
                    help="features of stage 1: base, or any cached feature such as whisper_small@12")
    ap.add_argument("--oracle-arousal", action="store_true",
                    help="use the true arousal instead of stage 1 (shows the ceiling of stage 2)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / args.config, encoding="utf-8"))
    df = read_manifest(ROOT / cfg["manifest"])
    y, spk = df.label.to_numpy(), df.speaker.to_numpy()
    ref = np.ones(len(y), dtype=bool)

    def load(name):
        base_name, _, layer = name.partition("@")
        z = np.load(ROOT / cfg["features_dir"] / f"{cfg['name']}_{base_name}_norm.npz", allow_pickle=True)
        if list(z["paths"]) != list(df.path):
            raise SystemExit(f"{base_name} features do not match the manifest; re-run extract_features.py")
        X = select_layers(np.nan_to_num(z["X"]).astype(np.float32), layer)
        names = np.array([str(n) for n in z["feature_names"]]) if "feature_names" in z.files else None
        return speaker_normalize(X, spk, ref), names

    E, e_names = load("egemaps")
    C, c_names = load("compare")
    M, _ = load("mfcc_ext")
    base = np.hstack([C, M])
    sets = {
        "base": base,
        "egemaps": E,
        "egemaps_vq": E[:, [any(k in n for k in VQ_EGEMAPS) for n in e_names]],
        "compare_vq": C[:, [n.split("_sma")[0] in VQ_COMPARE for n in c_names]],
    }
    X_low = sets[args.low_features]
    X_aro = base if args.arousal_features == "base" else load(args.arousal_features)[0]
    is_high = np.isin(y, HIGH)
    arousal = np.where(is_high, "High", "Low")

    preds = np.empty(len(y), dtype=object)
    tested = np.zeros(len(y), dtype=bool)
    rows = []
    for fold in read_splits(ROOT / cfg["splits"]):
        tr = np.isin(spk, fold["train_speakers"])
        te = np.isin(spk, fold["test_speakers"])
        if args.oracle_arousal:
            stage1 = arousal[te]
        else:
            stage1 = fit(X_aro[tr], arousal[tr], spk[tr]).predict(X_aro[te])
        hi_tr, lo_tr = tr & is_high, tr & ~is_high
        p_hi = fit(base[hi_tr], y[hi_tr], spk[hi_tr]).predict(base[te])
        p_lo = fit(X_low[lo_tr], y[lo_tr], spk[lo_tr]).predict(X_low[te])
        preds[te] = np.where(stage1 == "High", p_hi, p_lo)
        tested |= te
        s = summarize(y[te], preds[te], cfg["labels"])
        low_te = te & ~is_high
        rows.append({"fold": fold["fold"], "speaker": ",".join(fold["test_speakers"]),
                     "macro_f1": s["macro_f1"], "uar": s["uar"], "n": s["n"],
                     "arousal_acc": float((stage1 == arousal[te]).mean()),
                     "calm_sad_f1": float(f1_score(y[low_te], p_lo[~is_high[te]], average="macro"))})
        print(f"fold {fold['fold']} | speaker {fold['test_speakers'][0]} | macro-F1 {s['macro_f1']:.3f} | "
              f"arousal acc {rows[-1]['arousal_acc']:.3f} | Calm/Sad F1 {rows[-1]['calm_sad_f1']:.3f}")

    folds = pd.DataFrame(rows)
    print(f"mean arousal acc {folds.arousal_acc.mean():.3f} | mean Calm/Sad F1 {folds.calm_sad_f1.mean():.3f}")
    meta = {"feature": f"compare,mfcc_ext|arousal:{args.arousal_features}|low:{args.low_features}", "model": "hier_logreg",
            "loudness_norm": True, "speaker_norm": True, "task": "emotion4",
            "oracle_arousal": args.oracle_arousal}
    aro_tag = "" if args.arousal_features == "base" else f"_aro-{args.arousal_features.replace('@', '-')}"
    name = (f"{cfg['name']}_hier{aro_tag}_low-{args.low_features}_norm_spknorm_logreg"
            + ("_oracle" if args.oracle_arousal else ""))
    save_results(ROOT / cfg["results_dir"] / name, df, preds, tested, folds, cfg["labels"], meta)


if __name__ == "__main__":
    main()
