"""Train the Whisper@12 probe on TurEV + extra corpora (CREMA-D, MELD) and save a model for eval_testset.py.

Two things are reported:
  1. TurEV LOSO: for every TurEV test speaker, train on the other TurEV speakers + all extra
     corpora, test on that speaker. Shows whether the extra data hurts or helps on TurEV
     (compare with the TurEV-only row printed next to it).
  2. A final model on all data -> models/multi_<corpora>_<feature>.joblib, same format as
     predict.py, so eval_testset.py evaluates it on the real clips together with the others.

Hyper-parameter C is picked by GroupKFold over speakers (all corpora); --extra-weight
scales the sample weights of the extra corpora (1 = every clip counts the same; the
classes are always balanced).

    python scripts/prepare_extra.py meld
    python scripts/extract_features.py --config configs/meld.yaml --feature whisper_small --loudness-norm --device cuda
    python scripts/train_multicorpus.py --extra meld
    python scripts/eval_testset.py --set dev --device cuda
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from predict import load_cached  # noqa: E402
from train_eval import speaker_normalize  # noqa: E402
from ser.dataset import read_manifest, read_splits  # noqa: E402

CS = [0.001, 0.01, 0.1, 1]


def load_corpus(name: str, feature: str):
    cfg = yaml.safe_load(open(ROOT / "configs" / f"{name}.yaml", encoding="utf-8"))
    df = read_manifest(ROOT / cfg["manifest"])
    X = load_cached(cfg, feature, df)
    return X, df.label.to_numpy(), (name + ":" + df.speaker.astype(str)).to_numpy(), cfg


def weights(y, corpus, extra_weight):
    w = compute_sample_weight("balanced", y)
    return w * np.where(corpus == "turev", 1.0, extra_weight)


def fit(X, y, w, C):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
    return m.fit(X, y, logisticregression__sample_weight=w)


def pick_c(X, y, groups, w):
    best = None
    for C in CS:
        scores = []
        for tr, te in GroupKFold(n_splits=4).split(X, y, groups):
            m = fit(X[tr], y[tr], w[tr], C)
            scores.append(f1_score(y[te], m.predict(X[te]), average="macro"))
        if best is None or np.mean(scores) > best[1]:
            best = (C, float(np.mean(scores)))
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extra", nargs="+", required=True, help="cremad, meld (configs/<name>.yaml must exist)")
    ap.add_argument("--feature", default="whisper_small@12")
    ap.add_argument("--extra-weight", type=float, default=1.0)
    ap.add_argument("--no-loso", action="store_true", help="skip the TurEV LOSO check (faster)")
    args = ap.parse_args()

    Xt, yt, gt, cfg = load_corpus("turev", args.feature)
    parts = [(Xt, yt, gt, np.full(len(yt), "turev"))]
    for name in args.extra:
        X, y, g, _ = load_corpus(name, args.feature)
        parts.append((X, y, g, np.full(len(y), name)))
        print(f"{name}: {len(y)} klip, {len(set(g))} konuşmacı, {dict(zip(*np.unique(y, return_counts=True)))}")
    X = np.vstack([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    groups = np.concatenate([p[2] for p in parts])
    corpus = np.concatenate([p[3] for p in parts])
    w = weights(y, corpus, args.extra_weight)
    tag = "+".join(args.extra)

    if not args.no_loso:
        print("\n== TurEV LOSO (test: bir TurEV konuşmacısı)")
        folds = read_splits(ROOT / cfg["splits"])
        is_t = corpus == "turev"
        res = {"sadece turev": [], f"turev+{tag}": []}
        for f in folds:
            test = is_t & np.isin(groups, ["turev:" + s for s in f["test_speakers"]])
            for key, train in (("sadece turev", is_t & ~test), (f"turev+{tag}", ~test)):
                C, _ = pick_c(X[train], y[train], groups[train], w[train])
                m = fit(X[train], y[train], w[train], C)
                res[key].append(f1_score(y[test], m.predict(X[test]), average="macro"))
            print(f"  {f['test_speakers'][0]}: sadece turev {res['sadece turev'][-1]:.3f} | "
                  f"turev+{tag} {res[f'turev+{tag}'][-1]:.3f}")
        for k, v in res.items():
            print(f"  {k:20s} macro-F1 {np.mean(v):.3f} ± {np.std(v):.3f}")

    print("\n== Son model (tüm veri)")
    C, score = pick_c(X, y, groups, w)
    print(f"  global: C={C}, iç CV macro-F1 {score:.3f}")
    m_glob = fit(X, y, w, C)
    Xn = speaker_normalize(X, groups, np.ones(len(y), dtype=bool))
    C2, score2 = pick_c(Xn, y, groups, w)
    print(f"  konuşmacı normalizasyonlu: C={C2}, iç CV macro-F1 {score2:.3f}")
    m_spk = fit(Xn, y, w, C2)
    wtag = "" if args.extra_weight == 1 else f"_w{args.extra_weight:g}"
    out = ROOT / "models" / f"multi_{tag}{wtag}_{args.feature.replace(',', '+').replace('@', '-')}.joblib"
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"feature": args.feature, "sr": int(cfg["sample_rate"]), "labels": list(cfg["labels"]),
                 "speaker_model": m_spk, "global_model": m_glob,
                 "trained_on": ["turev", *args.extra], "extra_weight": args.extra_weight}, out)
    print(f"-> {out.relative_to(ROOT)}")
    print("sonraki: python scripts/eval_testset.py --set dev --device cuda "
          f"--model models/turev_whisper_small-12.joblib {out.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
