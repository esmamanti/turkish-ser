"""Which voice characteristics separate the emotions? (classic, model-light analysis)

1. Profile: mean of interpretable eGeMAPS features per emotion, after
   z-scoring within each speaker (so values read as "above/below this
   speaker's usual voice"). -> results/analysis/egemaps_profile.{csv,png}
2. Group importance: leave-one-speaker-out SVM; on each test speaker the
   columns of one feature group are shuffled together and the drop in
   macro-F1 is measured, for the 4-class, arousal and valence tasks.
   -> results/analysis/group_importance.{csv,png}

Uses loudness-normalized features, so absolute level (a recording-gain
shortcut in TurEV-DB) is not part of the analysis.

Usage:
    python scripts/analyze_features.py
"""
import argparse
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ser.dataset import read_manifest, read_splits
from ser.metrics import summarize
from ser.tasks import map_labels, task_labels

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# eGeMAPS feature groups (regular expressions on openSMILE names)
GROUPS = {
    "Perde (F0)": r"^F0semitone",
    "Ses yüksekliği": r"^loudness_|^equivalentSoundLevel",
    "Ses kalitesi": r"^jitter|^shimmer|^HNR|^logRelF0-H1",
    "Formantlar": r"^F[123](frequency|bandwidth|amplitude)",
    "Spektral denge": r"^alphaRatio|^hammarberg|^slope|^spectralFlux",
    "MFCC": r"^mfcc",
    "Ritim / tempo": r"PerSec|SegmentLength",
}

# Interpretable single features for the profile plot
PROFILE = {
    "F0semitoneFrom27.5Hz_sma3nz_amean": "Perde ortalaması",
    "F0semitoneFrom27.5Hz_sma3nz_pctlrange0-2": "Perde aralığı",
    "F0semitoneFrom27.5Hz_sma3nz_stddevNorm": "Perde değişkenliği",
    "loudness_sma3_stddevNorm": "Ses yüksekliği değişkenliği",
    "loudness_sma3_meanRisingSlope": "Ses yüksekliği yükselme hızı",
    "jitterLocal_sma3nz_amean": "Jitter",
    "shimmerLocaldB_sma3nz_amean": "Shimmer",
    "HNRdBACF_sma3nz_amean": "HNR (harmonik/gürültü)",
    "logRelF0-H1-H2_sma3nz_amean": "H1-H2 (nefeslilik)",
    "alphaRatioV_sma3nz_amean": "Alpha oranı",
    "hammarbergIndexV_sma3nz_amean": "Hammarberg indeksi",
    "slopeV0-500_sma3nz_amean": "Spektral eğim 0-500 Hz",
    "spectralFlux_sma3_amean": "Spektral akı",
    "F1frequency_sma3nz_amean": "F1 frekansı",
    "VoicedSegmentsPerSec": "Sesli bölüm / sn",
    "MeanVoicedSegmentLengthSec": "Sesli bölüm uzunluğu",
}


def speaker_z(X: np.ndarray, spk: np.ndarray) -> np.ndarray:
    out = np.empty_like(X)
    for s in np.unique(spk):
        m = spk == s
        sd = X[m].std(axis=0)
        out[m] = (X[m] - X[m].mean(axis=0)) / np.where(sd > 1e-8, sd, 1.0)
    return out


def group_importance(X, y, spk, folds, labels, groups, n_repeats, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for fold in folds:
        tr = np.isin(spk, fold["train_speakers"])
        te = np.isin(spk, fold["test_speakers"])
        model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1, gamma="scale", class_weight="balanced"))
        model.fit(X[tr], y[tr])
        Xte = X[te]
        base = summarize(y[te], model.predict(Xte), labels)["macro_f1"]
        for g, cols in groups.items():
            drops = []
            for _ in range(n_repeats):
                Xp = Xte.copy()
                perm = rng.permutation(len(Xp))
                Xp[:, cols] = Xp[perm][:, cols]  # shuffle the whole group together
                drops.append(base - summarize(y[te], model.predict(Xp), labels)["macro_f1"])
            rows.append({"fold": fold["fold"], "group": g, "drop": float(np.mean(drops))})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/turev.yaml")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / args.config, encoding="utf-8"))
    out = ROOT / cfg["results_dir"] / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    df = read_manifest(ROOT / cfg["manifest"])
    f = np.load(ROOT / cfg["features_dir"] / f"{cfg['name']}_egemaps_norm.npz", allow_pickle=True)
    if list(f["paths"]) != list(df.path):
        raise SystemExit("Feature file does not match the manifest")
    names = [str(n) for n in f["feature_names"]]
    spk = df.speaker.to_numpy()
    X = speaker_z(np.nan_to_num(f["X"]).astype(np.float32), spk)
    emotion = df.label.to_numpy()
    emo_labels = cfg["labels"]
    tr_names = {"Angry": "Kızgın", "Calm": "Sakin", "Happy": "Mutlu", "Sad": "Üzgün"}

    # 1. Profile
    idx = [names.index(n) for n in PROFILE]
    prof = pd.DataFrame({tr_names.get(e, e): X[emotion == e][:, idx].mean(axis=0) for e in emo_labels},
                        index=list(PROFILE.values())).round(2)
    prof.to_csv(out / "egemaps_profile.csv")
    print("Mean within-speaker z-score per emotion:\n", prof.to_string(), "\n")

    fig, ax = plt.subplots(figsize=(6.5, 7))
    lim = max(0.5, float(np.abs(prof.values).max()))
    im = ax.imshow(prof.values, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(prof.shape[1]), prof.columns)
    ax.set_yticks(range(prof.shape[0]), prof.index)
    for i in range(prof.shape[0]):
        for j in range(prof.shape[1]):
            ax.text(j, i, f"{prof.values[i, j]:+.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("Duygulara göre ses nitelikleri\n(konuşmacı içi z-skoru; + = kişinin ortalamasının üstü)", fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.6)
    fig.tight_layout()
    fig.savefig(out / "egemaps_profile.png", dpi=150)
    plt.close(fig)

    # 2. Group importance for three tasks
    groups = {g: [i for i, n in enumerate(names) if re.search(p, n)] for g, p in GROUPS.items()}
    folds = read_splits(ROOT / cfg["splits"])
    tables = []
    for task in ("emotion4", "arousal", "valence"):
        y = map_labels(task, emotion)
        imp = group_importance(X, y, spk, folds, task_labels(task, emo_labels), groups, args.repeats, args.seed)
        t = imp.groupby("group")["drop"].agg(["mean", "std"]).reindex(list(GROUPS)).round(3)
        t.columns = [f"{task}_drop", f"{task}_std"]
        tables.append(t)
    imp = pd.concat(tables, axis=1)
    imp.insert(0, "n_features", [len(groups[g]) for g in imp.index])
    imp.to_csv(out / "group_importance.csv")
    print("Macro-F1 drop when a feature group is shuffled (mean over test speakers):\n", imp.to_string())

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, task, title in zip(axes, ("emotion4", "arousal", "valence"), ("4 duygu", "Arousal", "Valence")):
        m, s = imp[f"{task}_drop"], imp[f"{task}_std"]
        ax.barh(imp.index, m, xerr=s, color="#4C78A8")
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_title(title)
        ax.set_xlabel("Macro-F1 düşüşü")
    axes[0].invert_yaxis()
    fig.suptitle("Özellik grubu önemi (karıştırınca performans kaybı)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "group_importance.png", dpi=150)
    plt.close(fig)
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
