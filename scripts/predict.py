"""Train a final emotion model on all of TurEV-DB and predict emotions of new WAV files.

Two steps:

    # 1) Train once on every speaker; uses the cached features of extract_features.py
    python scripts/predict.py train --feature whisper_small@12
    python scripts/predict.py train --feature compare,mfcc_ext          # no GPU / no Whisper needed

    # 2) Predict
    python scripts/predict.py predict my_clip.wav
    python scripts/predict.py predict clips\\*.wav --ref-dir clips          # same speaker, better
    python scripts/predict.py predict my_clip.wav --model models/turev_whisper_small-12.joblib --device cuda
    python scripts/predict.py predict scene.wav --window 2 --self-ref          # long clip: one prediction per 2 s
    python scripts/predict.py predict scene.wav --rttm scene.rttm              # per speaker, from diarization

Speaker normalization needs other recordings of the same speaker. With --ref-dir
(a folder of that speaker's WAVs, ideally 20+ clips of mixed emotions) the
speaker-normalized model is used; without it a globally normalized model is used,
which is clearly less accurate (Whisper@12: about 0.67 vs 0.57 macro-F1 in LOSO).

The models were trained on single isolated words of 6 acted speakers, so treat
predictions on long, natural speech as indicative only.
"""
import argparse
import glob
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_eval import select_layers, speaker_normalize  # noqa: E402
from ser.audio import load_audio  # noqa: E402
from ser.dataset import read_manifest  # noqa: E402

CLASSIC = ("egemaps", "mfcc", "compare", "mfcc_ext")
LABELS_TR = {"Angry": "Kızgın", "Calm": "Sakin", "Happy": "Mutlu", "Sad": "Üzgün"}
SILENCE_DBFS = -45.0      # loudest 25 ms frame below this -> no speech
MIN_VOICED_SEC = 0.15     # less audible audio than this -> too short to judge


def build_features(spec: str, paths: list[Path], sr: int, device: str) -> np.ndarray:
    """Extract and concatenate the features named in `spec` (e.g. "compare,mfcc_ext" or "whisper_small@12")."""
    from ser.features import EXTRACTORS

    blocks = []
    for f in spec.split(","):
        name, _, layer = f.partition("@")
        kwargs = {"sr": sr, "loudness_norm": True}
        if name not in CLASSIC:
            kwargs["device"] = device
        X, _ = EXTRACTORS[name](paths, **kwargs)
        blocks.append(select_layers(np.nan_to_num(X).astype(np.float32), layer))
    return np.hstack(blocks)


def load_cached(cfg: dict, spec: str, df) -> np.ndarray:
    blocks = []
    for f in spec.split(","):
        name, _, layer = f.partition("@")
        path = ROOT / cfg["features_dir"] / f"{cfg['name']}_{name}_norm.npz"
        if not path.exists():
            raise SystemExit(f"{path.name} missing; run: python scripts/extract_features.py --feature {name} --loudness-norm")
        z = np.load(path, allow_pickle=True)
        if list(z["paths"]) != list(df.path):
            raise SystemExit(f"{path.name} does not match the manifest; re-run extract_features.py")
        blocks.append(select_layers(np.nan_to_num(z["X"]).astype(np.float32), layer))
    return np.hstack(blocks)


def tune_logreg(X, y, groups):
    est = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
    search = GridSearchCV(est, {"logisticregression__C": [0.001, 0.01, 0.1, 1]}, scoring="f1_macro",
                          cv=GroupKFold(n_splits=4), n_jobs=-1)
    search.fit(X, y, groups=groups)
    print(f"  best C {search.best_params_['logisticregression__C']} | inner-CV macro-F1 {search.best_score_:.3f}")
    return search.best_estimator_


def cmd_train(args, cfg) -> None:
    df = read_manifest(ROOT / cfg["manifest"])
    y, spk = df.label.to_numpy(), df.speaker.to_numpy()
    X = load_cached(cfg, args.feature, df)
    print(f"training on {len(y)} clips, {len(set(spk))} speakers, {X.shape[1]} features")
    print("speaker-normalized model:")
    m_spk = tune_logreg(speaker_normalize(X, spk, np.ones(len(y), dtype=bool)), y, spk)
    print("global model (used when no reference recordings are given):")
    m_glob = tune_logreg(X, y, spk)
    out = Path(args.out) if args.out else ROOT / "models" / f"{cfg['name']}_{args.feature.replace(',', '+').replace('@', '-')}.joblib"
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"feature": args.feature, "sr": int(cfg["sample_rate"]), "labels": list(cfg["labels"]),
                 "speaker_model": m_spk, "global_model": m_glob}, out)
    print(f"-> {out}")


def speech_check(path: Path, sr: int) -> str | None:
    """Return a reason string if the file has no usable speech, else None."""
    y = load_audio(path, sr=sr)
    hop = int(0.025 * sr)
    if len(y) < hop:
        return "çok kısa"
    frames = y[: len(y) // hop * hop].reshape(-1, hop)
    db = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-10)
    if db.max() < SILENCE_DBFS:
        return "ses yok (sessiz)"
    if (db > db.max() - 30).sum() * 0.025 < MIN_VOICED_SEC:
        return "konuşma çok kısa"
    if len(y) / sr > 30:
        print(f"  uyarı: {path.name} 30 sn'den uzun; Whisper yalnızca ilk 30 sn'yi görür")
    return None


def expand(patterns: list[str]) -> list[Path]:
    files = []
    for p in patterns:  # PowerShell does not expand wildcards, so do it here
        hits = glob.glob(p)
        files += [Path(h) for h in (hits if hits else [p])]
    return [f for f in files if f.suffix.lower() in (".wav", ".flac", ".mp3", ".ogg")]


def split_windows(files: list[Path], sr: int, window: float, hop: float, out_dir: Path) -> list[Path]:
    """Cut every file into window-second segments (hop seconds apart), written as WAVs to out_dir."""
    import soundfile as sf

    segs = []
    for f in files:
        y = load_audio(f, sr=sr)
        win, step = int(window * sr), int(hop * sr)
        starts = range(0, max(1, len(y) - win + 1), step)
        for st in starts:
            seg = out_dir / f"{f.stem}_t{st / sr:06.1f}-{(st + win) / sr:06.1f}.wav"
            sf.write(seg, y[st: st + win], sr)
            segs.append(seg)
    return segs


def load_bundle(args):
    model_path = Path(args.model) if args.model else None
    if model_path is None:
        found = sorted((ROOT / "models").glob("*.joblib"), key=lambda p: p.stat().st_mtime)
        if not found:
            raise SystemExit("No model found; run: python scripts/predict.py train --feature whisper_small@12")
        # Whisper is the best model on TurEV-DB and on the real test clip; fall back to the newest one
        whisper = [p for p in found if "whisper" in p.name]
        model_path = (whisper or found)[-1]
    bundle = joblib.load(model_path)
    print(f"model: {model_path.name} ({bundle['feature']})")
    return bundle


def classify(bundle, usable: list[Path], ref_files: list[Path], use_speaker_norm: bool, device: str):
    """Return class probabilities (n, 4) for `usable` and a description of the mode used.

    With use_speaker_norm and at least 5 clips (inputs + references), every clip is
    z-scored with the statistics of all of them, i.e. they must come from one speaker.
    """
    X = build_features(bundle["feature"], usable + ref_files, bundle["sr"], device)
    if use_speaker_norm and len(X) >= 5:
        Xn = speaker_normalize(X, np.zeros(len(X), dtype=int), np.ones(len(X), dtype=bool))[: len(usable)]
        model, mode = bundle["speaker_model"], f"konuşmacı normalizasyonlu ({len(X)} kayıt referans)"
    else:
        if use_speaker_norm:
            print("  uyarı: referans için en az 5 kayıt gerekli; global model kullanılıyor")
            mode = "global (konuşmacı referansı yetersiz)"
        else:
            mode = "global (konuşmacı normalizasyonu kapalı)"
        Xn, model = X[: len(usable)], bundle["global_model"]
    order = [list(model.classes_).index(c) for c in bundle["labels"]]
    return model.predict_proba(Xn)[:, order], mode


def print_table(labels, names, P, first_col="dosya", extra=None) -> None:
    head = "  ".join(f"{LABELS_TR.get(c, c):>7s}" for c in labels)
    extra = extra or [""] * len(names)
    width = max(12, max(len(n) for n in names) + 1)
    print(f"{first_col:{width}s}{'':10s} {'tahmin':>8s}   {head}")
    for n, e, p in zip(names, extra, P):
        best = labels[int(np.argmax(p))]
        print(f"{n:{width}s}{e:10s} {LABELS_TR.get(best, best):>8s}   " + "  ".join(f"{v:7.2f}" for v in p))


def read_rttm(path: Path, file_stem: str) -> list[tuple[float, float, str]]:
    """(start, end, speaker) turns of one recording from an RTTM file.

    RTTM line: SPEAKER <file-id> 1 <start> <duration> <NA> <NA> <speaker> <NA> <NA>
    If the file id does not match the audio name and the RTTM holds a single
    recording, that recording is used.
    """
    rows = [l.split() for l in open(path, encoding="utf-8") if l.startswith("SPEAKER")]
    ids = {r[1] for r in rows}
    if file_stem not in ids:
        if len(ids) != 1:
            raise SystemExit(f"{path.name}: no turns for '{file_stem}' (file ids: {sorted(ids)})")
        file_stem = ids.pop()
    return sorted((float(r[3]), float(r[3]) + float(r[4]), r[7]) for r in rows if r[1] == file_stem)


def solo_intervals(turns, min_len: float) -> list[tuple[float, float, str]]:
    """Parts of each turn where nobody else is talking (overlapped speech mixes two voices)."""
    out = []
    for i, (s, e, spk) in enumerate(turns):
        pieces = [(s, e)]
        for j, (s2, e2, spk2) in enumerate(turns):
            if j == i or spk2 == spk or e2 <= s or s2 >= e:
                continue
            nxt = []
            for a, b in pieces:  # subtract [s2, e2) from every piece
                if b <= s2 or a >= e2:
                    nxt.append((a, b))
                else:
                    if a < s2:
                        nxt.append((a, s2))
                    if b > e2:
                        nxt.append((e2, b))
            pieces = nxt
        out += [(a, b, spk) for a, b in pieces if b - a >= min_len]
    return sorted(out)


ASCII_TR = {"Angry": "Kizgin", "Calm": "Sakin", "Happy": "Mutlu", "Sad": "Uzgun"}


def save_pieces(out_dir: Path, spk: str, pieces, P, labels) -> None:
    """Copy every classified piece to out_dir, named speaker_start-end_prediction.wav, for listening."""
    import shutil

    out_dir.mkdir(parents=True, exist_ok=True)
    for (s, e, p), prob in zip(pieces, P):
        lab = ASCII_TR.get(labels[int(np.argmax(prob))], "x")
        shutil.copy(p, out_dir / f"{spk}_{s:05.1f}-{e:05.1f}_{lab}.wav")


def cmd_predict_rttm(args, bundle, audio: Path) -> None:
    import soundfile as sf

    sr, labels = bundle["sr"], bundle["labels"]
    turns = read_rttm(Path(args.rttm), audio.stem)
    turns = [(s - args.offset, e - args.offset, k) for s, e, k in turns if e - args.offset > 0]
    y = load_audio(audio, sr=sr)
    segs = solo_intervals(turns, args.min_seg)
    win = args.window or 3.0
    tmp = Path(tempfile.mkdtemp(prefix="ser_rttm_"))
    pieces = []  # (start, end, speaker, path)
    for s, e, spk in segs:
        t = s
        while t < e - 1e-6:  # long turns are cut into windows of at most `win` seconds
            t2 = min(e, t + win)
            if t2 - t >= args.min_seg:
                p = tmp / f"{spk}_{t:07.2f}-{t2:07.2f}.wav"
                sf.write(p, y[int(t * sr): int(t2 * sr)], sr)
                pieces.append((t, t2, spk, p))
            t = t2
    speakers = sorted({k for _, _, k, _ in pieces})
    # Pieces are kept inside the project (results/ is git-ignored) so they can be played from VS Code
    save_dir = Path(args.save_dir) if args.save_dir else ROOT / "results" / "dinleme" / audio.stem
    if save_dir.exists():
        for old in save_dir.glob("*.wav"):
            old.unlink()
    total = sum(e - s for s, e, _ in turns)
    print(f"{len(turns)} konuşma sırası, {len(speakers)} konuşmacı; çakışmasız {len(pieces)} parça "
          f"({sum(e - s for s, e, _, _ in pieces):.1f} / {total:.1f} sn)\n")

    summary = []
    for spk in speakers:
        mine = [(s, e, p) for s, e, k, p in pieces if k == spk]
        ok = [(s, e, p) for s, e, p in mine if speech_check(p, sr) is None]
        if not ok:
            print(f"[{spk}] kullanılabilir konuşma yok\n")
            continue
        P, mode = classify(bundle, [p for _, _, p in ok], [], not args.no_speaker_norm, args.device)
        print(f"[{spk}] {len(ok)} parça | mod: {mode}")
        save_pieces(save_dir, spk, ok, P, labels)
        print_table(labels, [f"{s:6.1f}-{e:6.1f} sn" for s, e, _ in ok], P, first_col="zaman")
        dur = np.array([e - s for s, e, _ in ok])
        mean = (P * dur[:, None]).sum(0) / dur.sum()  # duration-weighted
        summary.append((spk, f"{dur.sum():.1f} sn", mean))
        print()
    print(f"dinlemek için parçalar: {save_dir}\n")
    if summary:
        print("Konuşmacı özeti (süre ağırlıklı ortalama olasılık):")
        print_table(labels, [s for s, _, _ in summary], np.array([m for _, _, m in summary]),
                    first_col="konuşmacı", extra=[d for _, d, _ in summary])


def cmd_predict(args, cfg) -> None:
    bundle = load_bundle(args)
    sr, labels = bundle["sr"], bundle["labels"]
    files = expand(args.files)
    missing = [f for f in files if not f.is_file()]
    if missing:
        raise SystemExit("Dosya bulunamadı: " + ", ".join(str(f) for f in missing)
                         + "\nTam yolu verin, örn. D:\\kayitlar\\kizgin1.wav")
    if not files:
        raise SystemExit("Ses dosyası verilmedi (.wav/.flac/.mp3/.ogg)")
    if args.rttm:
        if len(files) != 1:
            raise SystemExit("--rttm ile tek bir ses dosyası verin")
        return cmd_predict_rttm(args, bundle, files[0])
    if args.window:
        tmp = Path(tempfile.mkdtemp(prefix="ser_win_"))
        files = split_windows(files, sr, args.window, args.hop or args.window, tmp)
        print(f"{len(files)} pencere ({args.window} sn)")
    usable, skipped = [], {}
    for f in files:
        reason = speech_check(f, sr)
        (skipped.__setitem__(f, reason) if reason else usable.append(f))
    for f, r in skipped.items():
        print(f"{f.name:40s} -> tahmin yok: {r}")
    if not usable:
        return
    ref_files = []
    if args.ref_dir:
        ref_files = [f for f in expand([str(Path(args.ref_dir) / "*")]) if f not in usable and speech_check(f, sr) is None]
    P, mode = classify(bundle, usable, ref_files, bool(args.ref_dir or args.self_ref), args.device)
    print(f"mod: {mode}\n")
    print_table(labels, [f.name for f in usable], P)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/turev.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train the final model on all speakers")
    t.add_argument("--feature", default="whisper_small@12", help="e.g. whisper_small@12 or compare,mfcc_ext")
    t.add_argument("--out", help="output .joblib (default: models/<dataset>_<feature>.joblib)")
    p = sub.add_parser("predict", help="predict emotions of audio files")
    p.add_argument("files", nargs="+", help="audio files or wildcards")
    p.add_argument("--model", help="trained .joblib (default: the Whisper model in models/, else the newest)")
    p.add_argument("--ref-dir", help="folder with other recordings of the same speaker")
    p.add_argument("--window", type=float, help="split long files into windows of this many seconds")
    p.add_argument("--hop", type=float, help="seconds between window starts (default: = window)")
    p.add_argument("--self-ref", action="store_true",
                   help="use the input clips/windows themselves as the speaker reference (one speaker per run)")
    p.add_argument("--rttm", help="diarization output (RTTM) of the file: predict per speaker turn, "
                                  "normalize each speaker with their own turns, skip overlapped speech")
    p.add_argument("--offset", type=float, default=0.0,
                   help="seconds to subtract from RTTM times (if diarization ran on the full video)")
    p.add_argument("--min-seg", type=float, default=0.5, help="shortest turn piece to classify (s)")
    p.add_argument("--save-dir", help="with --rttm: folder for the classified pieces (default: results/dinleme/<audio name>)")
    p.add_argument("--no-speaker-norm", action="store_true", help="with --rttm: use the global model")
    p.add_argument("--device", default="cpu", help="cpu or cuda (Whisper / neural features)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / args.config, encoding="utf-8"))
    cmd_train(args, cfg) if args.cmd == "train" else cmd_predict(args, cfg)


if __name__ == "__main__":
    main()
