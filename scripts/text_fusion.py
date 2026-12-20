"""Add what was said (text) to the audio emotion scores of the real-recording clips.

Why: on real clips the audio model gets arousal right (Angry/Happy vs Calm/Sad) but
mixes up Calm and Sad, because TurEV has almost no valence information. The words
often carry that information ("seni çok özledim, gitme" vs "yarın görüşürüz").

Steps
  1. ASR: Whisper transcribes the Demucs vocals of each clip with word timestamps
     (cached in results/analiz/<name>/transkript.json).
  2. Text of a labelled row: the words of the same speaker whose middle falls inside
     the row, widened by --context seconds on both sides (rows are only 1-3 s long).
  3. Text scores, two Turkish BERT models:
       sentiment  savasy/bert-base-turkish-sentiment-cased   negative / positive
       tremo      coltekin/berturk-tremo                       Anger, Disgust, Fear, Happy, Sadness, Surprise
     Mapped to the four classes (Angry, Calm, Happy, Sad):
       valence    T = [neg, pos, pos, neg]       text decides only valence, audio keeps arousal
       tremo      T = [Anger+Disgust, mean, Happy+Surprise, Sadness+Fear]  (no neutral class -> Calm gets the mean)
       both       valence * tremo
       gated      the text only splits the low-arousal share (Calm + Sad) between Calm and Sad:
                  sad = Sadness + Fear, calm = the rest; the Angry and Happy scores stay as the audio
                  said (the final argmax can still move between high and low arousal)
  4. Fusion (product of experts): log P = log P_audio + alpha * log T.
     alpha = 0 is the audio model alone. Rows with fewer than --min-words words keep alpha = 0.

The audio scores come from eval_testset.py (results/testset_<set>/pieces_<model>_<audio>_<kesim>.npz),
so run that first. alpha and the mapping are chosen on dev; the test set is run once with
the chosen values (--alpha, --mode).

    python scripts/eval_testset.py --set dev --device cuda
    python scripts/text_fusion.py --set dev --device cuda
    python scripts/text_fusion.py --set test --device cuda --mode valence --alpha 1

Outputs in results/text_fusion_<set>/: summary.csv, rows.csv (row text, text and audio scores, predictions)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from eval_clip import EN2TR  # noqa: E402
from eval_testset import HIGH, load_clips  # noqa: E402
from ser.audio import load_audio  # noqa: E402

CLASSES = ["Angry", "Calm", "Happy", "Sad"]
SENT_MODEL = "savasy/bert-base-turkish-sentiment-cased"
TREMO_MODEL = "coltekin/berturk-tremo"
EPS = 1e-4


# ---------- 1. ASR ----------

def transcribe(clip: dict, asr_model: str, device: str, force: bool, batch: int = 1) -> list[dict]:
    """Word list [{"w", "s", "e"}] of the clip's vocals, cached next to the analysis files."""
    cache = clip["rttm"].parent / "transkript.json"
    if cache.exists() and not force:
        data = json.loads(cache.read_text(encoding="utf-8"))
        if data.get("model") == asr_model:
            return data["words"]
    import torch
    from transformers import pipeline

    asr = pipeline("automatic-speech-recognition", model=asr_model, device=device,
                   torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32)
    y = load_audio(clip["audio"]["muziksiz"], sr=16000)
    out = asr({"raw": y, "sampling_rate": 16000}, chunk_length_s=30, batch_size=batch, return_timestamps="word",
              generate_kwargs={"language": "turkish", "task": "transcribe"})
    words = [{"w": c["text"].strip(), "s": float(c["timestamp"][0]),
              "e": float(c["timestamp"][1] if c["timestamp"][1] is not None else c["timestamp"][0] + 0.3)}
             for c in out["chunks"] if c["text"].strip()]
    cache.write_text(json.dumps({"model": asr_model, "text": out["text"], "words": words},
                                ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  {clip['name']}: {len(words)} kelime -> {cache}")
    del asr
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return words


# ---------- 2. Row text ----------

def row_texts(rows: pd.DataFrame, words: dict, context: float) -> list[str]:
    """Words whose middle is inside the row +- context, only from turns of the same speaker.

    Whisper does not know speakers, so a word is given to the speaker whose labelled
    row covers it; words outside every row of that speaker are not used.
    """
    texts = []
    for r in rows.itertuples():
        same = rows[(rows["clip"] == r.clip) & (rows.konusmaci == r.konusmaci)]
        lo, hi = r.baslangic - context, r.bitis + context
        picked = []
        for w in words[r.clip]:
            m = (w["s"] + w["e"]) / 2
            if lo <= m <= hi and ((same.baslangic - 0.2 <= m) & (m <= same.bitis + 0.2)).any():
                picked.append(w["w"])
        texts.append(" ".join(picked))
    return texts


# ---------- 3. Text scores ----------

def text_scores(texts: list[str], model_name: str, device: str) -> np.ndarray:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            batch = [t if t else "." for t in texts[i:i + 32]]
            enc = tok(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
            out.append(torch.softmax(model(**enc).logits, -1).cpu().numpy())
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
    return pd.DataFrame(np.vstack(out), columns=labels)


def to_four(sent: pd.DataFrame, tremo: pd.DataFrame, mode: str) -> np.ndarray:
    """Text distribution over CLASSES."""
    neg, pos = sent["negative"].to_numpy(), sent["positive"].to_numpy()
    val = np.stack([neg, pos, pos, neg], 1)
    a = tremo["Anger"] + tremo["Disgust"]
    h = tremo["Happy"] + tremo["Surprise"]
    s = tremo["Sadness"] + tremo["Fear"]
    tre = np.stack([a, (a + h + s) / 3, h, s], 1)
    T = {"valence": val, "tremo": tre, "both": val * tre}[mode]
    return T / T.sum(1, keepdims=True)


# ---------- 4. Fusion and scoring ----------

def fuse_gated(P_audio: np.ndarray, tremo: pd.DataFrame, alpha: float, has_text: np.ndarray) -> np.ndarray:
    sad = (tremo["Sadness"] + tremo["Fear"]).to_numpy().clip(EPS, 1 - EPS)
    w_sad = P_audio[:, 3] * sad ** (alpha * has_text)
    w_calm = P_audio[:, 1] * (1 - sad) ** (alpha * has_text)
    low = P_audio[:, 1] + P_audio[:, 3]
    P = P_audio.copy()
    P[:, 3] = low * w_sad / np.maximum(w_sad + w_calm, 1e-12)
    P[:, 1] = low - P[:, 3]
    return P.argmax(1)


def fuse(P_audio: np.ndarray, T: np.ndarray, alpha: float, has_text: np.ndarray) -> np.ndarray:
    logp = np.log(P_audio + EPS) + alpha * has_text[:, None] * np.log(T + EPS)
    return logp.argmax(1)


def score(y_true: np.ndarray, yp: np.ndarray, clips: np.ndarray) -> dict:
    hi_t, hi_p = np.isin(y_true, HIGH), np.isin(yp, HIGH)
    low = ~hi_t
    calm_sad = low & np.isin(yp, ["Calm", "Sad"])
    return {"accuracy": float((y_true == yp).mean()),
            "macro_f1": float(f1_score(y_true, yp, labels=sorted(set(y_true)), average="macro")),
            "arousal_acc": float((hi_t == hi_p).mean()),
            # Of the low-arousal rows that stayed low, how many got Calm vs Sad right
            "sakin_uzgun_acc": float((y_true[calm_sad] == yp[calm_sad]).mean()) if calm_sad.any() else np.nan,
            **{f"acc_{c}": float((y_true[clips == c] == yp[clips == c]).mean()) for c in sorted(set(clips))}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="dev")
    ap.add_argument("--audio-npz", help="default: results/testset_<set>/pieces_whisper_small-12_muziksiz_pencere.npz "
                                        "(the best audio setting on dev)")
    ap.add_argument("--asr-model", default="openai/whisper-large-v3-turbo",
                    help="ASR model; openai/whisper-small if the GPU is small")
    ap.add_argument("--context", type=float, default=3.0, help="seconds of text taken around each row")
    ap.add_argument("--min-words", type=int, default=2, help="rows with fewer words keep the audio decision")
    ap.add_argument("--mode", nargs="*", default=["valence", "tremo", "both", "gated"])
    ap.add_argument("--alpha", type=float, nargs="*", default=[0, 0.25, 0.5, 1, 2, 4])
    ap.add_argument("--asr-batch", type=int, default=1, help="30 s chunks per ASR step; 1 fits a 6 GB GPU")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--force-asr", action="store_true", help="transcribe again even if cached")
    args = ap.parse_args()

    clips = load_clips(ROOT / "data" / args.set)
    rows = pd.concat([c["scored"].assign(clip=c["name"]) for c in clips], ignore_index=True)
    y_true = rows.emotion.to_numpy().astype(str)

    npz_path = Path(args.audio_npz) if args.audio_npz else \
        ROOT / "results" / f"testset_{args.set}" / "pieces_whisper_small-12_muziksiz_pencere.npz"
    if not npz_path.exists():
        raise SystemExit(f"{npz_path} yok; önce: python scripts/eval_testset.py --set {args.set}")
    z = np.load(npz_path, allow_pickle=True)
    if list(z["y_rows"]) != list(y_true):
        raise SystemExit("npz'deki satırlar etiketlerle uyuşmuyor; eval_testset.py'yi yeniden çalıştır")
    lab = list(z["labels"])
    R = z["W"] @ z["P_global"][:, [lab.index(k) for k in CLASSES]]
    covered = R.sum(1) > 0
    P_audio = np.where(covered[:, None], R / np.maximum(R.sum(1, keepdims=True), 1e-9), 0.25)

    print("== ASR")
    words = {c["name"]: transcribe(c, args.asr_model, args.device, args.force_asr, args.asr_batch) for c in clips}
    texts = row_texts(rows, words, args.context)
    n_words = np.array([len(t.split()) for t in texts])
    has_text = (n_words >= args.min_words).astype(float)
    print(f"  metni olan satır: {int(has_text.sum())}/{len(rows)} (en az {args.min_words} kelime, ±{args.context}s)")

    print("== Metin modelleri")
    sent = text_scores(texts, SENT_MODEL, args.device)
    tremo = text_scores(texts, TREMO_MODEL, args.device)

    out_dir = ROOT / "results" / f"text_fusion_{args.set}"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_out = rows[["clip", "baslangic", "bitis", "konusmaci"]].assign(
        gercek=rows.emotion.map(EN2TR), metin=texts, kelime=n_words,
        metin_pozitif=sent["positive"].round(2).to_numpy(),
        **{f"tremo_{k}": tremo[k].round(2).to_numpy() for k in tremo.columns},
        **{f"ses_{EN2TR[k]}": P_audio[:, i].round(2) for i, k in enumerate(CLASSES)})

    results = []
    clip_col = rows["clip"].to_numpy()
    for mode in args.mode:
        T = None if mode == "gated" else to_four(sent, tremo, mode)
        for alpha in args.alpha:
            idx = fuse_gated(P_audio, tremo, alpha, has_text) if mode == "gated" else fuse(P_audio, T, alpha, has_text)
            yp = np.asarray(CLASSES)[idx]
            yp = np.where(covered, yp, "Yok")
            results.append({"mod": mode if alpha else "sadece ses", "alpha": alpha, **score(y_true, yp, clip_col)})
            rows_out[f"{mode}|{alpha:g}"] = [EN2TR.get(p, p) for p in yp]
    summary = pd.DataFrame(results).drop_duplicates(subset=["mod", "alpha"]) \
        .sort_values(["macro_f1", "accuracy"], ascending=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    rows_out.to_csv(out_dir / "rows.csv", index=False, encoding="utf-8-sig")
    print(f"\n== Ses + metin ({len(rows)} satır)")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\n-> {out_dir}  (rows.csv: her satırın metni; ASR'yi kontrol etmek için oku)")


if __name__ == "__main__":
    main()
