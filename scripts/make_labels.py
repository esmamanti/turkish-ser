"""Start the hand labels of a new clip from its diarization, WITHOUT any emotion prediction.

Writes, next to the audio:
    etiketler.csv   one row per speaker turn: start, end, speaker (from diarization),
                    empty emotion; you correct speakers and times and fill in emotions
    parcalar/       every turn as its own WAV (named by row number and time) to listen to

    python scripts/diarize.py data/test/halit1/halit1.wav --num-speakers 2 --out results/analiz/halit1/konusmacilar.rttm
    python scripts/make_labels.py data/test/halit1/halit1.wav --rttm results/analiz/halit1/konusmacilar.rttm

Rules for a fair test clip: label by listening only, before running any emotion
model on it; rename speakers to who they really are (e.g. Halit / Yildiz), so the
labels no longer copy the diarization; overlapped speech gets konusmaci = ikisi.
"""
import argparse
import sys
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from eval_clip import read_rttm  # noqa: E402
from ser.audio import load_audio  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", type=Path)
    ap.add_argument("--rttm", type=Path, required=True)
    ap.add_argument("--overwrite", action="store_true", help="replace an existing etiketler.csv")
    args = ap.parse_args()

    out_csv = args.audio.parent / "etiketler.csv"
    if out_csv.exists() and not args.overwrite:
        raise SystemExit(f"{out_csv} zaten var (üzerine yazmak için --overwrite)")
    turns = sorted(read_rttm(args.rttm))
    y = load_audio(args.audio, sr=16000)
    pieces = args.audio.parent / "parcalar"
    pieces.mkdir(exist_ok=True)
    for old in pieces.glob("*.wav"):
        old.unlink()

    with open(out_csv, "w", encoding="utf-8") as f:
        f.write("baslangic,bitis,konusmaci,duygu,not\n")
        for i, (s, e, k) in enumerate(turns, 1):
            # Overlap with the previous turn is flagged so it can be relabelled as "ikisi"
            ov = any(s2 < e and e2 > s for j, (s2, e2, _) in enumerate(turns, 1) if j != i)
            f.write(f"{s:.2f},{e:.2f},{k},,{'UST USTE? ' if ov else ''}taslak - dinleyip duzelt\n")
            sf.write(pieces / f"{i:02d}_{s:05.1f}-{e:05.1f}.wav", y[int(s * 16000): int(e * 16000)], 16000)
    print(f"{len(turns)} satır -> {out_csv}\ndinlemek için: {pieces}")
    print("Yapılacaklar: konusmaci (gerçek isim / ikisi), duygu (Kizgin/Sakin/Mutlu/Uzgun), "
          "gerekirse zamanları düzelt; 'taslak' notunu sil.")


if __name__ == "__main__":
    main()
