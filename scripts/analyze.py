"""One command for a real multi-speaker recording:

  1. diarization on the ORIGINAL audio   (who speaks when; pyannote works best on it)
  2. music removal with Demucs            (keeps only the voice; same length, same times)
  3. emotion of every speaker turn on the music-free audio

    python scripts/analyze.py data/test/tartisma1/tartisma1.wav --num-speakers 2 --device cuda

On the labelled test clip this order was the best combination: pyannote separated
the speakers best on the original audio (93 % vs 83 % on the Demucs audio), while
Whisper recognized emotions better without the music (0.67 vs 0.58 accuracy).
Speaker normalization is OFF by default: in a scene where a person is angry most
of the time, their "normal" voice is computed from angry speech and anger then looks
calm (0.08 accuracy on the test clip). Turn it on with --speaker-norm only when every
speaker also has neutral speech in the recording.

Outputs in results/analiz/<audio name>/:
    konusmacilar.rttm   diarization
    ses_muziksiz.wav    Demucs vocals (re-used on the next run)
    *.wav               every classified piece, named speaker_start-end_prediction
"""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import diarize  # noqa: E402
import predict  # noqa: E402
from ser.audio import load_audio  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", type=Path)
    ap.add_argument("--num-speakers", type=int, default=0, help="known speaker count (0 = let the model decide)")
    ap.add_argument("--backend", default="pyannote", choices=["pyannote", "sherpa"])
    ap.add_argument("--model", help="predict.py .joblib (default: the Whisper model in models/)")
    ap.add_argument("--speaker-norm", action="store_true",
                    help="normalize every speaker with their own turns (needs neutral speech per speaker)")
    ap.add_argument("--no-separate", action="store_true", help="skip Demucs (predict on the original audio)")
    ap.add_argument("--window", type=float, default=3.0, help="longest piece fed to the emotion model (s)")
    ap.add_argument("--min-seg", type=float, default=0.5)
    ap.add_argument("--device", default="cuda", help="cuda or cpu")
    ap.add_argument("--demucs-device", help="device for Demucs only (default: --device); cpu if GPU memory is short")
    ap.add_argument("--batch-size", type=int, default=8, help="pyannote batch size (lower if GPU memory runs out)")
    args = ap.parse_args()
    if not args.audio.is_file():
        raise SystemExit(f"Dosya bulunamadı: {args.audio}")
    out_dir = ROOT / "results" / "analiz" / args.audio.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Diarization on the original audio
    print(f"[1/3] konuşmacı ayrımı ({args.backend})")
    audio = load_audio(args.audio, sr=16000)
    dargs = SimpleNamespace(num_speakers=args.num_speakers, threshold=0.5, embedding="eres2net",
                            min_on=0.3, min_off=0.5, device=args.device, batch_size=args.batch_size)
    turns = (diarize.diarize_pyannote if args.backend == "pyannote" else diarize.diarize_sherpa)(audio, dargs)
    names = {}
    for _, _, k in turns:
        names.setdefault(k, f"Konusmaci_{len(names) + 1:02d}")
    rttm = out_dir / "konusmacilar.rttm"
    with open(rttm, "w", encoding="utf-8") as f:
        for s, e, k in turns:
            f.write(f"SPEAKER {args.audio.stem} 1 {s:.3f} {e - s:.3f} <NA> <NA> {names[k]} <NA> <NA>\n")
    for k, n in names.items():
        print(f"      {n}: {sum(e - s for s, e, kk in turns if kk == k):.1f} sn")

    # 2) Music removal
    if args.no_separate:
        emo_audio = args.audio
        print("[2/3] müzik ayırma atlandı")
    else:
        emo_audio = out_dir / "ses_muziksiz.wav"
        if emo_audio.exists() and emo_audio.stat().st_mtime > args.audio.stat().st_mtime:
            print("[2/3] müziksiz ses hazır (önceki çalıştırmadan)")
        else:
            print("[2/3] müzik ayırma (Demucs)")
            from ser.separate import demucs_vocals
            try:
                demucs_vocals(args.audio, emo_audio, device=args.demucs_device or args.device)
            except Exception as exc:  # e.g. CUDA out of memory: tell the user how to continue
                emo_audio.unlink(missing_ok=True)
                raise SystemExit(f"Demucs hatası: {exc}\nCPU ile deneyin: --demucs-device cpu") from exc

    # 3) Emotion per speaker turn on the music-free audio
    print("[3/3] duygu tahmini\n")
    pargs = SimpleNamespace(model=args.model, rttm=str(rttm), offset=0.0, min_seg=args.min_seg,
                            window=args.window, save_dir=str(out_dir / "dinleme"),
                            no_speaker_norm=not args.speaker_norm, device=args.device)
    bundle = predict.load_bundle(pargs)
    predict.cmd_predict_rttm(pargs, bundle, Path(emo_audio))
    print(f"\nçıktılar: {out_dir}")


if __name__ == "__main__":
    main()
