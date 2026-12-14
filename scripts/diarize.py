"""Speaker diarization with pyannote segmentation-3.0 (ONNX, via sherpa-onnx).

Who speaks when? The result is an RTTM file that predict.py uses to judge every
speaker against their own normal voice:

    python scripts/diarize.py D:\\yt_test\\tartisma1.wav --num-speakers 2
    python scripts/predict.py predict D:\\yt_test\\tartisma1.wav --rttm results/diarization/tartisma1.rttm

Steps inside sherpa-onnx:
  1. pyannote segmentation-3.0 looks at 10 s windows and finds, frame by frame,
     which local speakers are active (also two at once)
  2. a speaker-embedding model turns every local speaker into a voice vector
  3. the vectors are clustered: into --num-speakers groups when the count is
     known, otherwise by a distance --threshold (lower = more speakers)

Models are downloaded once into models/diarization/ (git-ignored).
Requires: pip install sherpa-onnx
"""
import argparse
import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ser.audio import load_audio  # noqa: E402

MODEL_DIR = ROOT / "models" / "diarization"
SEG_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/"
           "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2")
EMB_BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
EMBEDDINGS = {
    # 3D-Speaker ERes2Net (the model used in the sherpa-onnx diarization examples)
    "eres2net": "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx",
    # WeSpeaker ResNet34 trained on VoxCeleb (celebrities from many countries)
    "wespeaker": "wespeaker_en_voxceleb_resnet34_LM.onnx",
    # NVIDIA NeMo TitaNet small
    "titanet": "nemo_en_titanet_small.onnx",
}


def fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"indiriliyor: {url.rsplit('/', 1)[-1]}")
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dest)
    return dest


def segmentation_model() -> Path:
    model = MODEL_DIR / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"
    if not model.exists():
        archive = fetch(SEG_URL, MODEL_DIR / "segmentation-3-0.tar.bz2")
        with tarfile.open(archive) as tar:
            tar.extractall(MODEL_DIR)
        archive.unlink()
    return model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", type=Path)
    ap.add_argument("--num-speakers", type=int, default=0, help="known speaker count (0 = find it with --threshold)")
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="clustering distance when the count is unknown; lower -> more speakers")
    ap.add_argument("--embedding", default="eres2net", choices=sorted(EMBEDDINGS))
    ap.add_argument("--min-on", type=float, default=0.3, help="drop speech shorter than this (s)")
    ap.add_argument("--min-off", type=float, default=0.5, help="fill pauses shorter than this (s)")
    ap.add_argument("--out", type=Path, help="RTTM path (default: results/diarization/<audio name>.rttm)")
    args = ap.parse_args()

    import sherpa_onnx

    if not args.audio.is_file():
        raise SystemExit(f"Dosya bulunamadı: {args.audio}")
    emb = fetch(EMB_BASE + EMBEDDINGS[args.embedding], MODEL_DIR / EMBEDDINGS[args.embedding])
    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(segmentation_model()))),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(emb)),
        clustering=sherpa_onnx.FastClusteringConfig(num_clusters=args.num_speakers or -1,
                                                    threshold=args.threshold),
        min_duration_on=args.min_on,
        min_duration_off=args.min_off,
    )
    if not config.validate():
        raise SystemExit("sherpa-onnx config is invalid (model files?)")
    sd = sherpa_onnx.OfflineSpeakerDiarization(config)

    audio = load_audio(args.audio, sr=sd.sample_rate)
    turns = sd.process(np.ascontiguousarray(audio, dtype=np.float32)).sort_by_start_time()

    # Name speakers by first appearance: Konusmaci_01, Konusmaci_02, ...
    names = {}
    for t in turns:
        names.setdefault(t.speaker, f"Konusmaci_{len(names) + 1:02d}")
    out = args.out or ROOT / "results" / "diarization" / f"{args.audio.stem}.rttm"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for t in turns:
            f.write(f"SPEAKER {args.audio.stem} 1 {t.start:.3f} {t.end - t.start:.3f} <NA> <NA> "
                    f"{names[t.speaker]} <NA> <NA>\n")

    print(f"{len(audio) / sd.sample_rate:.1f} sn ses, {len(names)} konuşmacı ({args.embedding})")
    for spk, name in names.items():
        mine = [t for t in turns if t.speaker == spk]
        print(f"  {name}: {len(mine)} sıra, {sum(t.end - t.start for t in mine):.1f} sn")
    for t in turns:
        print(f"    {t.start:6.1f}-{t.end:6.1f}  {names[t.speaker]}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
