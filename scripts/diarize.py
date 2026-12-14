"""Speaker diarization: who speaks when. Two backends, same RTTM output.

  sherpa    pyannote segmentation-3.0 (ONNX, via sherpa-onnx) + a speaker-embedding
            model + simple clustering. Light: no torch, no Hugging Face token.
  pyannote  the full pyannote speaker-diarization-community-1 pipeline (segmentation,
            WeSpeaker embeddings, VBx clustering). Needs pyannote.audio and HF_TOKEN.

Who speaks when? The result is an RTTM file that predict.py uses to judge every
speaker against their own normal voice:

    python scripts/diarize.py D:\\yt_test\\tartisma1.wav --num-speakers 2
    python scripts/diarize.py D:\\yt_test\\tartisma1.wav --num-speakers 2 --backend sherpa   # no token needed
    python scripts/predict.py predict D:\\yt_test\\tartisma1.wav --rttm results/diarization/tartisma1.rttm

Steps inside the sherpa backend:
  1. pyannote segmentation-3.0 looks at 10 s windows and finds, frame by frame,
     which local speakers are active (also two at once)
  2. a speaker-embedding model turns every local speaker into a voice vector
  3. the vectors are clustered: into --num-speakers groups when the count is
     known, otherwise by a distance --threshold (lower = more speakers)

sherpa models are downloaded once into models/diarization/ (git-ignored).
Requires: pip install sherpa-onnx   |   pip install pyannote.audio  (+ $env:HF_TOKEN = "hf_...")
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


PYANNOTE_MODEL = "pyannote/speaker-diarization-community-1"


def diarize_sherpa(audio: np.ndarray, args) -> list[tuple[float, float, str]]:
    import sherpa_onnx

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
    turns = sd.process(np.ascontiguousarray(audio, dtype=np.float32)).sort_by_start_time()
    return [(t.start, t.end, str(t.speaker)) for t in turns]


def diarize_pyannote(audio: np.ndarray, args) -> list[tuple[float, float, str]]:
    import os

    import torch
    from pyannote.audio import Pipeline

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit('HF_TOKEN yok. Önce:  $env:HF_TOKEN = "hf_..."')
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    pipeline = Pipeline.from_pretrained(PYANNOTE_MODEL, token=token)
    pipeline.to(torch.device(device))
    # Smaller batches: the defaults can ask for >10 GB of GPU memory on a 6 GB card
    for name in ("embedding_batch_size", "segmentation_batch_size"):
        if hasattr(pipeline, name):
            setattr(pipeline, name, args.batch_size)
    kwargs = {"num_speakers": args.num_speakers} if args.num_speakers else {}
    # The waveform is passed in memory, so no audio decoding backend is needed
    output = pipeline({"waveform": torch.from_numpy(audio)[None], "sample_rate": 16000}, **kwargs)
    ann = getattr(output, "speaker_diarization", output)
    turns = sorted((float(seg.start), float(seg.end), str(label))
                   for seg, _, label in ann.itertracks(yield_label=True))
    del pipeline, output  # free GPU memory for the next step (e.g. Demucs)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return turns


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", type=Path)
    ap.add_argument("--num-speakers", type=int, default=0, help="known speaker count (0 = find it with --threshold)")
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="clustering distance when the count is unknown; lower -> more speakers")
    ap.add_argument("--embedding", default="eres2net", choices=sorted(EMBEDDINGS))
    ap.add_argument("--min-on", type=float, default=0.3, help="drop speech shorter than this (s)")
    ap.add_argument("--min-off", type=float, default=0.5, help="fill pauses shorter than this (s)")
    ap.add_argument("--backend", default="pyannote", choices=["sherpa", "pyannote"])
    ap.add_argument("--device", help="pyannote: cuda or cpu (default: cuda if available)")
    ap.add_argument("--batch-size", type=int, default=8, help="pyannote batch size (lower if GPU memory runs out)")
    ap.add_argument("--out", type=Path, help="RTTM path (default: results/diarization/<audio name>.rttm)")
    args = ap.parse_args()

    if not args.audio.is_file():
        raise SystemExit(f"Dosya bulunamadı: {args.audio}")
    audio = load_audio(args.audio, sr=16000)
    turns = diarize_sherpa(audio, args) if args.backend == "sherpa" else diarize_pyannote(audio, args)

    # Name speakers by first appearance: Konusmaci_01, Konusmaci_02, ...
    names = {}
    for _, _, k in turns:
        names.setdefault(k, f"Konusmaci_{len(names) + 1:02d}")
    tag = "_sherpa" if args.backend == "sherpa" else ""
    out = args.out or ROOT / "results" / "diarization" / f"{args.audio.stem}{tag}.rttm"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for s0, e0, k in turns:
            f.write(f"SPEAKER {args.audio.stem} 1 {s0:.3f} {e0 - s0:.3f} <NA> <NA> {names[k]} <NA> <NA>\n")

    what = args.embedding if args.backend == "sherpa" else "pyannote community-1"
    print(f"{len(audio) / 16000:.1f} sn ses, {len(names)} konuşmacı ({what})")
    for spk, name in names.items():
        mine = [(s0, e0) for s0, e0, k in turns if k == spk]
        print(f"  {name}: {len(mine)} sıra, {sum(e0 - s0 for s0, e0 in mine):.1f} sn")
    for s0, e0, k in turns:
        print(f"    {s0:6.1f}-{e0:6.1f}  {names[k]}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
