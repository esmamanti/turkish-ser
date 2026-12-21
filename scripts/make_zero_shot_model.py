"""Save emotion2vec+ large (its own emotion head, never trained by us) as a model file for eval_testset.py.

Columns angry, neutral, happy, sad -> Angry, Calm, Happy, Sad (neutral -> Calm is an assumption).
emotion2vec+ was trained on EmoBox, which includes TurEV, so its TurEV score is not valid;
the real clips were never seen by it, so a test on them is fair.

    python scripts/make_zero_shot_model.py
    python scripts/eval_testset.py --set dev --device cuda --model models/zs_emotion2vec_plus_large.joblib
"""
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ser.classifiers import ScorePassThrough  # noqa: E402

LABELS = ["Angry", "Calm", "Happy", "Sad"]

if __name__ == "__main__":
    out = ROOT / "models" / "zs_emotion2vec_plus_large.joblib"
    out.parent.mkdir(parents=True, exist_ok=True)
    m = ScorePassThrough(tuple(LABELS))
    # Only the "global" rows of eval_testset are meaningful; speaker normalization of scores is a rough extra
    joblib.dump({"feature": "emotion2vec_plus_large_scores", "sr": 16000, "labels": LABELS,
                 "global_model": m, "speaker_model": m, "zero_shot": True}, out)
    print(f"-> {out.relative_to(ROOT)}")
