"""Run the reproducible training and evaluation pipeline from the project root.

    python scripts/train_models.py            calibrate + evaluate frozen V1, train + evaluate v2
    python scripts/train_models.py --skip-v2  frozen V1 only
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sepsislens.ml.training.train import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
