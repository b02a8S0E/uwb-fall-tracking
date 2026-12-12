"""Predict the test streams with a finished run's final model -> submission CSV.

Uses the run's final model (``final_model.txt`` for Baseline A, the final
checkpoint for the feature LSTM) and the post-processing tuned on the CV folds
of the run (nothing is tuned on the predicted streams). Every stream is processed on
its own. The CSV is checked with the official validator. The test labels are
withheld, so there is no score: submit the CSV through the challenge form.

Writes into the run folder: ``<split>_predictions.csv``, ``curves/<split>.npz``
and ``<split>_predict.json``.

Usage::

    uv run python scripts/predict_test.py --run submission/models/mctx_c10_a_s0
"""

from __future__ import annotations

import os

# LightGBM (Homebrew libomp) and PyTorch (bundled libomp) can crash or deadlock
# in one process on macOS when both use OpenMP threads (a feature-LSTM run
# loads both). One OpenMP thread is plenty for prediction. Must be set before
# numpy, LightGBM or PyTorch are imported.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import logging  # noqa: E402
from pathlib import Path  # noqa: E402

from uwbfall.predict import predict_split  # noqa: E402
from uwbfall.runs import load_config  # noqa: E402


def main() -> None:
    """Predict one official split with the final model of ``--run``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="results/<exp_name>")
    parser.add_argument("--split", default="test", help="official split to predict")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    raw_root = Path(load_config(args.run / "config.yaml")["raw_root"])
    predict_split(args.run, raw_root, args.split, args.run)


if __name__ == "__main__":
    main()
