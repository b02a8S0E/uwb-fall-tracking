"""Shared experiment flow: CV over folds, then one final train -> test run.

A model family supplies ``fit_predict(tag, train, test) -> curves``: train on
``train`` and return fall-probability curves for every stream of ``test``.
This module does the rest for every family alike:

1. one ``fit_predict`` per CV fold (``tag`` = fold name), holdout curves saved;
2. nested post-processing tuning across folds (``uwbfall.cv``);
3. ``fit_predict("final", ...)``, post-processing tuned on all CV folds,
   scored with the official CLI when ``official_streams_dir`` is given;
4. a test-tuned score, reported only as an optimistic upper bound.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from uwbfall.cv import FoldOutput, nested_postprocess
from uwbfall.datasets import StreamSet
from uwbfall.evaluate import evaluate_predictions, run_official_cli
from uwbfall.io import write_submission
from uwbfall.postprocess import (
    Curve,
    PostprocessParams,
    curves_to_predictions,
    tune_postprocess,
)
from uwbfall.reporting import summarise_report

LOG = logging.getLogger(__name__)

FitPredict = Callable[[str, StreamSet, StreamSet], dict[str, Curve]]


def save_curves(curves: Mapping[str, Curve], path: Path) -> None:
    """Store curves as ``stream_id -> [times; probs]`` in a compressed npz."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {sid: np.stack(curve) for sid, curve in curves.items()}
    # numpy's stubs type **kwds like the allow_pickle flag; the call is valid.
    np.savez_compressed(path, **arrays)  # type: ignore[arg-type]


def load_curves(path: Path) -> dict[str, Curve]:
    """Read curves written by :func:`save_curves` (``stream_id -> (times, probs)``).

    Raises:
        FileNotFoundError: if ``path`` does not exist.
    """
    with np.load(path) as data:
        return {
            sid: (data[sid][0].astype(np.float64), data[sid][1].astype(np.float64))
            for sid in data.files
        }


def run_cv_and_final(
    folds: Sequence[tuple[str, StreamSet, StreamSet]],
    final: tuple[StreamSet, StreamSet] | None,
    fit_predict: FitPredict,
    grid: Mapping[str, Sequence[float]],
    hop_s: float,
    run_dir: Path,
    raw_root: Path,
    official_streams_dir: Path | None = None,
) -> dict[str, Any]:
    """Run CV and the final train -> test check; write curves and predictions.

    Files in ``run_dir``: ``curves/<fold>.npz``, ``curves/final.npz``,
    ``cv_predictions.csv``, ``final_predictions.csv`` and, with the official
    CLI, ``final_report.json``. With ``final=None`` only the CV part runs and
    ``final`` is None in the result.
    """
    run_dir = Path(run_dir)
    outputs: list[FoldOutput] = []
    for name, train, holdout in folds:
        LOG.info("fold %s: train %s -> holdout %s", name, train.name, holdout.name)
        curves = fit_predict(name, train, holdout)
        save_curves(curves, run_dir / "curves" / f"{name}.npz")
        outputs.append(FoldOutput(name, curves, holdout.events, holdout.durations))
    cv = nested_postprocess(outputs, grid, hop_s, raw_root)
    write_submission(cv.pop("pooled_predictions"), run_dir / "cv_predictions.csv")
    if final is None:
        LOG.info("CV only: final train -> test run skipped")
        return {"cv": cv, "final": None}

    final_train, final_test = final
    LOG.info("final: train %s -> test %s", final_train.name, final_test.name)
    curves = fit_predict("final", final_train, final_test)
    save_curves(curves, run_dir / "curves" / "final.npz")
    params = PostprocessParams(**cv["all_folds_params"])
    preds = curves_to_predictions(curves, final_test.durations, params, hop_s)
    pred_csv = run_dir / "final_predictions.csv"
    write_submission(preds, pred_csv)
    if official_streams_dir is not None:
        report = run_official_cli(
            pred_csv, raw_root, official_streams_dir, run_dir / "final_report.json"
        )
    else:
        report = evaluate_predictions(
            preds, final_test.events, final_test.durations, raw_root
        )
    _best, optimistic_f1, _table = tune_postprocess(
        curves, final_test.events, final_test.durations, grid, hop_s, raw_root
    )
    return {
        "cv": cv,
        "final": {
            "train_set": final_train.name,
            "test_set": final_test.name,
            "params": params.__dict__,
            "test": summarise_report(report),
            "optimistic_f1_mean_tuned_on_test": optimistic_f1,
        },
    }
