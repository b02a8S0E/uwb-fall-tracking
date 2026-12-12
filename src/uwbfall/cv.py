"""Cross-validation helpers shared by the baselines.

Post-processing thresholds are tuned without looking at the fold they are
applied to: fold ``k`` uses settings tuned on the pooled holdout curves of
all other folds (nested tuning). Settings tuned on all folds together are
returned for use on validation/test.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from uwbfall.evaluate import evaluate_predictions
from uwbfall.io import FallEvent
from uwbfall.postprocess import Curve, curves_to_predictions, tune_postprocess
from uwbfall.reporting import summarise_report

LOG = logging.getLogger(__name__)


@dataclass
class FoldOutput:
    """Holdout probability curves of one fold plus its ground truth."""

    name: str
    curves: dict[str, Curve]
    events: list[FallEvent]
    durations: dict[str, float]


def _pool(folds: Sequence[FoldOutput]) -> FoldOutput:
    curves: dict[str, Curve] = {}
    durations: dict[str, float] = {}
    events: list[FallEvent] = []
    for fold in folds:
        curves.update(fold.curves)
        durations.update(fold.durations)
        events.extend(fold.events)
    return FoldOutput("pooled", curves, events, durations)


def nested_postprocess(
    folds: Sequence[FoldOutput],
    spec: Mapping[str, Sequence[float]],
    hop_s: float,
    raw_root: Path,
) -> dict[str, Any]:
    """Score every fold with settings tuned on the other folds.

    Returns per-fold summaries (with their settings), the summary of all
    folds' predictions pooled, mean ± std over folds, and the settings tuned
    on all folds together.

    Raises:
        ValueError: with fewer than two folds.
    """
    if len(folds) < 2:
        raise ValueError("nested tuning needs at least two folds")
    per_fold = []
    pooled_preds = []
    for k, fold in enumerate(folds):
        others = _pool([f for j, f in enumerate(folds) if j != k])
        params, _f1, _table = tune_postprocess(
            others.curves, others.events, others.durations, spec, hop_s, raw_root
        )
        preds = curves_to_predictions(fold.curves, fold.durations, params, hop_s)
        report = evaluate_predictions(preds, fold.events, fold.durations, raw_root)
        per_fold.append(
            {"fold": fold.name, "params": params.__dict__, **summarise_report(report)}
        )
        pooled_preds.extend(preds)
        LOG.info("fold %s: f1_mean %.4f", fold.name, report["ranking_score"]["f1_mean"])
    everything = _pool(folds)
    pooled = evaluate_predictions(
        pooled_preds, everything.events, everything.durations, raw_root
    )
    all_params, all_f1, _table = tune_postprocess(
        everything.curves,
        everything.events,
        everything.durations,
        spec,
        hop_s,
        raw_root,
    )
    scores = np.array([f["f1_mean"] for f in per_fold])
    return {
        "folds": per_fold,
        "f1_mean_over_folds": {
            "mean": float(scores.mean()),
            "std": float(scores.std()),
        },
        "pooled": summarise_report(pooled),
        "pooled_predictions": pooled_preds,
        "all_folds_params": all_params.__dict__,
        "all_folds_f1_mean": all_f1,
    }
