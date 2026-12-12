"""Compare experiment runs over seeds with the paper's fold bootstrap.

Runs are ``results/<exp>_s<seed>/`` folders written by ``scripts/train.py`` or
``scripts/ensemble_curves.py``. ``fold_mean_diff`` takes, per CV fold, the mean
over each side's seeds and bootstraps the mean difference over the folds.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunScores:
    """Ranking scores (official ``f1_mean``) of one run."""

    exp: str
    seed: int
    folds: dict[str, float]
    pooled: float
    val: float | None
    # False alarms per hour: pooled CV and the official validation streams.
    cv_fa_per_hour: float | None = None
    val_fa_per_hour: float | None = None


def load_run(run_dir: Path) -> RunScores:
    """Read ``metrics.json`` and ``run.json`` of one run folder.

    Raises:
        FileNotFoundError: if either file is missing.
    """
    run_dir = Path(run_dir)
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    info = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    final = metrics.get("final")
    cv_fa = metrics["cv"]["pooled"].get("false_alarms_per_hour")
    val_fa = None if final is None else final["test"].get("false_alarms_per_hour")
    LOG.debug("read %s", run_dir)
    return RunScores(
        exp=run_dir.name.rsplit("_s", 1)[0],
        seed=int(info["seed"]),
        folds={f["fold"]: float(f["f1_mean"]) for f in metrics["cv"]["folds"]},
        pooled=float(metrics["cv"]["pooled"]["f1_mean"]),
        val=None if final is None else float(final["test"]["f1_mean"]),
        cv_fa_per_hour=None if cv_fa is None else float(cv_fa),
        val_fa_per_hour=None if val_fa is None else float(val_fa),
    )


def collect(results_root: Path, exp: str, seeds: Sequence[int]) -> list[RunScores]:
    """Runs ``<exp>_s<seed>`` for every seed.

    Raises:
        FileNotFoundError: if a run folder or its metrics are missing.
    """
    runs = []
    for seed in seeds:
        run_dir = Path(results_root) / f"{exp}_s{seed}"
        if not (run_dir / "metrics.json").is_file():
            raise FileNotFoundError(f"missing run {run_dir}")
        runs.append(load_run(run_dir))
    return runs


def _fold_seed_means(runs: Sequence[RunScores]) -> dict[str, float]:
    """Per fold, the mean score over the seeds of one experiment.

    Raises:
        ValueError: if the seeds do not cover the same folds.
    """
    folds = set(runs[0].folds)
    if any(set(r.folds) != folds for r in runs):
        raise ValueError(f"{runs[0].exp}: seeds cover different folds")
    return {f: float(np.mean([r.folds[f] for r in runs])) for f in sorted(folds)}


def fold_mean_diff(
    runs: Sequence[RunScores],
    reference: Sequence[RunScores],
    n_boot: int = 10000,
    seed: int = 0,
) -> dict[str, Any]:
    """The paper's comparison: per-fold seed means, bootstrap over the folds.

    Per fold, each side's score is averaged over its seeds and the reference
    mean is subtracted. The 95 % interval is the 2.5th-97.5th percentile of
    the mean difference over ``n_boot`` resamples of the folds (with
    replacement). The validation difference is the difference of the seed
    means of ``val``, without an interval (one set of streams); ``None`` if
    any run has no validation score.

    Raises:
        ValueError: if either side is empty, its seeds cover different folds,
            or the two sides do not cover the same folds.
    """
    if not runs or not reference:
        raise ValueError("runs and reference must not be empty")
    ours = _fold_seed_means(runs)
    ref = _fold_seed_means(reference)
    if set(ours) != set(ref):
        raise ValueError(
            f"{runs[0].exp} and {reference[0].exp} must cover the same folds"
        )
    folds = sorted(ours)
    diffs = np.array([ours[f] - ref[f] for f in folds])
    rng = np.random.default_rng(seed)
    # Resample the folds with replacement; each row is one bootstrap sample.
    idx = rng.integers(0, len(folds), size=(n_boot, len(folds)))
    boot = diffs[idx].mean(axis=1)
    vals = [r.val for r in runs if r.val is not None]
    ref_vals = [r.val for r in reference if r.val is not None]
    complete = len(vals) == len(runs) and len(ref_vals) == len(reference)
    val_diff = float(np.mean(vals) - np.mean(ref_vals)) if complete else None
    out: dict[str, Any] = {
        "exp": runs[0].exp,
        "reference": reference[0].exp,
        "n_folds": len(folds),
        "per_fold": {f: float(d) for f, d in zip(folds, diffs, strict=True)},
        "fold_diff": {
            "mean": float(diffs.mean()),
            "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        },
        "val_diff": val_diff,
    }
    LOG.info(
        "%s - %s: fold mean %+.3f [%+.3f, %+.3f] over %d folds",
        out["exp"],
        out["reference"],
        out["fold_diff"]["mean"],
        *out["fold_diff"]["ci95"],
        len(folds),
    )
    return out
