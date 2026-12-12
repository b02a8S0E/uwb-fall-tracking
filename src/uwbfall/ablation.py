"""Reviewer ablation report: one table for the submitted runs and their variants.

Each row is one experiment over its seeds (``results/<exp>_s<seed>/``): pooled
CV and validation ranking scores (mean, min, max over seeds) and false alarms
per hour. Each comparison is the paper's fold bootstrap
(``compare.fold_mean_diff``) of an ablated row against the submitted row of the
same family, with the seeds of the two rows. The post-processing line shows
how much tuning the post-processing on the validation streams would add
(``final.optimistic_f1_mean_tuned_on_test`` vs ``final.test.f1_mean``).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from uwbfall.compare import RunScores, collect, fold_mean_diff

LOG = logging.getLogger(__name__)


def _spread(values: Sequence[float | None]) -> dict[str, float] | None:
    """Mean, min and max over seeds; ``None`` if any seed lacks the value."""
    present = [v for v in values if v is not None]
    if not present or len(present) != len(values):
        return None
    array = np.asarray(present, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def _mean(values: Sequence[float | None]) -> float | None:
    """Mean over seeds; ``None`` if any seed lacks the value."""
    spread = _spread(values)
    return None if spread is None else spread["mean"]


def summarise_row(label: str, runs: Sequence[RunScores]) -> dict[str, Any]:
    """Scores of one experiment over its seeds.

    ``val`` and the false-alarm rates are ``None`` when a seed lacks them
    (e.g. a CV-only run), so a partial mean is never reported.
    """
    return {
        "label": label,
        "exp": runs[0].exp,
        "seeds": [r.seed for r in runs],
        "cv_pooled": _spread([r.pooled for r in runs]),
        "val": _spread([r.val for r in runs]),
        "cv_fa_per_hour": _mean([r.cv_fa_per_hour for r in runs]),
        "val_fa_per_hour": _mean([r.val_fa_per_hour for r in runs]),
    }


def _postprocessing_on_val(
    results_root: Path, exp: str, seeds: Sequence[int]
) -> dict[str, Any]:
    """Validation score with post-processing tuned on CV vs tuned on val itself.

    Raises:
        KeyError: if a run has no ``final.optimistic_f1_mean_tuned_on_test``.
    """
    vals, tuned = [], []
    for seed in seeds:
        path = results_root / f"{exp}_s{seed}" / "metrics.json"
        final = json.loads(path.read_text(encoding="utf-8")).get("final") or {}
        if "optimistic_f1_mean_tuned_on_test" not in final:
            raise KeyError(f"{path}: no final.optimistic_f1_mean_tuned_on_test")
        vals.append(float(final["test"]["f1_mean"]))
        tuned.append(float(final["optimistic_f1_mean_tuned_on_test"]))
    val, val_tuned = float(np.mean(vals)), float(np.mean(tuned))
    return {
        "exp": exp,
        "val": val,
        "val_tuned_on_val": val_tuned,
        "diff": val_tuned - val,
    }


def build_report(config: Mapping[str, Any]) -> dict[str, Any]:
    """Rows, fold-bootstrap comparisons and the post-processing line.

    ``config`` holds ``results_root``, ``rows`` (``label``, ``exp``, ``seeds``),
    ``comparisons`` (``exp``, ``reference``; both must be rows, whose seeds
    they use), ``n_boot``, ``boot_seed`` and ``postprocessing_on_val`` (a row's
    ``exp``).

    Raises:
        ValueError: if an experiment appears in two rows, or a comparison or
            the post-processing line names an experiment that is not a row.
        FileNotFoundError: if a run folder or its metrics are missing.
    """
    results_root = Path(config["results_root"])
    n_boot = int(config.get("n_boot", 10000))
    boot_seed = int(config.get("boot_seed", 0))

    runs: dict[str, list[RunScores]] = {}
    rows = []
    for row in config["rows"]:
        exp = str(row["exp"])
        if exp in runs:
            raise ValueError(f"{exp} appears in more than one row")
        runs[exp] = collect(results_root, exp, [int(s) for s in row["seeds"]])
        LOG.info("read %s seeds %s from %s", exp, list(row["seeds"]), results_root)
        rows.append(summarise_row(str(row["label"]), runs[exp]))

    def _row_runs(exp: str) -> list[RunScores]:
        if exp not in runs:
            raise ValueError(f"{exp} is not a row of the report")
        return runs[exp]

    comparisons = []
    for comparison in config.get("comparisons", []):
        ours = _row_runs(str(comparison["exp"]))
        reference = _row_runs(str(comparison["reference"]))
        comparisons.append(fold_mean_diff(ours, reference, n_boot, boot_seed))

    post_exp = str(config["postprocessing_on_val"])
    post_seeds = [r.seed for r in _row_runs(post_exp)]
    return {
        "rows": rows,
        "comparisons": comparisons,
        "postprocessing_on_val": _postprocessing_on_val(
            results_root, post_exp, post_seeds
        ),
    }


def _fmt_spread(spread: Mapping[str, float] | None) -> str:
    """``mean (min–max)``, or the mean alone when min equals max."""
    if spread is None:
        return "-"
    if spread["min"] == spread["max"]:
        return f"{spread['mean']:.3f}"
    return f"{spread['mean']:.3f} ({spread['min']:.3f}–{spread['max']:.3f})"


def _fmt(value: float | None, sign: bool = False) -> str:
    """Three decimals (with sign if asked), ``-`` for a missing value."""
    if value is None:
        return "-"
    return f"{value:+.3f}" if sign else f"{value:.3f}"


def to_markdown(report: Mapping[str, Any]) -> str:
    """Scores table, differences table and the post-processing line."""
    lines = [
        "| Variant | Seeds | CV pooled, mean (min–max) | Val, mean (min–max)"
        " | CV FA/h | Val FA/h |",
        "|---|---|---|---|---|---|",
    ]
    for row in report["rows"]:
        seeds = ",".join(str(s) for s in row["seeds"])
        lines.append(
            f"| {row['label']} | {seeds} | {_fmt_spread(row['cv_pooled'])}"
            f" | {_fmt_spread(row['val'])} | {_fmt(row['cv_fa_per_hour'])}"
            f" | {_fmt(row['val_fa_per_hour'])} |"
        )
    lines += [
        "",
        "| Run | Reference | CV fold Δ [95 % CI] | Val Δ |",
        "|---|---|---|---|",
    ]
    for diff in report["comparisons"]:
        low, high = diff["fold_diff"]["ci95"]
        lines.append(
            f"| {diff['exp']} | {diff['reference']}"
            f" | {diff['fold_diff']['mean']:+.3f} [{low:+.3f}, {high:+.3f}]"
            f" | {_fmt(diff['val_diff'], sign=True)} |"
        )
    post = report["postprocessing_on_val"]
    lines += [
        "",
        f"Post-processing tuned on val ({post['exp']}): val {post['val']:.3f}"
        f" with the CV-tuned parameters, {post['val_tuned_on_val']:.3f} with"
        f" parameters tuned on val itself ({post['diff']:+.3f}).",
    ]
    return "\n".join(lines) + "\n"
