"""Turn per-sample fall probabilities into scored fall intervals.

Steps: optional moving-average smoothing, hysteresis (a run of samples at or
above ``t_low`` becomes an interval if it contains a sample at or above
``t_high``), merging of intervals separated by less than ``merge_gap_s``, and
removal of intervals shorter than ``min_duration_s``. Each sample stands for
``[t - hop/2, t + hop/2]``. An interval's score is its highest smoothed
probability, which the official evaluator uses to order matches.

Optional boundary tightening (all off by default), applied after merging and
before the minimum-duration check: ``peak_ratio`` > 0 trims each interval to
the samples around its peak that stay at or above ``peak_ratio * peak`` (a
wide, smooth bump shrinks to its core), and ``start_offset_s`` /
``end_offset_s`` shift the edges (positive = later). Intervals that collapse
are dropped.
"""

from __future__ import annotations

import itertools
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.ndimage import uniform_filter1d

from uwbfall.evaluate import evaluate_predictions
from uwbfall.io import FallEvent, Prediction
from uwbfall.labels import mask_to_intervals

LOG = logging.getLogger(__name__)

FloatArray = npt.NDArray[np.float64]
Curve = tuple[FloatArray, FloatArray]


@dataclass(frozen=True)
class PostprocessParams:
    """Post-processing settings (seconds and probabilities)."""

    smooth_s: float = 0.0
    t_high: float = 0.5
    t_low: float = 0.5
    min_duration_s: float = 0.0
    merge_gap_s: float = 0.0
    # Boundary tightening (0 = off): trim to >= peak_ratio * peak, shift edges.
    peak_ratio: float = 0.0
    start_offset_s: float = 0.0
    end_offset_s: float = 0.0

    def __post_init__(self) -> None:
        if self.t_low > self.t_high:
            raise ValueError("t_low must not exceed t_high")
        if not 0.0 <= self.peak_ratio < 1.0:
            raise ValueError("peak_ratio must lie in [0, 1)")


def smooth_curve(probs: FloatArray, smooth_s: float, hop_s: float) -> FloatArray:
    """Moving average over ``smooth_s`` seconds (unchanged below two samples)."""
    smoothed = np.asarray(probs, dtype=np.float64)
    width = int(round(smooth_s / hop_s))
    if width > 1:
        smoothed = uniform_filter1d(smoothed, size=width, mode="nearest")
    return smoothed


def detection_runs(
    probs: FloatArray, params: PostprocessParams, hop_s: float
) -> tuple[FloatArray, list[tuple[int, int]]]:
    """Smoothed curve and its sample runs ``[a, b)`` after hysteresis and merging.

    No tightening and no minimum-duration check yet (see ``curve_to_intervals``).
    """
    smoothed = smooth_curve(probs, params.smooth_s, hop_s)

    # Hysteresis: keep low-threshold runs that reach the high threshold.
    runs = []
    for start, stop in mask_to_intervals(smoothed >= params.t_low, rate_hz=1.0):
        a, b = int(start), int(stop)
        if smoothed[a:b].max() >= params.t_high:
            runs.append([a, b])

    # Merge runs whose sample gap is shorter than merge_gap_s.
    merged: list[list[int]] = []
    for a, b in runs:
        if merged and (a - merged[-1][1]) * hop_s < params.merge_gap_s:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return smoothed, [(a, b) for a, b in merged]


def curve_to_intervals(
    times_s: FloatArray,
    probs: FloatArray,
    params: PostprocessParams,
    hop_s: float,
    stream_duration_s: float,
) -> list[tuple[float, float, float]]:
    """Intervals ``(t_start, t_end, score)`` from one regularly sampled curve."""
    smoothed, merged = detection_runs(probs, params, hop_s)
    intervals = []
    for a, b in merged:
        score = float(smoothed[a:b].max())
        if params.peak_ratio > 0:
            a, b = _core(smoothed, a, b, params.peak_ratio * score)
        t_start = max(0.0, float(times_s[a]) - hop_s / 2 + params.start_offset_s)
        t_end = min(
            stream_duration_s, float(times_s[b - 1]) + hop_s / 2 + params.end_offset_s
        )
        if t_end - t_start < params.min_duration_s or t_end <= t_start:
            continue
        intervals.append((t_start, t_end, score))
    return intervals


def _core(smoothed: FloatArray, a: int, b: int, level: float) -> tuple[int, int]:
    """Samples ``[a', b')`` around the peak of ``[a, b)`` that stay >= ``level``."""
    peak = a + int(np.argmax(smoothed[a:b]))
    lo, hi = peak, peak + 1
    while lo > a and smoothed[lo - 1] >= level:
        lo -= 1
    while hi < b and smoothed[hi] >= level:
        hi += 1
    return lo, hi


def curves_to_predictions(
    curves: Mapping[str, Curve],
    durations: Mapping[str, float],
    params: PostprocessParams,
    hop_s: float,
) -> list[Prediction]:
    """Predictions for every stream; the alarm time is the interval start."""
    preds = []
    for sid, (times, probs) in curves.items():
        for t0, t1, score in curve_to_intervals(
            times, probs, params, hop_s, durations[sid]
        ):
            preds.append(Prediction(sid, t0, t1, score, t_alarm=t0))
    return preds


def param_grid(spec: Mapping[str, Sequence[float]]) -> list[PostprocessParams]:
    """All combinations of ``spec``; ``low_ratio`` sets ``t_low = ratio * t_high``.

    Raises:
        KeyError: for an unknown setting name.
    """
    allowed = {f.name for f in fields(PostprocessParams)} | {"low_ratio"}
    unknown = set(spec) - allowed
    if unknown:
        raise KeyError(f"unknown post-processing settings: {sorted(unknown)}")
    keys = list(spec)
    grid = []
    for values in itertools.product(*(spec[k] for k in keys)):
        setting = dict(zip(keys, (float(v) for v in values), strict=True))
        ratio = setting.pop("low_ratio", None)
        if ratio is not None:
            setting["t_low"] = ratio * setting.get("t_high", PostprocessParams.t_high)
        grid.append(PostprocessParams(**setting))
    return grid


def tune_postprocess(
    curves: Mapping[str, Curve],
    events: Sequence[FallEvent],
    durations: Mapping[str, float],
    spec: Mapping[str, Sequence[float]],
    hop_s: float,
    raw_root: Path,
) -> tuple[PostprocessParams, float, list[dict[str, Any]]]:
    """Grid search with the official evaluator (``--ignore-flagged`` rule).

    Returns the best settings (first on ties), their ranking score and the
    full table of tried settings with scores.

    Raises:
        ValueError: if the grid is empty.
    """
    grid = param_grid(spec)
    if not grid:
        raise ValueError("empty post-processing grid")
    table = []
    best, best_f1 = grid[0], -1.0
    for params in grid:
        preds = curves_to_predictions(curves, durations, params, hop_s)
        report = evaluate_predictions(preds, events, dict(durations), raw_root)
        f1 = float(report["ranking_score"]["f1_mean"])
        table.append({**params.__dict__, "f1_mean": f1})
        if f1 > best_f1:
            best, best_f1 = params, f1
    LOG.info("post-processing: best %s -> f1_mean %.4f", best, best_f1)
    return best, best_f1, table
