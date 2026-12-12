"""Shortcut diagnostics: how far do segment joins / scene changes alone get?

Streams are spliced from separate recordings, and fall recordings come from a
different room setup (the mat). A join into a fall segment therefore shows a
large change of the static range profile, and the fall starts about 3 s later.
This module turns that cue into a detector:

1. candidates: join times (oracle, from the composition) or peaks of the
   profile-change curve (no oracle);
2. each candidate is scored by the profile change across it;
3. a fixed-size interval is placed at a fixed lag after each candidate whose
   score passes a threshold. Lag and size are medians from training data.

A model that does not clearly beat this baseline may be exploiting the
splicing rather than detecting falls.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from uwbfall.datasets import StreamSet
from uwbfall.evaluate import evaluate_predictions
from uwbfall.io import FallEvent, Prediction
from uwbfall.preprocess import iq_magnitude

LOG = logging.getLogger(__name__)

FloatArray = npt.NDArray[np.float64]


def profile_change(
    mag: npt.NDArray[np.float32], win_frames: int, gap_frames: int
) -> FloatArray:
    """Relative change of the mean range profile across every frame.

    For frame ``i`` the mean profile over ``[i - gap - win, i - gap)`` is
    compared with the one over ``[i + gap, i + gap + win)`` (all radars and
    bins together): ``||after - before|| / ||before||``. The gap skips the
    0.2 s crossfade. Frames without two full windows get 0.

    Raises:
        ValueError: if ``win_frames`` < 1 or ``gap_frames`` < 0.
    """
    if win_frames < 1 or gap_frames < 0:
        raise ValueError("need win_frames >= 1 and gap_frames >= 0")
    n_frames = mag.shape[1]
    first = gap_frames + win_frames
    curve = np.zeros(n_frames, dtype=np.float64)
    # Valid centres i need i - first >= 0 and i + first <= n_frames.
    centres = np.arange(first, n_frames - first + 1)
    if centres.size == 0:
        return curve
    numerator = np.zeros(centres.size)
    denominator = np.zeros(centres.size)
    for radar in range(mag.shape[0]):
        # Window means from a cumulative sum (float64 for precision).
        cs = np.zeros((n_frames + 1, mag.shape[2]), dtype=np.float64)
        np.cumsum(mag[radar], axis=0, dtype=np.float64, out=cs[1:])
        before = (cs[centres - gap_frames] - cs[centres - first]) / win_frames
        after = (cs[centres + first] - cs[centres + gap_frames]) / win_frames
        numerator += np.sum((after - before) ** 2, axis=1)
        denominator += np.sum(before**2, axis=1)
    curve[centres] = np.sqrt(numerator) / (np.sqrt(denominator) + 1e-12)
    return curve


def find_peaks(
    curve: FloatArray, threshold: float, min_sep_frames: int
) -> npt.NDArray[np.int64]:
    """Local maxima at or above ``threshold``, at least ``min_sep_frames`` apart.

    Peaks are kept greedily from the highest down (non-maximum suppression).
    """
    inner = np.arange(1, curve.size - 1)
    is_peak = (
        (curve[inner] >= curve[inner - 1])
        & (curve[inner] > curve[inner + 1])
        & (curve[inner] >= threshold)
    )
    peaks = inner[is_peak]
    kept: list[int] = []
    for index in peaks[np.argsort(-curve[peaks], kind="stable")]:
        if all(abs(int(index) - k) >= min_sep_frames for k in kept):
            kept.append(int(index))
    return np.array(sorted(kept), dtype=np.int64)


def fit_placement(
    candidates_s: Mapping[str, FloatArray],
    events: Sequence[FallEvent],
    max_lag_s: float,
) -> tuple[float, float]:
    """Median lag (fall onset minus latest earlier candidate) and fall duration.

    Falls without a candidate in the ``max_lag_s`` before their onset do not
    contribute to the lag.

    Raises:
        ValueError: if no fall has a candidate before it.
    """
    lags = []
    for event in events:
        times = candidates_s.get(event.stream_id, np.empty(0))
        earlier = times[(times <= event.t_start) & (times >= event.t_start - max_lag_s)]
        if earlier.size:
            lags.append(event.t_start - float(earlier.max()))
    if not lags:
        raise ValueError("no fall has a candidate before its onset")
    durations = [e.t_end - e.t_start for e in events]
    offset, duration = float(np.median(lags)), float(np.median(durations))
    LOG.info(
        "placement from %d/%d falls: lag %.2f s, duration %.2f s",
        len(lags),
        len(events),
        offset,
        duration,
    )
    return offset, duration


def place_predictions(
    stream_id: str,
    times_s: FloatArray,
    scores: FloatArray,
    threshold: float,
    offset_s: float,
    duration_s: float,
    stream_duration_s: float,
) -> list[Prediction]:
    """One interval ``[t + offset, t + offset + duration]`` per passing candidate.

    Intervals are clipped to the stream; those starting at or after its end
    are dropped.
    """
    preds = []
    for t, score in zip(times_s, scores, strict=True):
        if score < threshold:
            continue
        start = float(t) + offset_s
        end = min(start + duration_s, stream_duration_s)
        if start >= stream_duration_s or end <= start:
            continue
        preds.append(Prediction(stream_id, start, end, float(score)))
    return preds


VARIANTS = ("oracle", "scene")

Candidates = dict[str, tuple[FloatArray, FloatArray]]


@dataclass(frozen=True)
class ShortcutConfig:
    """Settings of the shortcut baseline (all times in seconds)."""

    win_s: float = 1.0  # mean-profile window on each side
    gap_s: float = 0.12  # skipped around the centre (crossfade)
    peak_min: float = 0.05  # lowest curve value kept as a "scene" candidate
    min_sep_s: float = 2.0  # minimum distance between "scene" candidates
    max_lag_s: float = 10.0  # candidate-to-onset lag considered when fitting
    n_thresholds: int = 25  # score quantiles tried when tuning
    rate_hz: float = 50.0


def stream_candidates(
    cir: npt.NDArray[np.float32],
    joins_s: FloatArray,
    variant: str,
    config: ShortcutConfig,
) -> tuple[FloatArray, FloatArray]:
    """Candidate times (s) and their profile-change scores for one stream.

    ``oracle`` uses the true join times; ``scene`` uses peaks of the curve.

    Raises:
        ValueError: for an unknown variant.
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; use one of {VARIANTS}")
    rate = config.rate_hz
    curve = profile_change(
        iq_magnitude(cir),
        win_frames=int(round(config.win_s * rate)),
        gap_frames=int(round(config.gap_s * rate)),
    )
    if variant == "oracle":
        frames = np.clip(np.round(joins_s * rate).astype(np.int64), 0, curve.size - 1)
    else:
        frames = find_peaks(curve, config.peak_min, int(round(config.min_sep_s * rate)))
    return frames / rate, curve[frames]


def _candidates(
    stream_set: StreamSet, variant: str, config: ShortcutConfig
) -> Candidates:
    out: Candidates = {}
    for sid in stream_set.stream_ids:
        out[sid] = stream_candidates(
            stream_set.load_cir(sid), stream_set.joins_s(sid), variant, config
        )
        LOG.debug("%s: %d candidates", sid, out[sid][0].size)
    return out


def _predict(
    candidates: Candidates,
    durations: Mapping[str, float],
    threshold: float,
    offset_s: float,
    duration_s: float,
) -> list[Prediction]:
    preds: list[Prediction] = []
    for sid, (times, scores) in candidates.items():
        preds.extend(
            place_predictions(
                sid, times, scores, threshold, offset_s, duration_s, durations[sid]
            )
        )
    return preds


def run_shortcut(
    train: StreamSet,
    test: StreamSet,
    variant: str,
    config: ShortcutConfig,
    raw_root: Path,
) -> dict[str, Any]:
    """Fit the shortcut detector on ``train`` and score it on ``test``.

    Lag and duration are medians on ``train``; the score threshold is the
    quantile of ``train`` candidate scores with the best official ranking
    score on ``train``. Returns the parameters, the train score, the official
    test report and the test predictions.
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; use one of {VARIANTS}")
    train_cands = _candidates(train, variant, config)
    offset_s, duration_s = fit_placement(
        {sid: times for sid, (times, _scores) in train_cands.items()},
        train.events,
        config.max_lag_s,
    )
    all_scores = np.concatenate([scores for _t, scores in train_cands.values()])
    grid = np.unique(
        np.quantile(all_scores, np.linspace(0.0, 0.98, config.n_thresholds))
    )
    best_threshold, best_f1 = float(grid[0]), -1.0
    for threshold in grid:
        preds = _predict(
            train_cands, train.durations, float(threshold), offset_s, duration_s
        )
        f1 = evaluate_predictions(preds, train.events, train.durations, raw_root)[
            "ranking_score"
        ]["f1_mean"]
        LOG.debug("threshold %.4f -> train f1_mean %.4f", threshold, f1)
        if f1 > best_f1:
            best_threshold, best_f1 = float(threshold), float(f1)
    test_cands = train_cands if test is train else _candidates(test, variant, config)
    test_preds = _predict(
        test_cands, test.durations, best_threshold, offset_s, duration_s
    )
    report = evaluate_predictions(test_preds, test.events, test.durations, raw_root)
    LOG.info(
        "%s %s -> %s: threshold %.4f, train f1_mean %.4f, test f1_mean %.4f",
        variant,
        train.name,
        test.name,
        best_threshold,
        best_f1,
        report["ranking_score"]["f1_mean"],
    )
    return {
        "params": {
            "offset_s": offset_s,
            "duration_s": duration_s,
            "threshold": best_threshold,
        },
        "train_f1_mean": best_f1,
        "test": report,
        "predictions": test_preds,
    }
