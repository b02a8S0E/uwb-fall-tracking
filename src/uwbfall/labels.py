"""Conversion between fall intervals (seconds) and per-frame labels.

Convention: frame ``i`` covers the half-open time span ``[i / rate, (i + 1) / rate)``.
An interval ``[t_start, t_end)`` labels frames ``round(t_start * rate)`` up to
``round(t_end * rate) - 1``. On the 50 Hz grid of the challenge (times are
multiples of 0.02 s) the conversion is exact in both directions.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

LOG = logging.getLogger(__name__)

BoolArray = npt.NDArray[np.bool_]


def intervals_to_mask(
    intervals: Sequence[tuple[float, float]], n_frames: int, rate_hz: float
) -> BoolArray:
    """Return a boolean frame mask that is True inside any interval.

    Intervals reaching outside ``[0, n_frames / rate_hz]`` are clipped.

    Raises:
        ValueError: if an interval does not satisfy ``t_start < t_end``.
    """
    mask = np.zeros(n_frames, dtype=bool)
    for t_start, t_end in intervals:
        if not t_start < t_end:
            raise ValueError(f"interval start {t_start} must be before end {t_end}")
        first = max(0, int(round(t_start * rate_hz)))
        stop = min(n_frames, int(round(t_end * rate_hz)))
        if stop <= first:
            LOG.debug("interval (%.3f, %.3f) lies outside the stream", t_start, t_end)
            continue
        mask[first:stop] = True
    return mask


def mask_to_intervals(mask: BoolArray, rate_hz: float) -> list[tuple[float, float]]:
    """Return ``(t_start, t_end)`` in seconds for every run of True frames."""
    flags = np.asarray(mask, dtype=np.int8)
    if flags.size == 0:
        return []
    # +1 marks a run start, -1 the frame after a run end.
    edges = np.diff(np.concatenate([[0], flags, [0]]))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    return [
        (float(a) / rate_hz, float(b) / rate_hz)
        for a, b in zip(starts, stops, strict=True)
    ]
