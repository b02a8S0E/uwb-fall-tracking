"""Tests for interval <-> frame-label conversion."""

from __future__ import annotations

import numpy as np
import pytest

from uwbfall.labels import intervals_to_mask, mask_to_intervals

RATE = 50.0


def test_interval_covers_half_open_frame_range() -> None:
    mask = intervals_to_mask([(0.10, 0.20)], n_frames=20, rate_hz=RATE)
    # 0.10 s -> frame 5, 0.20 s -> frame 10 (exclusive).
    assert np.flatnonzero(mask).tolist() == [5, 6, 7, 8, 9]


def test_empty_interval_list_gives_all_false() -> None:
    mask = intervals_to_mask([], n_frames=7, rate_hz=RATE)
    assert mask.dtype == bool
    assert mask.shape == (7,)
    assert not mask.any()


def test_interval_is_clipped_to_stream() -> None:
    mask = intervals_to_mask([(-1.0, 0.04), (0.30, 99.0)], n_frames=20, rate_hz=RATE)
    assert np.flatnonzero(mask).tolist() == [0, 1, 15, 16, 17, 18, 19]


def test_start_not_before_end_is_rejected() -> None:
    with pytest.raises(ValueError):
        intervals_to_mask([(0.5, 0.5)], n_frames=50, rate_hz=RATE)


def test_mask_to_intervals_separates_runs() -> None:
    mask = np.zeros(30, dtype=bool)
    mask[2:5] = True
    mask[10:11] = True
    mask[28:] = True
    assert mask_to_intervals(mask, rate_hz=RATE) == pytest.approx(
        [(0.04, 0.10), (0.20, 0.22), (0.56, 0.60)]
    )


def test_mask_to_intervals_empty() -> None:
    assert mask_to_intervals(np.zeros(5, dtype=bool), rate_hz=RATE) == []


def test_round_trip_on_frame_grid() -> None:
    rng = np.random.default_rng(0)
    intervals = []
    cursor = 0
    for _ in range(25):
        start = cursor + int(rng.integers(1, 40))
        stop = start + int(rng.integers(1, 200))
        intervals.append((start / RATE, stop / RATE))
        cursor = stop
    mask = intervals_to_mask(intervals, n_frames=cursor + 10, rate_hz=RATE)
    assert mask_to_intervals(mask, rate_hz=RATE) == pytest.approx(intervals)


def test_round_trip_at_other_rate() -> None:
    mask = intervals_to_mask([(1.0, 2.0)], n_frames=100, rate_hz=25.0)
    assert int(mask.sum()) == 25
    assert mask_to_intervals(mask, rate_hz=25.0) == pytest.approx([(1.0, 2.0)])
