"""Tests for the join / scene-change shortcut baseline."""

from __future__ import annotations

import numpy as np
import pytest

from uwbfall.io import FallEvent
from uwbfall.shortcut import (
    find_peaks,
    fit_placement,
    place_predictions,
    profile_change,
)

RATE = 50.0


def _event(t0: float, t1: float, stream_id: str = "s") -> FallEvent:
    return FallEvent(stream_id, "e", t0, t1, "Chute01", False, "normal", False,
                     "p", 0.0, 1.0, "Dataset 1")  # fmt: skip


def test_profile_change_peaks_at_scene_step() -> None:
    mag = np.ones((3, 400, 8), dtype=np.float32)
    mag[:, 200:, :] = 2.0  # the static profile doubles at frame 200
    curve = profile_change(mag, win_frames=50, gap_frames=5)
    assert curve.shape == (400,)
    assert int(np.argmax(curve)) in range(195, 206)
    # ||after - before|| / ||before|| = ||1|| / ||1|| = 1 at the step.
    assert curve[200] == pytest.approx(1.0, rel=1e-5)
    assert curve[100] == pytest.approx(0.0, abs=1e-6)
    # Too close to the edges for full windows -> zero.
    assert curve[10] == 0.0 and curve[395] == 0.0


def test_profile_change_rejects_bad_window() -> None:
    with pytest.raises(ValueError):
        profile_change(np.ones((1, 10, 2), np.float32), win_frames=0, gap_frames=1)


def test_find_peaks_respects_threshold_and_separation() -> None:
    curve = np.zeros(300)
    curve[[50, 55, 150, 250]] = [0.9, 0.5, 0.2, 0.7]
    assert find_peaks(curve, threshold=0.3, min_sep_frames=20).tolist() == [50, 250]
    assert find_peaks(curve, threshold=0.1, min_sep_frames=2).tolist() == [
        50, 55, 150, 250,
    ]  # fmt: skip


def test_fit_placement_uses_median_lag_and_duration() -> None:
    candidates = {"s": np.array([10.0, 30.0, 52.0])}
    events = [_event(12.0, 13.0), _event(33.0, 35.0), _event(56.0, 58.0)]
    offset, duration = fit_placement(candidates, events, max_lag_s=10.0)
    assert offset == pytest.approx(3.0)  # lags 2, 3, 4
    assert duration == pytest.approx(2.0)  # durations 1, 2, 2


def test_fit_placement_ignores_falls_without_recent_candidate() -> None:
    candidates = {"s": np.array([10.0])}
    events = [_event(12.0, 13.0), _event(80.0, 81.0)]
    offset, _ = fit_placement(candidates, events, max_lag_s=10.0)
    assert offset == pytest.approx(2.0)


def test_fit_placement_needs_at_least_one_pair() -> None:
    with pytest.raises(ValueError):
        fit_placement({"s": np.array([50.0])}, [_event(1.0, 2.0)], max_lag_s=5.0)


def test_place_predictions_threshold_offset_and_clipping() -> None:
    preds = place_predictions(
        "s",
        times_s=np.array([1.0, 5.0, 9.0]),
        scores=np.array([0.2, 0.8, 0.9]),
        threshold=0.5,
        offset_s=0.5,
        duration_s=2.0,
        stream_duration_s=10.0,
    )
    assert [(p.t_start, p.t_end, p.score) for p in preds] == [
        (5.5, 7.5, 0.8),
        (9.5, 10.0, 0.9),
    ]
    assert all(p.stream_id == "s" for p in preds)


def test_place_predictions_drops_intervals_past_the_end() -> None:
    preds = place_predictions(
        "s", np.array([9.9]), np.array([1.0]), 0.0, 0.5, 1.0, stream_duration_s=10.0
    )
    assert preds == []
