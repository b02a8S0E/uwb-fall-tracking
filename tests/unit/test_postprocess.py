"""Tests for probability curve -> interval post-processing."""

from __future__ import annotations

import numpy as np
import pytest

from uwbfall.postprocess import (
    PostprocessParams,
    curve_to_intervals,
    curves_to_predictions,
    param_grid,
)

HOP = 0.2


def _curve(values: list[float]) -> tuple[np.ndarray, np.ndarray]:
    probs = np.array(values, dtype=np.float64)
    return np.arange(probs.size) * HOP, probs


def test_single_run_above_threshold() -> None:
    times, probs = _curve([0, 0, 0.9, 0.8, 0.95, 0, 0])
    out = curve_to_intervals(
        times, probs, PostprocessParams(t_high=0.5, t_low=0.5), HOP, 10.0
    )
    # Samples 2..4 cover [0.3, 0.9].
    assert out == [pytest.approx((0.3, 0.9, 0.95))]


def test_hysteresis_extends_with_low_threshold() -> None:
    times, probs = _curve([0, 0.4, 0.9, 0.4, 0.4, 0, 0.4, 0])
    params = PostprocessParams(t_high=0.8, t_low=0.3)
    out = curve_to_intervals(times, probs, params, HOP, 10.0)
    # The run 1..4 contains a high sample; the lone 0.4 at 6 does not.
    assert out == [pytest.approx((0.1, 0.9, 0.9))]


def test_merge_gap_and_min_duration() -> None:
    times, probs = _curve([0.9, 0.9, 0, 0.9, 0.9, 0, 0, 0, 0, 0.9, 0])
    merged = curve_to_intervals(
        times, probs, PostprocessParams(merge_gap_s=0.3), HOP, 10.0
    )
    assert [(round(a, 3), round(b, 3)) for a, b, _ in merged] == [
        (0.0, 0.9),
        (1.7, 1.9),
    ]
    long_only = curve_to_intervals(
        times, probs, PostprocessParams(merge_gap_s=0.3, min_duration_s=0.5), HOP, 10.0
    )
    assert [(round(a, 3), round(b, 3)) for a, b, _ in long_only] == [(0.0, 0.9)]


def test_smoothing_removes_single_spike() -> None:
    times, probs = _curve([0, 0, 0, 0.9, 0, 0, 0])
    params = PostprocessParams(smooth_s=0.6, t_high=0.5, t_low=0.5)
    assert curve_to_intervals(times, probs, params, HOP, 10.0) == []


def test_intervals_are_clipped_to_stream() -> None:
    times, probs = _curve([0.9, 0, 0, 0.9])
    out = curve_to_intervals(
        times, probs, PostprocessParams(), HOP, stream_duration_s=0.65
    )
    assert out[0][0] == 0.0
    assert out[-1][1] == pytest.approx(0.65)


def test_low_threshold_above_high_is_rejected() -> None:
    with pytest.raises(ValueError):
        PostprocessParams(t_high=0.4, t_low=0.6)


def test_curves_to_predictions() -> None:
    curves = {"a": _curve([0, 0.9, 0]), "b": _curve([0, 0, 0])}
    preds = curves_to_predictions(
        curves, {"a": 1.0, "b": 1.0}, PostprocessParams(), HOP
    )
    assert [(p.stream_id, round(p.t_start, 3), round(p.t_end, 3)) for p in preds] == [
        ("a", 0.1, 0.3)
    ]
    assert preds[0].t_alarm == pytest.approx(0.1)


def test_param_grid_expands_low_ratio() -> None:
    grid = param_grid(
        {"t_high": [0.5, 0.8], "low_ratio": [0.5, 1.0], "min_duration_s": [0.2]}
    )
    assert len(grid) == 4
    assert PostprocessParams(t_high=0.8, t_low=0.4, min_duration_s=0.2) in grid


def _bump() -> tuple[np.ndarray, np.ndarray]:
    """A wide triangular bump: 0.1 ... 1.0 ... 0.1 over 19 samples."""
    rise = np.linspace(0.1, 1.0, 10)
    return _curve([0.0] * 5 + list(rise) + list(rise[-2::-1]) + [0.0] * 5)


def test_peak_ratio_trims_to_the_core_of_the_bump() -> None:
    times, probs = _bump()
    wide = curve_to_intervals(times, probs, PostprocessParams(0.0, 0.5, 0.1), HOP, 10.0)
    core = curve_to_intervals(
        times, probs, PostprocessParams(0.0, 0.5, 0.1, peak_ratio=0.6), HOP, 10.0
    )
    assert len(wide) == len(core) == 1
    (w0, w1, ws), (c0, c1, cs) = wide[0], core[0]
    assert w0 < c0 < c1 < w1
    assert cs == ws == pytest.approx(1.0)
    kept = probs[(times >= c0) & (times <= c1)]
    assert kept.min() >= 0.6 - 1e-9


def test_edge_offsets_shift_the_interval_and_respect_the_stream() -> None:
    times, probs = _bump()
    base = PostprocessParams(0.0, 0.5, 0.5)
    shifted = PostprocessParams(0.0, 0.5, 0.5, start_offset_s=0.2, end_offset_s=-0.2)
    (b0, b1, _), (s0, s1, _) = (
        curve_to_intervals(times, probs, p, HOP, 10.0)[0] for p in (base, shifted)
    )
    assert s0 == pytest.approx(b0 + 0.2) and s1 == pytest.approx(b1 - 0.2)
    early = PostprocessParams(0.0, 0.5, 0.5, start_offset_s=-10.0)
    assert curve_to_intervals(times, probs, early, HOP, 10.0)[0][0] == 0.0


def test_tightening_can_drop_an_interval() -> None:
    times, probs = _bump()
    # Shrinking the ~2.2 s interval by 1.2 s on each side leaves nothing.
    gone = PostprocessParams(0.0, 0.5, 0.5, start_offset_s=1.2, end_offset_s=-1.2)
    assert curve_to_intervals(times, probs, gone, HOP, 10.0) == []
    # Trimming applies before the minimum duration check.
    short = PostprocessParams(0.0, 0.5, 0.1, min_duration_s=1.0, peak_ratio=0.9)
    assert curve_to_intervals(times, probs, short, HOP, 10.0) == []


@pytest.mark.parametrize("ratio", [-0.1, 1.0])
def test_peak_ratio_must_lie_in_zero_one(ratio: float) -> None:
    with pytest.raises(ValueError):
        PostprocessParams(peak_ratio=ratio)


def test_param_grid_accepts_the_tightening_settings() -> None:
    grid = param_grid(
        {"t_high": [0.5], "peak_ratio": [0.0, 0.5], "start_offset_s": [0.2],
         "end_offset_s": [-0.2]}
    )  # fmt: skip
    assert [(p.peak_ratio, p.start_offset_s, p.end_offset_s) for p in grid] == [
        (0.0, 0.2, -0.2),
        (0.5, 0.2, -0.2),
    ]
