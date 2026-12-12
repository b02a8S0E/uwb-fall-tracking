"""Tests for I/Q magnitude, repeated-frame handling and clutter removal."""

from __future__ import annotations

import numpy as np
import pytest

from uwbfall.preprocess import (
    fill_repeats,
    iq_magnitude,
    remove_background_ema,
    remove_clutter,
    repeat_mask,
)


def test_iq_magnitude_uses_concatenated_halves() -> None:
    cir = np.zeros((1, 1, 368), dtype=np.float32)
    cir[0, 0, 0] = 3.0  # I of bin 0
    cir[0, 0, 184] = 4.0  # Q of bin 0
    cir[0, 0, 1] = 1.0  # I of bin 1 (no Q)
    mag = iq_magnitude(cir)
    assert mag.shape == (1, 1, 184)
    assert mag.dtype == np.float32
    assert mag[0, 0, 0] == pytest.approx(5.0)
    assert mag[0, 0, 1] == pytest.approx(1.0)
    assert mag[0, 0, 2] == 0.0


def test_iq_magnitude_rejects_odd_bin_count() -> None:
    with pytest.raises(ValueError):
        iq_magnitude(np.zeros((1, 2, 367), dtype=np.float32))


def test_repeat_mask_marks_exact_copies_only() -> None:
    cir = np.zeros((2, 5, 3), dtype=np.float32)
    cir[0] = np.array([[1, 1, 1], [1, 1, 1], [2, 2, 2], [2, 2, 2.0001], [2, 2, 2.0001]])
    cir[1] = np.arange(15, dtype=np.float32).reshape(5, 3)
    mask = repeat_mask(cir)
    assert mask.shape == (2, 5)
    assert mask[0].tolist() == [False, True, False, False, True]
    assert not mask[1].any()


def test_fill_repeats_interpolates_between_real_frames() -> None:
    x = np.array([[[0.0], [0.0], [0.0], [3.0], [5.0], [5.0]]], dtype=np.float32)
    mask = repeat_mask(x)
    filled = fill_repeats(x, mask)
    # Frames 1, 2 repeat frame 0 and lie between real frames 0 and 3.
    # The trailing repeat after the last real frame is held.
    np.testing.assert_allclose(filled[0, :, 0], [0.0, 1.0, 2.0, 3.0, 5.0, 5.0])
    assert filled.dtype == np.float32


def test_fill_repeats_without_repeats_is_identity() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(3, 20, 4)).astype(np.float32)
    np.testing.assert_array_equal(fill_repeats(x, repeat_mask(x)), x)


def test_fill_repeats_shape_mismatch() -> None:
    with pytest.raises(ValueError):
        fill_repeats(np.zeros((1, 4, 2), np.float32), np.zeros((1, 3), bool))


def test_remove_clutter_cancels_static_scene() -> None:
    static = np.tile(np.linspace(1, 2, 8, dtype=np.float32), (2, 100, 1))
    out = remove_clutter(static, window_frames=25)
    np.testing.assert_allclose(out, 0.0, atol=1e-6)


def test_remove_clutter_keeps_short_transient() -> None:
    x = np.zeros((1, 200, 1), dtype=np.float32)
    x[0, 100, 0] = 1.0
    out = remove_clutter(x, window_frames=51)
    assert out[0, 100, 0] == pytest.approx(1.0 - 1.0 / 51, rel=1e-5)
    assert out[0, 0, 0] == pytest.approx(0.0)


def test_remove_clutter_rejects_bad_window() -> None:
    with pytest.raises(ValueError):
        remove_clutter(np.zeros((1, 10, 1), np.float32), window_frames=0)


def _ema_reference(x: np.ndarray, tau_s: float, rate_hz: float) -> np.ndarray:
    """Official recurrence (abc2027.background): s_t = a s_{t-1} + (1-a) x_t."""
    alpha = np.exp(-1.0 / (rate_hz * tau_s))
    out = np.empty_like(x, dtype=np.float64)
    state = x[:, 0].astype(np.float64)
    for t in range(x.shape[1]):
        state = alpha * state + (1.0 - alpha) * x[:, t]
        out[:, t] = x[:, t] - state
    return out


def test_ema_background_matches_official_recurrence() -> None:
    x = np.random.default_rng(0).normal(5.0, 1.0, size=(3, 300, 4)).astype(np.float32)
    out = remove_background_ema(x, tau_s=0.5, rate_hz=50.0)
    assert out.dtype == np.float32 and out.shape == x.shape
    np.testing.assert_allclose(out, _ema_reference(x, 0.5, 50.0), atol=1e-5)


def test_ema_background_is_causal() -> None:
    x = np.random.default_rng(1).normal(size=(3, 200, 4)).astype(np.float32)
    changed = x.copy()
    changed[:, 150:] += 10.0
    a = remove_background_ema(x, tau_s=1.0, rate_hz=50.0)
    b = remove_background_ema(changed, tau_s=1.0, rate_hz=50.0)
    np.testing.assert_array_equal(a[:, :150], b[:, :150])


def test_ema_background_constant_input_is_zero() -> None:
    x = np.full((3, 100, 4), 7.0, dtype=np.float32)
    np.testing.assert_allclose(remove_background_ema(x, 3.0, 50.0), 0.0, atol=1e-5)


def test_ema_background_rejects_bad_tau() -> None:
    with pytest.raises(ValueError):
        remove_background_ema(np.zeros((3, 10, 4), np.float32), 0.0, 50.0)
