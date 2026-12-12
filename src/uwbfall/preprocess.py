"""Signal preprocessing: I/Q magnitude, repeated frames, clutter removal.

All arrays are ``(radar, time, bin)``. The 368 values of a frame are 184 I
followed by 184 Q values. About a quarter of the frames of each radar exactly
repeat the previous frame (dropped frames filled by the aligner), at a rate
that differs between source corpora, so repeated frames are handled explicitly.
"""

from __future__ import annotations

import logging

import numpy as np
import numpy.typing as npt
from scipy.ndimage import uniform_filter1d
from scipy.signal import lfilter

LOG = logging.getLogger(__name__)

FloatArray = npt.NDArray[np.float32]
BoolArray = npt.NDArray[np.bool_]


def iq_magnitude(cir: FloatArray) -> FloatArray:
    """Return ``|I + jQ|`` with I = first half and Q = second half of the bins.

    Raises:
        ValueError: if the number of bins is odd.
    """
    n_bins = cir.shape[-1]
    if n_bins % 2:
        raise ValueError(f"expected an even number of bins, got {n_bins}")
    half = n_bins // 2
    out: FloatArray = np.hypot(cir[..., :half], cir[..., half:]).astype(
        np.float32, copy=False
    )
    return out


def repeat_mask(x: FloatArray) -> BoolArray:
    """Mark frames that are exact copies of the previous frame of the same radar.

    The organisers filled the 50 Hz grid by nearest-frame lookup, so a missing
    radar frame appears as an exact repeat. Frame 0 is never a repeat.
    """
    mask = np.zeros(x.shape[:2], dtype=bool)
    mask[:, 1:] = np.all(x[:, 1:] == x[:, :-1], axis=-1)
    LOG.debug("repeat fraction per radar: %s", mask.mean(axis=1))
    return mask


def fill_repeats(x: FloatArray, mask: BoolArray) -> FloatArray:
    """Replace repeated frames by linear interpolation between real frames.

    Repeats after the last real frame keep its value (``np.interp`` holds the
    end points), so no values are extrapolated.

    Raises:
        ValueError: if ``mask`` does not match the first two axes of ``x``.
    """
    if mask.shape != x.shape[:2]:
        raise ValueError(f"mask shape {mask.shape} does not match {x.shape[:2]}")
    out = x.copy()
    frames = np.arange(x.shape[1])
    for radar in range(x.shape[0]):
        missing = mask[radar]
        if not missing.any():
            continue
        real = frames[~missing]
        if real.size == 0:
            LOG.warning("radar %d has no real frames; left unchanged", radar)
            continue
        # For each missing frame find the real frames on either side and blend
        # them linearly. Outside the real range both neighbours collapse to the
        # nearest real frame, which holds its value.
        targets = frames[missing]
        pos = np.searchsorted(real, targets)
        left = real[np.clip(pos - 1, 0, real.size - 1)]
        right = real[np.clip(pos, 0, real.size - 1)]
        span = (right - left).astype(np.float64)
        weight = np.divide(
            targets - left, span, out=np.zeros_like(span), where=span > 0
        )[:, None]
        blended = x[radar, left] * (1.0 - weight) + x[radar, right] * weight
        out[radar, missing] = blended.astype(np.float32)
    return out


def remove_clutter(x: FloatArray, window_frames: int) -> FloatArray:
    """Subtract a centred moving average along time, per radar and bin.

    Static reflectors (walls, furniture) cancel; motion shorter than the
    window remains. Edges use the nearest value (``mode="nearest"``).

    Raises:
        ValueError: if ``window_frames`` is smaller than 1.
    """
    if window_frames < 1:
        raise ValueError("window_frames must be >= 1")
    background = uniform_filter1d(
        x.astype(np.float64), size=window_frames, axis=1, mode="nearest"
    )
    out: FloatArray = (x - background).astype(np.float32)
    return out


def remove_background_ema(x: FloatArray, tau_s: float, rate_hz: float) -> FloatArray:
    """Subtract a causal exponential moving average along time, per radar and bin.

    Same recurrence as the organisers' ``abc2027.background.subtract_background``:
    ``s_0 = x_0``, ``s_t = a * s_{t-1} + (1 - a) * x_t`` with
    ``a = exp(-1 / (rate_hz * tau_s))``, output ``x - s``. Only past frames are
    used, unlike ``remove_clutter`` (centred window).

    Raises:
        ValueError: if ``tau_s`` is not positive.
    """
    if tau_s <= 0:
        raise ValueError("tau_s must be positive")
    alpha = float(np.exp(-1.0 / (rate_hz * tau_s)))
    x64 = x.astype(np.float64)
    # Start the filter in steady state for x_0 (as if x_0 had been held forever).
    initial = alpha * x64[:, :1, :]
    background, _state = lfilter([1.0 - alpha], [1.0, -alpha], x64, axis=1, zi=initial)
    out: FloatArray = (x64 - background).astype(np.float32)
    return out
