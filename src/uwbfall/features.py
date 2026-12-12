"""Window features (153 per 0.2 s step in the submitted configuration).

Pipeline per stream:

1. ``|I + jQ|`` of the 184 range bins per radar (``preprocess.iq_magnitude``).
2. Repeated frames (dropped radar frames) are interpolated in time.
3. Background removal: subtract a centred moving average along time with
   window ``clutter_s`` (10 s in the submission), or optionally a causal
   exponential moving average.
4. Per radar and frame, four base signals:
   ``energy`` (sum of squared residual over bins), ``centroid`` (energy-
   weighted mean range bin), ``spread`` (energy-weighted std of the bin) and
   ``diff`` (squared frame-to-frame change of the magnitude).
5. Windows of several lengths (``windows_s``) centred on a regular hop grid
   summarise the base signals per radar plus cross-radar aggregates.
6. Optional before/after context (``context_s``) and shifted copies of the
   step-5 features (``shifts_s``); off by default and not used by the
   submitted models.
7. Motion context (``motion_context_s``): the median and 75th percentile of
   the frame change in the windows before and from each centre, per radar and
   summed over radars. A fall is a burst of motion followed by stillness,
   which these before/after quantiles capture.
8. Optional repeated-frame pattern (``repeat_windows_s``; off in the
   submitted models, used only by the repeat-rate detector of the ablations):
   per radar and centred window, the share of frames that exactly repeat the
   previous one and the longest run of repeats, plus the share averaged over
   radars. The aligner filled dropped frames by copying, at a rate that
   depends on the source corpus (falls about 24 %, activities 27 %, other
   28 %), so this is a recording-artifact cue, used only to measure how
   strong that cue is. Steps 2-7 still use the interpolated frames.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from numpy.lib.stride_tricks import sliding_window_view

from uwbfall.preprocess import (
    fill_repeats,
    iq_magnitude,
    remove_background_ema,
    remove_clutter,
    repeat_mask,
)

LOG = logging.getLogger(__name__)

EPS = 1e-12
# centred: moving average over ``clutter_s`` (uses 0.5 * clutter_s of future);
# causal: exponential moving average with time constant ``clutter_s``.
BACKGROUNDS = ("centred", "causal")
FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class FeatureConfig:
    """Feature settings (seconds). Hop and windows must be whole frames."""

    rate_hz: float = 50.0
    clutter_s: float = 3.0
    windows_s: tuple[float, ...] = (1.0, 2.0, 4.0)
    hop_s: float = 0.2
    fill_repeats: bool = True
    background: str = "centred"
    # Before/after window lengths (step 6); empty = no context features.
    context_s: tuple[float, ...] = ()
    # Time offsets of the shifted window features (step 6); empty = none.
    shifts_s: tuple[float, ...] = ()
    # Motion context window lengths (step 7); empty = none.
    motion_context_s: tuple[float, ...] = ()
    # Window lengths of the repeated-frame pattern (step 8); empty = none.
    repeat_windows_s: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.background not in BACKGROUNDS:
            raise ValueError(f"background must be one of {BACKGROUNDS}")
        for value in (
            self.hop_s,
            *self.windows_s,
            *self.context_s,
            *self.motion_context_s,
            *self.repeat_windows_s,
        ):
            frames = value * self.rate_hz
            if frames < 1 or abs(frames - round(frames)) > 1e-9:
                raise ValueError(f"{value} s is not a whole number of frames")
        for value in self.shifts_s:
            frames = abs(value) * self.rate_hz
            if frames < 1 or abs(frames - round(frames)) > 1e-9:
                raise ValueError(f"shift {value} s is not a non-zero whole frame")

    def frames(self, seconds: float) -> int:
        """Convert seconds to a whole number of frames."""
        return int(round(seconds * self.rate_hz))


@dataclass
class FeatureTable:
    """Feature rows of one stream at regularly spaced centre times."""

    times_s: FloatArray
    X: npt.NDArray[np.float32]
    names: list[str]


def base_signals(
    cir: npt.NDArray[np.float32], config: FeatureConfig
) -> dict[str, FloatArray]:
    """Per-radar, per-frame motion signals, each of shape ``(radars, T)``."""
    mag = iq_magnitude(cir)
    if config.fill_repeats:
        mag = fill_repeats(mag, repeat_mask(cir))
    if config.background == "causal":
        clean = remove_background_ema(mag, config.clutter_s, config.rate_hz)
    else:
        clean = remove_clutter(mag, config.frames(config.clutter_s))
    residual = clean.astype(np.float64)
    power = residual**2
    energy = power.sum(axis=2)
    bins = np.arange(mag.shape[2], dtype=np.float64)
    centroid = (power * bins).sum(axis=2) / (energy + EPS)
    spread = np.sqrt(
        (power * (bins[None, None, :] - centroid[..., None]) ** 2).sum(axis=2)
        / (energy + EPS)
    )
    diff = np.zeros_like(energy)
    step = np.diff(mag.astype(np.float64), axis=1)
    diff[:, 1:] = (step**2).sum(axis=2)
    return {"energy": energy, "centroid": centroid, "spread": spread, "diff": diff}


def _windows(
    signal: FloatArray, width: int, centres: npt.NDArray[np.int64]
) -> FloatArray:
    """Views ``(radars, n_centres, width)`` of windows ``[c - width//2, ...)``.

    The signal is edge-padded so every centre has a full window.
    """
    half = width // 2
    padded = np.pad(signal, ((0, 0), (half, width - half)), mode="edge")
    view = sliding_window_view(padded, width, axis=1)
    windows: FloatArray = view[:, centres]
    return windows


def _wmean(x: FloatArray, w: FloatArray) -> FloatArray:
    """Weighted mean over the last axis."""
    out: FloatArray = (x * w).sum(axis=-1) / (w.sum(axis=-1) + EPS)
    return out


def _window_block(
    signals: dict[str, FloatArray],
    width: int,
    centres: npt.NDArray[np.int64],
    rate_hz: float,
) -> tuple[list[FloatArray], list[str]]:
    """Features of one window length: per radar, then cross-radar."""
    energy = _windows(signals["energy"], width, centres)
    centroid = _windows(signals["centroid"], width, centres)
    spread = _windows(signals["spread"], width, centres)
    diff = _windows(signals["diff"], width, centres)
    log_energy = np.log(energy + EPS)
    half, quarter = width // 2, max(1, width // 4)
    duration_s = max(width - quarter, 1) / rate_hz

    columns: list[FloatArray] = []
    names: list[str] = []
    per_radar = {
        "log_energy_mean": np.log(energy.mean(axis=-1) + EPS),
        "log_energy_max": np.log(energy.max(axis=-1) + EPS),
        "log_energy_std": log_energy.std(axis=-1),
        "energy_change": np.log(energy[..., half:].mean(axis=-1) + EPS)
        - np.log(energy[..., :half].mean(axis=-1) + EPS),
        "centroid_mean": _wmean(centroid, energy),
        # Energy-weighted centroid of the last vs first quarter, in bins/s.
        "centroid_velocity": (
            _wmean(centroid[..., -quarter:], energy[..., -quarter:])
            - _wmean(centroid[..., :quarter], energy[..., :quarter])
        )
        / duration_s,
        "spread_mean": _wmean(spread, energy),
        "log_diff_mean": np.log(diff.mean(axis=-1) + EPS),
        "log_diff_max": np.log(diff.max(axis=-1) + EPS),
    }
    for radar in range(energy.shape[0]):
        for key, value in per_radar.items():
            columns.append(value[radar])
            names.append(f"r{radar}_{key}")

    total = energy.sum(axis=0)
    radar_means = energy.mean(axis=-1)
    cross = {
        "log_energy_mean": np.log(total.mean(axis=-1) + EPS),
        "log_energy_max": np.log(total.max(axis=-1) + EPS),
        "energy_share_max": radar_means.max(axis=0) / (radar_means.sum(axis=0) + EPS),
        "log_diff_mean": np.log(diff.sum(axis=0).mean(axis=-1) + EPS),
    }
    for key, value in cross.items():
        columns.append(value)
        names.append(f"all_{key}")
    return columns, names


def _side_windows(
    signal: FloatArray, width: int, centres: npt.NDArray[np.int64]
) -> tuple[FloatArray, FloatArray]:
    """Views ``(radars, n_centres, width)`` of ``[c - width, c)``, ``[c, c + width)``.

    The signal is edge-padded by ``width`` on both sides, so every centre has
    two full windows.
    """
    padded = np.pad(signal, ((0, 0), (width, width)), mode="edge")
    view = sliding_window_view(padded, width, axis=1)
    # Padded index p is original index p - width.
    before: FloatArray = view[:, centres]
    after: FloatArray = view[:, centres + width]
    return before, after


def _context_block(
    signals: dict[str, FloatArray],
    width: int,
    centres: npt.NDArray[np.int64],
) -> tuple[list[FloatArray], list[str]]:
    """Before/after features of one context length: per radar, then cross-radar.

    Per radar: mean energy and mean frame change before and after the centre
    (log), their after-minus-before ratios (log), the largest frame change on
    each side (stillness: small after a fall) and the shift of the
    energy-weighted range centroid (the body ends up at a new range).
    Cross-radar: the same level and ratio features of the summed signals.
    """
    energy_b, energy_a = _side_windows(signals["energy"], width, centres)
    diff_b, diff_a = _side_windows(signals["diff"], width, centres)
    cent_b, cent_a = _side_windows(signals["centroid"], width, centres)
    log_e_b = np.log(energy_b.mean(axis=-1) + EPS)
    log_e_a = np.log(energy_a.mean(axis=-1) + EPS)
    log_d_b = np.log(diff_b.mean(axis=-1) + EPS)
    log_d_a = np.log(diff_a.mean(axis=-1) + EPS)
    per_radar = {
        "log_energy_before": log_e_b,
        "log_energy_after": log_e_a,
        "energy_ratio": log_e_a - log_e_b,
        "log_diff_before": log_d_b,
        "log_diff_after": log_d_a,
        "diff_ratio": log_d_a - log_d_b,
        "log_diff_max_before": np.log(diff_b.max(axis=-1) + EPS),
        "log_diff_max_after": np.log(diff_a.max(axis=-1) + EPS),
        "centroid_shift": _wmean(cent_a, energy_a) - _wmean(cent_b, energy_b),
    }
    columns: list[FloatArray] = []
    names: list[str] = []
    for radar in range(energy_b.shape[0]):
        for key, value in per_radar.items():
            columns.append(value[radar])
            names.append(f"r{radar}_{key}")

    total_b, total_a = _side_windows(
        signals["energy"].sum(axis=0, keepdims=True), width, centres
    )
    tdiff_b, tdiff_a = _side_windows(
        signals["diff"].sum(axis=0, keepdims=True), width, centres
    )
    t_e_b = np.log(total_b[0].mean(axis=-1) + EPS)
    t_e_a = np.log(total_a[0].mean(axis=-1) + EPS)
    t_d_b = np.log(tdiff_b[0].mean(axis=-1) + EPS)
    t_d_a = np.log(tdiff_a[0].mean(axis=-1) + EPS)
    cross = {
        "log_energy_before": t_e_b,
        "log_energy_after": t_e_a,
        "energy_ratio": t_e_a - t_e_b,
        "log_diff_before": t_d_b,
        "log_diff_after": t_d_a,
        "diff_ratio": t_d_a - t_d_b,
        "log_diff_max_after": np.log(tdiff_a[0].max(axis=-1) + EPS),
    }
    for key, value in cross.items():
        columns.append(value)
        names.append(f"all_{key}")
    return columns, names


def _motion_context_block(
    signals: dict[str, FloatArray],
    width: int,
    centres: npt.NDArray[np.int64],
) -> tuple[list[FloatArray], list[str]]:
    """Motion context features of one context length.

    Per radar and for the frame change summed over radars: the log median and
    log 75th percentile of the frame change before and from the centre, and the
    after-minus-before ratio of the medians. A 0.2 s crossfade is 10 frames, so
    it cannot move these quantiles in windows of 1 s or more.
    """
    signal = signals["diff"]
    stacked = np.concatenate([signal, signal.sum(axis=0, keepdims=True)])
    diff_b, diff_a = _side_windows(stacked, width, centres)
    med_b, p75_b = np.log(np.percentile(diff_b, [50, 75], axis=-1) + EPS)
    med_a, p75_a = np.log(np.percentile(diff_a, [50, 75], axis=-1) + EPS)
    features = {
        "log_diff_med_before": med_b,
        "log_diff_med_after": med_a,
        "diff_med_ratio": med_a - med_b,
        "log_diff_p75_before": p75_b,
        "log_diff_p75_after": p75_a,
    }
    columns: list[FloatArray] = []
    names: list[str] = []
    # Rows 0..R-1 are the radars, the last row is their sum.
    for row in range(stacked.shape[0]):
        label = "all" if row == stacked.shape[0] - 1 else f"r{row}"
        for key, value in features.items():
            columns.append(value[row])
            names.append(f"{label}_{key}")
    return columns, names


def _repeat_runs(repeats: npt.NDArray[np.bool_]) -> FloatArray:
    """Length of the run of repeats ending at each frame (0 for a real frame).

    ``repeats`` is ``(radars, T)``. Frame ``t`` lies ``t - last`` frames after
    the last real frame ``last <= t``.
    """
    index = np.arange(repeats.shape[1])
    # Index of the last real frame at or before each frame: real frames carry
    # their own index, repeats carry 0, and a running maximum propagates it.
    last_real = np.maximum.accumulate(np.where(repeats, 0, index[None, :]), axis=1)
    runs: FloatArray = (index[None, :] - last_real).astype(np.float64)
    return runs


def _repeat_block(
    repeats: npt.NDArray[np.bool_],
    runs: FloatArray,
    width: int,
    centres: npt.NDArray[np.int64],
) -> tuple[list[FloatArray], list[str]]:
    """Repeated-frame share and longest run per radar, plus the radar mean."""
    fraction = _windows(repeats.astype(np.float64), width, centres).mean(axis=-1)
    longest = _windows(runs, width, centres).max(axis=-1)
    columns: list[FloatArray] = []
    names: list[str] = []
    for radar in range(repeats.shape[0]):
        columns.extend([fraction[radar], longest[radar]])
        names.extend([f"r{radar}_fraction", f"r{radar}_max_run"])
    columns.append(fraction.mean(axis=0))
    names.append("all_fraction")
    return columns, names


def stream_features(
    cir: npt.NDArray[np.float32], config: FeatureConfig
) -> FeatureTable:
    """Feature table of one stream, one row every ``hop_s`` from t = 0."""
    signals = base_signals(cir, config)
    n_frames = cir.shape[1]
    centres = np.arange(0, n_frames, config.frames(config.hop_s), dtype=np.int64)
    columns: list[FloatArray] = []
    names: list[str] = []
    for window_s in config.windows_s:
        block, block_names = _window_block(
            signals, config.frames(window_s), centres, config.rate_hz
        )
        columns.extend(block)
        names.extend(f"w{window_s:.1f}_{name}" for name in block_names)
    for context_s in config.context_s:
        block, block_names = _context_block(signals, config.frames(context_s), centres)
        columns.extend(block)
        names.extend(f"ctx{context_s:.1f}_{name}" for name in block_names)
    for context_s in config.motion_context_s:
        block, block_names = _motion_context_block(
            signals, config.frames(context_s), centres
        )
        columns.extend(block)
        names.extend(f"mctx{context_s:.1f}_{name}" for name in block_names)
    if config.repeat_windows_s:
        # After the motion context and before the shifts, so the columns of
        # every config without repeat windows keep their order.
        repeats = repeat_mask(cir)
        runs = _repeat_runs(repeats)
        LOG.debug("repeat fraction per radar: %s", repeats.mean(axis=1))
        for window_s in config.repeat_windows_s:
            block, block_names = _repeat_block(
                repeats, runs, config.frames(window_s), centres
            )
            columns.extend(block)
            names.extend(f"rep{window_s:.1f}_{name}" for name in block_names)
    for shift_s in config.shifts_s:
        # Same window features, read at centre + shift (clipped to the stream).
        shifted = np.clip(centres + config.frames(shift_s), 0, n_frames - 1)
        for window_s in config.windows_s:
            block, block_names = _window_block(
                signals, config.frames(window_s), shifted, config.rate_hz
            )
            columns.extend(block)
            names.extend(
                f"s{shift_s:+.1f}_w{window_s:.1f}_{name}" for name in block_names
            )
    X = np.stack(columns, axis=1).astype(np.float32)
    LOG.debug("features: %d rows x %d columns", X.shape[0], X.shape[1])
    return FeatureTable(times_s=centres / config.rate_hz, X=X, names=names)
