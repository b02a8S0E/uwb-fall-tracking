"""Tests for Baseline A window features."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from uwbfall.baseline_a import feature_config
from uwbfall.features import FeatureConfig, base_signals, stream_features
from uwbfall.runs import load_config

CONFIGS = Path(__file__).resolve().parents[2] / "configs"

RATE = 50.0


def _moving_target(
    n_frames: int = 1000, start: int = 400, stop: int = 600
) -> np.ndarray:
    """Static clutter on all radars; radar 0 sees a reflector moving outward."""
    rng = np.random.default_rng(0)
    cir = np.zeros((3, n_frames, 368), dtype=np.float32)
    cir[:, :, :184] = rng.uniform(0.5, 1.0, size=(3, 1, 184)).astype(np.float32)
    for t in range(start, stop):
        b = 20 + (t - start) // 4  # moves from bin 20 to bin 70
        cir[0, t, b] += 5.0
        cir[0, t, 184 + b] += 5.0
    return cir


def test_base_signals_shapes_and_static_scene() -> None:
    cir = _moving_target()
    config = FeatureConfig(clutter_s=1.0)
    signals = base_signals(cir, config)
    assert set(signals) == {"energy", "centroid", "spread", "diff"}
    for value in signals.values():
        assert value.shape == (3, 1000)
        assert np.all(np.isfinite(value))
    energy = signals["energy"]
    # Radars 1 and 2 only see static clutter -> no motion energy.
    assert np.allclose(energy[1:], 0.0, atol=1e-8)
    # Radar 0 has motion energy while the target moves, far more than before.
    assert energy[0, 450:550].mean() > 100 * energy[0, :300].mean() + 1e-9


def test_centroid_follows_target() -> None:
    signals = base_signals(_moving_target(), FeatureConfig(clutter_s=1.0))
    centroid = signals["centroid"][0]
    assert centroid[430] < centroid[570]
    assert 20 <= centroid[500] <= 70


def test_repeated_frames_do_not_create_zero_diffs() -> None:
    cir = _moving_target()
    cir[0, 501] = cir[0, 500]  # a dropped radar frame
    filled = base_signals(cir, FeatureConfig(clutter_s=1.0, fill_repeats=True))
    raw = base_signals(cir, FeatureConfig(clutter_s=1.0, fill_repeats=False))
    assert raw["diff"][0, 501] == 0.0
    assert filled["diff"][0, 501] > 0.0


def test_stream_features_grid_names_and_labels() -> None:
    cir = _moving_target()
    config = FeatureConfig(clutter_s=1.0, windows_s=(1.0, 2.0), hop_s=0.2)
    table = stream_features(cir, config)
    # One row per hop over the whole stream: 1000 frames / 10 = 100 rows.
    assert table.times_s.shape == (100,)
    assert table.times_s[0] == pytest.approx(0.0)
    assert table.times_s[1] == pytest.approx(0.2)
    assert table.X.shape == (100, len(table.names))
    assert len(set(table.names)) == len(table.names)
    assert any(name.startswith("w1.0_r0_") for name in table.names)
    assert any(name.startswith("w2.0_all_") for name in table.names)
    assert np.all(np.isfinite(table.X))


def test_window_energy_peaks_during_motion() -> None:
    table = stream_features(
        _moving_target(), FeatureConfig(clutter_s=1.0, windows_s=(1.0,))
    )
    col = table.names.index("w1.0_r0_log_energy_mean")
    t_peak = table.times_s[int(np.argmax(table.X[:, col]))]
    assert 8.0 <= t_peak <= 12.0


def test_velocity_is_positive_for_outward_motion() -> None:
    table = stream_features(
        _moving_target(), FeatureConfig(clutter_s=1.0, windows_s=(1.0,))
    )
    col = table.names.index("w1.0_r0_centroid_velocity")
    row = int(np.argmin(np.abs(table.times_s - 10.0)))
    assert table.X[row, col] > 0.0


def test_feature_config_rejects_bad_hop() -> None:
    with pytest.raises(ValueError):
        FeatureConfig(hop_s=0.03)  # not a whole number of 50 Hz frames


def test_default_background_is_centred() -> None:
    assert FeatureConfig().background == "centred"


def test_causal_background_changes_signals_but_not_shapes() -> None:
    cir = _moving_target()
    centred = base_signals(cir, FeatureConfig(clutter_s=1.0))
    causal = base_signals(cir, FeatureConfig(clutter_s=1.0, background="causal"))
    assert centred["energy"].shape == causal["energy"].shape
    assert not np.allclose(centred["energy"], causal["energy"])
    # Causal: nothing moves before frame 400, so no energy appears there.
    # (Repeat filling is off: the static fixture repeats exactly, and filling
    # would interpolate towards the first moving frame.)
    unfilled = base_signals(
        cir, FeatureConfig(clutter_s=1.0, background="causal", fill_repeats=False)
    )
    assert unfilled["energy"][0, 100:399].max() < 1e-6


def test_feature_config_rejects_unknown_background() -> None:
    with pytest.raises(ValueError):
        FeatureConfig(background="static")


# --- Context features: before/after windows and shifted copies ---------------

CTX_PER_RADAR = 9  # see uwbfall.features._context_block
CTX_CROSS = 7


def _row(table_times: np.ndarray, t: float) -> int:
    return int(np.argmin(np.abs(table_times - t)))


def test_context_is_off_by_default() -> None:
    table = stream_features(
        _moving_target(), FeatureConfig(clutter_s=1.0, windows_s=(1.0,))
    )
    assert not any(n.startswith(("ctx", "s+", "s-")) for n in table.names)


def test_context_names_and_count() -> None:
    config = FeatureConfig(clutter_s=1.0, windows_s=(1.0,), context_s=(1.0, 2.0))
    table = stream_features(_moving_target(), config)
    ctx = [n for n in table.names if n.startswith("ctx")]
    assert len(ctx) == 2 * (3 * CTX_PER_RADAR + CTX_CROSS)
    assert "ctx1.0_r0_log_energy_before" in ctx
    assert "ctx2.0_all_log_diff_max_after" in ctx
    assert len(set(table.names)) == len(table.names)
    assert np.all(np.isfinite(table.X))


def test_context_sees_burst_then_stillness() -> None:
    # Radar 0 moves from 8 s to 12 s and is still afterwards.
    config = FeatureConfig(clutter_s=1.0, windows_s=(1.0,), context_s=(2.0,))
    table = stream_features(_moving_target(), config)
    ratio = table.X[:, table.names.index("ctx2.0_r0_energy_ratio")]
    still = table.X[:, table.names.index("ctx2.0_r0_log_diff_max_after")]
    assert ratio[_row(table.times_s, 7.0)] > 2.0  # motion starts after
    assert ratio[_row(table.times_s, 13.0)] < -2.0  # motion stopped
    assert still[_row(table.times_s, 13.0)] < still[_row(table.times_s, 10.0)] - 2.0


def test_context_centroid_shift_follows_outward_motion() -> None:
    config = FeatureConfig(clutter_s=1.0, windows_s=(1.0,), context_s=(1.0,))
    table = stream_features(_moving_target(), config)
    shift = table.X[:, table.names.index("ctx1.0_r0_centroid_shift")]
    assert shift[_row(table.times_s, 10.0)] > 0.0


def test_shifted_copies_equal_the_centred_features_later() -> None:
    config = FeatureConfig(clutter_s=1.0, windows_s=(1.0,), shifts_s=(-2.0, 2.0))
    table = stream_features(_moving_target(), config)
    base = table.X[:, table.names.index("w1.0_r0_log_energy_mean")]
    later = table.X[:, table.names.index("s+2.0_w1.0_r0_log_energy_mean")]
    earlier = table.X[:, table.names.index("s-2.0_w1.0_r0_log_energy_mean")]
    k = 10  # 2 s at a 0.2 s hop
    np.testing.assert_array_equal(later[:-k], base[k:])
    np.testing.assert_array_equal(earlier[k:], base[:-k])
    # Past the stream end the shift is clipped to the last frame.
    assert np.all(np.isfinite(later[-k:]))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"context_s": (0.0,)},
        {"context_s": (0.03,)},
        {"shifts_s": (0.0,)},
        {"shifts_s": (0.03,)},
    ],
)
def test_feature_config_rejects_bad_context(kwargs: dict[str, tuple[float]]) -> None:
    with pytest.raises(ValueError):
        FeatureConfig(**kwargs)  # type: ignore[arg-type]


def test_feature_config_from_run_config_parses_lists() -> None:
    from uwbfall.baseline_a import feature_config

    config = feature_config(
        {"features": {"context_s": [2, 4], "shifts_s": [-2, 2], "clutter_s": 10.0}}
    )
    assert config.context_s == (2.0, 4.0)
    assert config.shifts_s == (-2.0, 2.0)


# --- Motion-only context: robust to segment joins ----------------------------

MCTX_PER_RADAR = 5  # see uwbfall.features._motion_context_block
MCTX_CROSS = 5


def _still_scene(n_frames: int = 1000, join: int | None = None) -> np.ndarray:
    """Static clutter with small per-frame noise (no exact repeats).

    With ``join``, the static scene changes abruptly at that frame, like a
    segment join (scene change) with nobody moving.
    """
    rng = np.random.default_rng(1)
    cir = np.zeros((3, n_frames, 368), dtype=np.float32)
    scene_a = rng.uniform(0.5, 1.0, size=(3, 1, 184)).astype(np.float32)
    cir[:, :, :184] = scene_a
    if join is not None:
        cir[:, join:, :184] = rng.uniform(0.5, 1.0, size=(3, 1, 184))
    cir += rng.normal(0.0, 1e-3, size=cir.shape).astype(np.float32)
    return cir


def test_motion_context_names_and_count() -> None:
    config = FeatureConfig(clutter_s=1.0, windows_s=(1.0,), motion_context_s=(1.0,))
    table = stream_features(_moving_target(), config)
    mctx = [n for n in table.names if n.startswith("mctx")]
    assert len(mctx) == 3 * MCTX_PER_RADAR + MCTX_CROSS
    assert "mctx1.0_r0_log_diff_med_before" in mctx
    assert "mctx1.0_all_log_diff_p75_after" in mctx
    assert np.all(np.isfinite(table.X))


def test_motion_context_sees_burst_then_stillness() -> None:
    # Radar 0 moves from 8 s to 12 s and is still afterwards.
    config = FeatureConfig(clutter_s=1.0, windows_s=(1.0,), motion_context_s=(2.0,))
    table = stream_features(_moving_target(), config)
    ratio = table.X[:, table.names.index("mctx2.0_r0_diff_med_ratio")]
    assert ratio[_row(table.times_s, 7.5)] > 2.0
    assert ratio[_row(table.times_s, 12.5)] < -2.0


def test_motion_context_ignores_a_scene_change_but_energy_does_not() -> None:
    # A join 2 s before t = 12 s: residual energy before t jumps, motion does not.
    config = FeatureConfig(
        clutter_s=10.0, windows_s=(1.0,), context_s=(4.0,), motion_context_s=(4.0,)
    )
    plain = stream_features(_still_scene(), config)
    joined = stream_features(_still_scene(join=500), config)
    row = _row(plain.times_s, 12.0)

    def at(table: object, name: str) -> float:
        return float(table.X[row, table.names.index(name)])  # type: ignore[attr-defined]

    energy = "ctx4.0_all_log_energy_before"
    assert at(joined, energy) > at(plain, energy) + 2.0
    for name in ("mctx4.0_all_log_diff_med_before", "mctx4.0_all_log_diff_p75_before"):
        assert abs(at(joined, name) - at(plain, name)) < 0.5


def test_feature_config_rejects_bad_motion_context() -> None:
    with pytest.raises(ValueError):
        FeatureConfig(motion_context_s=(0.03,))


# --- Repeated-frame pattern (the aligner's dropped-frame fill) ----------------


def test_repeat_pattern_is_off_by_default() -> None:
    table = stream_features(_still_scene(), FeatureConfig(windows_s=(1.0,)))
    assert not any(n.startswith("rep") for n in table.names)


def test_repeat_pattern_names_fraction_and_runs() -> None:
    cir = _still_scene()
    for t in range(501, 1000, 2):  # radar 0: every other frame repeats from 10 s
        cir[0, t] = cir[0, t - 1]
    cir[1, 301:331] = cir[1, 300]  # radar 1: one run of 30 repeats at 6 s
    config = FeatureConfig(windows_s=(1.0,), repeat_windows_s=(2.0,))
    table = stream_features(cir, config)
    rep = [n for n in table.names if n.startswith("rep")]
    assert len(rep) == 3 * 2 + 1
    fraction = table.X[:, table.names.index("rep2.0_r0_fraction")]
    assert fraction[_row(table.times_s, 5.0)] == pytest.approx(0.0)
    assert fraction[_row(table.times_s, 15.0)] == pytest.approx(0.5, abs=0.02)
    run = table.X[:, table.names.index("rep2.0_r1_max_run")]
    assert run[_row(table.times_s, 6.4)] == 30
    assert run[_row(table.times_s, 15.0)] == 0
    mean = table.X[:, table.names.index("rep2.0_all_fraction")]
    assert mean[_row(table.times_s, 15.0)] == pytest.approx(0.5 / 3, abs=0.01)


def test_repeat_pattern_leaves_motion_features_unchanged() -> None:
    cir = _moving_target()
    plain = stream_features(cir, FeatureConfig(clutter_s=1.0, windows_s=(1.0,)))
    with_rep = stream_features(
        cir, FeatureConfig(clutter_s=1.0, windows_s=(1.0,), repeat_windows_s=(2.0,))
    )
    np.testing.assert_array_equal(with_rep.X[:, : plain.X.shape[1]], plain.X)


def test_feature_config_rejects_bad_repeat_window() -> None:
    with pytest.raises(ValueError):
        FeatureConfig(repeat_windows_s=(0.03,))


def test_repeat_only_table_has_only_repeat_columns() -> None:
    # The repeat-rate-only detector (configs/abl_repeat_only_a.yaml): no window
    # or motion-context features, 7 repeat columns per window.
    config = FeatureConfig(
        windows_s=(), motion_context_s=(), repeat_windows_s=(2.0, 4.0, 8.0, 16.0)
    )
    table = stream_features(_still_scene(n_frames=1500), config)
    assert len(table.names) == 28
    assert all(n.startswith("rep") for n in table.names)
    assert table.X.shape == (len(table.times_s), 28)


def test_submitted_feature_set_is_unchanged() -> None:
    # The submitted LightGBM run keeps its 153 columns; the repeat block is off.
    config = feature_config(load_config(CONFIGS / "mctx_c10_a.yaml"))
    table = stream_features(_still_scene(n_frames=1500), config)
    assert len(table.names) == 153
    assert not any(n.startswith("rep") for n in table.names)
