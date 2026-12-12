"""Tests for averaging saved probability curves of several runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from uwbfall.ensemble import Member, average_curves, expand_members
from uwbfall.postprocess import Curve

TIMES = np.arange(0.0, 2.0, 0.2)


def _curves(value: float, streams: tuple[str, ...] = ("a", "b")) -> dict[str, Curve]:
    return {sid: (TIMES.copy(), np.full(TIMES.size, value)) for sid in streams}


def test_average_is_the_weighted_mean_per_stream() -> None:
    out = average_curves([_curves(0.2), _curves(0.8)], [1.0, 3.0])
    assert set(out) == {"a", "b"}
    times, probs = out["a"]
    np.testing.assert_array_equal(times, TIMES)
    np.testing.assert_allclose(probs, 0.25 * 0.2 + 0.75 * 0.8)


def test_equal_weights_give_the_plain_mean() -> None:
    a = {"s": (TIMES, np.linspace(0.0, 1.0, TIMES.size))}
    b = {"s": (TIMES, np.linspace(1.0, 0.0, TIMES.size))}
    _t, probs = average_curves([a, b], [0.5, 0.5])["s"]
    np.testing.assert_allclose(probs, 0.5)


def test_mismatched_streams_are_rejected() -> None:
    with pytest.raises(ValueError, match="streams"):
        average_curves([_curves(0.2), _curves(0.8, ("a", "c"))], [1.0, 1.0])


def test_mismatched_time_grids_are_rejected() -> None:
    shifted = {sid: (t + 0.1, p) for sid, (t, p) in _curves(0.8).items()}
    with pytest.raises(ValueError, match="time grid"):
        average_curves([_curves(0.2), shifted], [1.0, 1.0])


@pytest.mark.parametrize("weights", [[1.0], [1.0, 0.0], [1.0, -1.0]])
def test_bad_weights_are_rejected(weights: list[float]) -> None:
    with pytest.raises(ValueError):
        average_curves([_curves(0.2), _curves(0.8)], weights)


def test_no_members_is_rejected() -> None:
    with pytest.raises(ValueError):
        average_curves([], [])


def test_same_seed_member_follows_the_run_seed() -> None:
    members = expand_members([{"run": "lstm", "seeds": "same", "weight": 0.5}], seed=2)
    assert members == [Member("lstm_s2", 0.5)]


def test_seed_list_splits_the_member_weight() -> None:
    members = expand_members(
        [
            {"run": "lstm", "seeds": [0, 1, 2], "weight": 0.6},
            {"run": "lgbm", "seeds": "same", "weight": 0.4},
        ],
        seed=0,
    )
    assert [m.run_dir for m in members] == ["lstm_s0", "lstm_s1", "lstm_s2", "lgbm_s0"]
    np.testing.assert_allclose([m.weight for m in members], [0.2, 0.2, 0.2, 0.4])


@pytest.mark.parametrize(
    "spec",
    [
        {"run": "lstm", "seeds": [], "weight": 1.0},
        {"run": "lstm", "seeds": "all", "weight": 1.0},
        {"run": "lstm", "seeds": "same", "weight": 0.0},
    ],
)
def test_bad_member_specs_are_rejected(spec: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        expand_members([spec], seed=0)


def test_ensemble_curves_are_loaded_and_averaged_from_run_folders(
    tmp_path: Path,
) -> None:
    from uwbfall.ensemble import load_ensemble_curves
    from uwbfall.experiment import save_curves

    save_curves(_curves(0.2), tmp_path / "lstm_s0" / "curves" / "fold_0.npz")
    save_curves(_curves(0.6), tmp_path / "lgbm_s0" / "curves" / "fold_0.npz")
    members = [Member("lstm_s0", 1.0), Member("lgbm_s0", 1.0)]
    out = load_ensemble_curves(tmp_path, members, "fold_0")
    np.testing.assert_allclose(out["b"][1], 0.4)


def test_missing_member_curves_name_the_file(tmp_path: Path) -> None:
    from uwbfall.ensemble import load_ensemble_curves

    with pytest.raises(FileNotFoundError, match="lstm_s0"):
        load_ensemble_curves(tmp_path, [Member("lstm_s0", 1.0)], "final")
