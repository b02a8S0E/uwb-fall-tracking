"""Tests for saving and loading probability curves."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from uwbfall.experiment import load_curves, save_curves


def test_curves_round_trip(tmp_path: Path) -> None:
    curves = {
        "a_00": (np.arange(0.0, 2.0, 0.2), np.linspace(0.0, 1.0, 10)),
        "b_01": (np.arange(0.0, 1.0, 0.2), np.full(5, 0.3)),
    }
    path = tmp_path / "curves" / "fold_0.npz"
    save_curves(curves, path)
    loaded = load_curves(path)
    assert set(loaded) == set(curves)
    for sid, (times, probs) in curves.items():
        np.testing.assert_allclose(loaded[sid][0], times)
        np.testing.assert_allclose(loaded[sid][1], probs)


def test_load_curves_reports_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_curves(tmp_path / "missing.npz")
