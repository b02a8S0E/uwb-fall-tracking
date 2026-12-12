"""Tests for nested post-processing tuning across CV folds."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from uwbfall.cv import FoldOutput, nested_postprocess
from uwbfall.io import FallEvent


def _fold(name: str, onsets: list[float], good: bool) -> FoldOutput:
    """One fold with a 60 s stream; the curve is high on falls if ``good``."""
    sid = f"{name}_00"
    times = np.arange(0.0, 60.0, 0.2)
    probs = np.full(times.size, 0.05)
    events = []
    for k, onset in enumerate(onsets):
        events.append(
            FallEvent(sid, f"{sid}_{k}", onset, onset + 2.0, "Chute01", False,
                      "normal", False, "p", 0.0, 2.0, "Dataset 1")
        )  # fmt: skip
        if good:
            probs[(times >= onset) & (times < onset + 2.0)] = 0.7
    return FoldOutput(name, {sid: (times, probs)}, events, {sid: 60.0})


def test_nested_tuning_uses_other_folds_only(raw_root: Path) -> None:
    if not (raw_root / "src" / "abc2027" / "evaluate.py").is_file():
        pytest.skip("official evaluator not found")
    folds = [_fold("a", [10.0, 30.0], True), _fold("b", [15.0, 40.0], True)]
    result = nested_postprocess(
        folds, {"t_high": [0.5, 0.9], "low_ratio": [1.0]}, hop_s=0.2, raw_root=raw_root
    )
    assert [f["fold"] for f in result["folds"]] == ["a", "b"]
    # Each fold is tuned on the other one, which prefers t_high = 0.5.
    assert all(f["params"]["t_high"] == 0.5 for f in result["folds"])
    assert result["pooled"]["f1_mean"] == pytest.approx(1.0)
    assert result["all_folds_params"]["t_high"] == 0.5


def test_nested_tuning_needs_two_folds(raw_root: Path) -> None:
    with pytest.raises(ValueError):
        nested_postprocess([_fold("a", [10.0], True)], {"t_high": [0.5]}, 0.2, raw_root)
