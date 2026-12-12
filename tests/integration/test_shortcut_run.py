"""Integration test: the shortcut runner end to end on the validation streams."""

from __future__ import annotations

from pathlib import Path

import pytest

from uwbfall.datasets import official_set
from uwbfall.shortcut import ShortcutConfig, run_shortcut


@pytest.mark.parametrize("variant", ["oracle", "scene"])
def test_run_shortcut_val_on_val(raw_root: Path, variant: str) -> None:
    val = official_set(raw_root, "val")
    result = run_shortcut(val, val, variant, ShortcutConfig(), raw_root)
    assert set(result["params"]) == {"offset_s", "duration_s", "threshold"}
    assert 0.0 <= result["test"]["ranking_score"]["f1_mean"] <= 1.0
    # Tuned and scored on the same streams -> identical numbers.
    assert result["train_f1_mean"] == pytest.approx(
        result["test"]["ranking_score"]["f1_mean"]
    )
    assert all(p.stream_id in val.durations for p in result["predictions"])


def test_run_shortcut_rejects_unknown_variant(raw_root: Path) -> None:
    val = official_set(raw_root, "val")
    with pytest.raises(ValueError):
        run_shortcut(val, val, "magic", ShortcutConfig(), raw_root)
