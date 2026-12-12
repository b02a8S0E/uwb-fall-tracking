"""Integration tests: official and fold stream sets expose the same interface."""

from __future__ import annotations

from pathlib import Path

import pytest

from uwbfall.datasets import fold_set, official_set
from uwbfall.folds import Fold, prepare_fold
from uwbfall.synth import build_pool


def test_official_val_set(raw_root: Path) -> None:
    val = official_set(raw_root, "val")
    assert val.name == "val"
    assert val.stream_ids == ["val_00", "val_01", "val_02", "val_03", "val_04"]
    assert len(val.events) == 119
    assert {e.stream_id for e in val.events} <= set(val.stream_ids)
    assert len(val.joins_s("val_04")) == len(val.composition_of("val_04")) - 1
    cir = val.load_cir("val_04")
    assert cir.shape == (3, 15570, 368)
    assert val.durations["val_04"] == pytest.approx(15570 / 50.0)


def test_unknown_stream_raises(raw_root: Path) -> None:
    with pytest.raises(KeyError):
        official_set(raw_root, "val").load_cir("train_00")


def test_fold_set_renders_plans(raw_root: Path, tmp_path: Path) -> None:
    pool = build_pool(raw_root, split="train")
    prepare_fold(pool, Fold(0, 5, 10), raw_root, tmp_path, seed=1)
    holdout = fold_set(tmp_path / "fold_0", "holdout", raw_root)
    assert holdout.name == "fold_0/holdout"
    sid = holdout.stream_ids[0]
    assert sid.startswith("fold0-holdout_")
    cir = holdout.load_cir(sid)
    assert cir.shape[1] / 50.0 == pytest.approx(holdout.durations[sid])
    assert all(e.stream_id in holdout.durations for e in holdout.events)
