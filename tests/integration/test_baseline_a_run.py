"""Smoke test: the Baseline A experiment runner end to end on small subsets."""

from __future__ import annotations

import json
from pathlib import Path

from uwbfall.baseline_a import run_baseline_a
from uwbfall.datasets import official_set

CONFIG = {
    "features": {"windows_s": [1.0, 2.0], "clutter_s": 3.0, "hop_s": 0.2},
    "lgbm": {"n_estimators": 20, "num_leaves": 15},
    "class_weight": "balanced",
    "seed": 0,
    "postprocess_grid": {
        "t_high": [0.5, 0.8],
        "low_ratio": [1.0],
        "min_duration_s": [0.4],
    },
}


def test_run_baseline_a_writes_metrics(raw_root: Path, tmp_path: Path) -> None:
    val = official_set(raw_root, "val")
    train = val.subset(["val_00", "val_01"])
    folds = [
        ("A", train, val.subset(["val_02"])),
        ("B", train, val.subset(["val_03"])),
    ]
    metrics = run_baseline_a(
        folds,
        (val.subset(["val_00"]), val.subset(["val_04"])),
        CONFIG,
        tmp_path,
        raw_root,
    )
    assert [f["fold"] for f in metrics["cv"]["folds"]] == ["A", "B"]
    assert 0.0 <= metrics["cv"]["pooled"]["f1_mean"] <= 1.0
    assert 0.0 <= metrics["final"]["test"]["f1_mean"] <= 1.0
    assert (tmp_path / "curves" / "A.npz").is_file()
    assert (tmp_path / "cv_predictions.csv").is_file()
    assert (tmp_path / "final_predictions.csv").is_file()
    importance = json.loads((tmp_path / "feature_importance.json").read_text())
    assert len(importance["A"]) == 20


def test_run_baseline_a_cv_only(raw_root: Path, tmp_path: Path) -> None:
    val = official_set(raw_root, "val")
    train = val.subset(["val_00", "val_01"])
    folds = [
        ("A", train, val.subset(["val_02"])),
        ("B", train, val.subset(["val_03"])),
    ]
    metrics = run_baseline_a(folds, None, CONFIG, tmp_path, raw_root)
    assert metrics["final"] is None
    assert not (tmp_path / "final_predictions.csv").exists()
    assert 0.0 <= metrics["cv"]["pooled"]["f1_mean"] <= 1.0
