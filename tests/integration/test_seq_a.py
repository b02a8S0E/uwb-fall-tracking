"""Integration test for the feature LSTM on real val streams (CPU, tiny model)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from uwbfall.datasets import official_set
from uwbfall.seq_a import run_seq_a

CONFIG = {
    "seed": 0,
    "features": {"clutter_s": 10.0, "windows_s": [1.0, 2.0], "hop_s": 0.2,
                 "motion_context_s": [2.0]},
    "net": {"proj_dim": 8, "hidden": 8, "layers": 1, "dropout": 0.0},
    "train": {"crop_s": 20.0, "crops_per_epoch": 8, "pos_fraction": 0.0,
              "batch_size": 4, "max_epochs": 3, "patience": 1, "stop_streams": 1,
              "lr": 1e-3, "weight_decay": 0.0, "loss": "balanced_bce",
              "val_chunk_s": 30.0},
    "trainer": {"accelerator": "cpu", "precision": "32-true"},
    "inference": {"chunk_s": 60.0, "context_s": 10.0},
    "postprocess_grid": {"t_high": [0.5], "low_ratio": [1.0], "min_duration_s": [0.4]},
}  # fmt: skip


def test_run_seq_a_smoke(raw_root: Path, tmp_path: Path) -> None:
    val = official_set(raw_root, "val")
    # val_03 is fitted on, val_04 (the last id) is held back for early stopping.
    train = val.subset(["val_03", "val_04"])
    holdout_a, holdout_b = val.subset(["val_04"]), val.subset(["val_03"])
    metrics = run_seq_a(
        [("A", train, holdout_a), ("B", train, holdout_b)],
        (train, val.subset(["val_04"])),
        CONFIG,
        tmp_path,
        raw_root,
    )
    assert [f["fold"] for f in metrics["cv"]["folds"]] == ["A", "B"]
    assert metrics["final"] is not None
    training = json.loads((tmp_path / "training.json").read_text())
    assert set(training) == {"A", "B", "final"}
    for tag in ("A", "B", "final"):
        assert training[tag]["stop_streams"] == ["val_04"]
        assert training[tag]["pos_weight"] > 1.0
        assert (
            tmp_path / "checkpoints" / tag / training[tag]["best_checkpoint"]
        ).is_file()
    curves = np.load(tmp_path / "curves" / "A.npz")
    times, probs = curves["val_04"]
    assert np.allclose(np.diff(times), 0.2)
    assert np.all((probs >= 0) & (probs <= 1))
