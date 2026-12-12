"""Integration tests for Baseline A (features + LightGBM) on real streams."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from uwbfall.baseline_a import build_table, fit_model, positive_proba, predict_curves
from uwbfall.datasets import StreamSet, official_set
from uwbfall.features import FeatureConfig

FEATURES = FeatureConfig(windows_s=(1.0, 2.0))
LGBM = {"n_estimators": 30, "num_leaves": 15, "learning_rate": 0.1, "verbose": -1}


@pytest.fixture(scope="module")
def val_parts() -> tuple[StreamSet, StreamSet]:
    raw = Path(__file__).resolve().parents[2] / "data" / "raw"
    if not (raw / "streams_events.csv").is_file():
        pytest.skip("challenge package not found under data/raw")
    val = official_set(raw, "val")
    return val.subset(["val_00", "val_01"]), val.subset(["val_04"])


def test_subset_keeps_only_requested_streams(
    val_parts: tuple[StreamSet, StreamSet],
) -> None:
    train, test = val_parts
    assert train.stream_ids == ["val_00", "val_01"]
    assert {e.stream_id for e in train.events} == {"val_00", "val_01"}
    assert set(test.durations) == {"val_04"}


def test_build_table_labels_window_centres(
    val_parts: tuple[StreamSet, StreamSet],
) -> None:
    train, _test = val_parts
    table = build_table(train, FEATURES)
    assert table.X.shape[0] == table.y.size == table.stream_ids.size
    assert table.X.shape[1] == len(table.names)
    # About 3-4 % of centres fall inside an annotated fall.
    assert 0.01 < table.y.mean() < 0.08
    # A centre inside a known fall is labelled positive.
    event = train.events[0]
    rows = (table.stream_ids == event.stream_id) & (
        np.abs(table.times_s - (event.t_start + event.t_end) / 2) < 0.1
    )
    assert table.y[rows].all()


def test_fit_and_predict_curves(val_parts: tuple[StreamSet, StreamSet]) -> None:
    train, test = val_parts
    table = build_table(train, FEATURES)
    model = fit_model(table.X, table.y, LGBM, class_weight="balanced", seed=0)
    curves = predict_curves(model, test, FEATURES)
    times, probs = curves["val_04"]
    assert times.size == int(np.ceil(15570 / 10))
    assert np.all((probs >= 0) & (probs <= 1))
    # Sanity: the model separates its own training data.
    assert roc_auc_score(table.y, positive_proba(model, table.X)) > 0.9
