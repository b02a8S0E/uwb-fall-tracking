"""Integration tests: final model -> predictions on official streams -> validator."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import yaml

from uwbfall.baseline_a import build_table, feature_config, fit_model
from uwbfall.datasets import official_set
from uwbfall.evaluate import validate_submission
from uwbfall.io import Prediction, read_submission, write_submission
from uwbfall.postprocess import PostprocessParams
from uwbfall.predict import load_final_model, predict_set, predict_split

REPO = Path(__file__).resolve().parents[2]
# Baseline A on real data only (= baseline_a_v2); chosen for the first test submission.
REFERENCE_RUN = REPO / "submission" / "models" / "mctx_c10_a_s0"

FEATURES = {"windows_s": [1.0, 2.0], "clutter_s": 3.0, "hop_s": 0.2}
PARAMS = {
    "smooth_s": 0.4,
    "t_high": 0.5,
    "t_low": 0.5,
    "min_duration_s": 0.6,
    "merge_gap_s": 0.0,
}


@pytest.fixture
def test_raw(tmp_path: Path, raw_root: Path) -> Path:
    """``tmp/raw`` linked to data/raw, whose only test stream is val_04.

    Every entry except ``streams`` is a symlink to the real package (official
    code, CSVs). ``streams/test/stream_00.h5`` links to the shortest val stream,
    so the test split exists without the real test set. Nothing is written
    into data/raw.
    """
    linked = tmp_path / "raw"
    linked.mkdir()
    for entry in sorted(raw_root.iterdir()):
        if entry.name != "streams":
            (linked / entry.name).symlink_to(entry.resolve())
    test_dir = linked / "streams" / "test"
    test_dir.mkdir(parents=True)
    source = raw_root / "streams" / "val" / "stream_04.h5"
    (test_dir / "stream_00.h5").symlink_to(source.resolve())
    return linked


def _tiny_run(run_dir: Path, raw_root: Path) -> Path:
    """A Baseline A run folder whose small model is fitted on val_04."""
    features = feature_config({"features": FEATURES})
    table = build_table(official_set(raw_root, "val").subset(["val_04"]), features)
    clf = fit_model(table.X, table.y, {"n_estimators": 20}, "balanced", 0)
    run_dir.mkdir(parents=True)
    clf.booster_.save_model(str(run_dir / "final_model.txt"))
    config = {"exp_name": "tiny", "model": "baseline_a", "seed": 0}
    config["features"] = FEATURES
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    metrics = {"cv": {}, "final": {"params": PARAMS}}
    (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    return run_dir


def test_validate_submission_accepts_rows_inside_the_stream(
    test_raw: Path, tmp_path: Path
) -> None:
    csv_path = tmp_path / "pred.csv"
    write_submission([Prediction("test_00", 1.0, 2.5, 0.9, 1.0)], csv_path)
    assert validate_submission(csv_path, test_raw / "streams" / "test", test_raw) == 1


def test_validate_submission_rejects_unknown_streams(
    test_raw: Path, tmp_path: Path
) -> None:
    csv_path = tmp_path / "pred.csv"
    write_submission([Prediction("val_04", 1.0, 2.5, 0.9)], csv_path)
    with pytest.raises(ValueError, match="unknown stream_id"):
        validate_submission(csv_path, test_raw / "streams" / "test", test_raw)


def test_validate_submission_rejects_times_outside_the_stream(
    test_raw: Path, tmp_path: Path
) -> None:
    csv_path = tmp_path / "pred.csv"
    # val_04 (linked as test_00) lasts 311.4 s.
    write_submission([Prediction("test_00", 300.0, 400.0, 0.9)], csv_path)
    with pytest.raises(ValueError, match="inside"):
        validate_submission(csv_path, test_raw / "streams" / "test", test_raw)


def test_predict_split_writes_a_validated_submission(
    test_raw: Path, tmp_path: Path, raw_root: Path
) -> None:
    run_dir = _tiny_run(tmp_path / "run", raw_root)
    out_dir = tmp_path / "out"
    csv_path = predict_split(run_dir, test_raw, "test", out_dir)

    assert csv_path == out_dir / "test_predictions.csv"
    preds = read_submission(csv_path)
    assert preds, "a model fitted on this very stream should find falls"
    assert {p.stream_id for p in preds} == {"test_00"}
    with np.load(out_dir / "curves" / "test.npz") as curves:
        assert list(curves.keys()) == ["test_00"]
    summary = json.loads((out_dir / "test_predict.json").read_text(encoding="utf-8"))
    assert summary["run"] == "tiny"
    assert summary["split"] == "test"
    assert summary["validated_rows"] == len(preds)
    assert summary["predictions_per_stream"] == {"test_00": len(preds)}
    # Old runs lack newer settings (e.g. max_per_hour); their defaults fill in.
    assert summary["params"] == asdict(PostprocessParams(**PARAMS))
    assert summary["git_commit"]


def test_final_model_reproduces_the_run_predictions(raw_root: Path) -> None:
    """Reloading final_model.txt gives the run's own val predictions exactly."""
    if not (REFERENCE_RUN / "final_model.txt").is_file():
        pytest.skip(f"{REFERENCE_RUN} not found")
    model = load_final_model(REFERENCE_RUN)
    streams = official_set(raw_root, "val").subset(["val_00"])
    _curves, preds = predict_set(model, streams)

    def rows(ps: list[Prediction]) -> list[tuple[str, float, float, float]]:
        # The CSV keeps 3 decimals for times and 6 for the score.
        return [
            (p.stream_id, round(p.t_start, 3), round(p.t_end, 3), round(p.score, 6))
            for p in ps
        ]

    expected = [
        p
        for p in read_submission(REFERENCE_RUN / "final_predictions.csv")
        if p.stream_id == "val_00"
    ]
    assert expected
    assert rows(preds) == rows(expected)


def test_official_test_split_is_in_place(raw_root: Path) -> None:
    """The released test streams sit in data/raw/streams/test (unlabeled)."""
    if not (raw_root / "streams" / "test").is_dir():
        pytest.skip("test set not unpacked into data/raw/streams/test")
    test = official_set(raw_root, "test")
    assert test.stream_ids == [f"test_{i:02d}" for i in range(5)]
    assert test.events == []
    assert test.composition == []
    # README of the test package: about 2.07 h in total.
    assert 2.0 < sum(test.durations.values()) / 3600 < 2.15


LSTM_RUN = REPO / "submission" / "models" / "lstm_mctx_c10_a_s0"


def test_lstm_final_model_reproduces_the_saved_val_curve(raw_root: Path) -> None:
    """The final checkpoint gives the run's own val curve (trained on a GPU)."""
    if not (LSTM_RUN / "curves" / "final.npz").is_file():
        pytest.skip(f"{LSTM_RUN} not found")
    from uwbfall.experiment import load_curves

    model = load_final_model(LSTM_RUN)
    streams = official_set(raw_root, "val").subset(["val_00"])
    curves, preds = predict_set(model, streams)
    times, saved = load_curves(LSTM_RUN / "curves" / "final.npz")["val_00"]
    np.testing.assert_array_equal(curves["val_00"][0], times)
    # The run trained and predicted on an A100 (cuDNN LSTM with TF32 inside);
    # here it runs in float32 on the CPU. Median difference ~2e-9, a few
    # hundred-thousandths at most (max 7.7e-4 over all val streams).
    np.testing.assert_allclose(curves["val_00"][1], saved, rtol=0, atol=1e-3)
    # The intervals that matter are the same to the millisecond.
    expected = [
        (p.stream_id, round(p.t_start, 3), round(p.t_end, 3))
        for p in read_submission(LSTM_RUN / "final_predictions.csv")
        if p.stream_id == "val_00"
    ]
    assert expected
    assert [(p.stream_id, round(p.t_start, 3), round(p.t_end, 3)) for p in preds] == (
        expected
    )
