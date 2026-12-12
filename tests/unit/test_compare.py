"""Tests for loading runs and the paper's fold bootstrap."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from uwbfall.compare import (
    RunScores,
    collect,
    fold_mean_diff,
    load_run,
)


def _write_run(root: Path, exp: str, seed: int, folds: list[float],
               pooled: float, val: float | None) -> None:  # fmt: skip
    run = root / f"{exp}_s{seed}"
    run.mkdir(parents=True)
    metrics = {
        "cv": {
            "folds": [{"fold": f"fold_{k}", "f1_mean": v} for k, v in enumerate(folds)],
            "pooled": {"f1_mean": pooled},
        },
        "final": None if val is None else {"test": {"f1_mean": val}},
    }
    (run / "metrics.json").write_text(json.dumps(metrics))
    (run / "run.json").write_text(json.dumps({"seed": seed}))


def test_collect_reads_every_seed(tmp_path: Path) -> None:
    _write_run(tmp_path, "x", 0, [0.5, 0.7], 0.6, 0.7)
    _write_run(tmp_path, "x", 1, [0.7, 0.9], 0.8, None)
    runs = collect(tmp_path, "x", [0, 1])
    assert [r.seed for r in runs] == [0, 1]
    assert runs[0].exp == "x"
    assert runs[0].folds == {"fold_0": 0.5, "fold_1": 0.7}
    assert runs[0].pooled == pytest.approx(0.6)
    assert [r.val for r in runs] == [0.7, None]


def test_collect_missing_run(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        collect(tmp_path, "nope", [0])


# --- The paper's fold bootstrap (seed means per fold, resample the folds) ----


def _scores(
    exp: str, seed: int, folds: dict[str, float], val: float | None = None
) -> RunScores:
    return RunScores(exp, seed, folds, float(sum(folds.values()) / len(folds)), val)


def test_fold_mean_diff_averages_seeds_before_differencing() -> None:
    runs = [
        _scores("b", 0, {"fold_0": 0.8, "fold_1": 0.6}),
        _scores("b", 1, {"fold_0": 0.6, "fold_1": 0.4}),
    ]
    reference = [_scores("a", 0, {"fold_0": 0.5, "fold_1": 0.5})]
    out = fold_mean_diff(runs, reference, n_boot=2000)
    assert out["exp"] == "b"
    assert out["reference"] == "a"
    assert out["n_folds"] == 2
    assert out["per_fold"] == pytest.approx({"fold_0": 0.2, "fold_1": 0.0})
    assert out["fold_diff"]["mean"] == pytest.approx(0.1)
    lo, hi = out["fold_diff"]["ci95"]
    assert 0.0 - 1e-12 <= lo <= 0.1 <= hi <= 0.2 + 1e-12


def test_fold_mean_diff_constant_gain_has_a_point_interval() -> None:
    folds = {f"fold_{k}": 0.5 + 0.03 * k for k in range(6)}
    runs = [_scores("b", s, {f: v + 0.05 for f, v in folds.items()}) for s in range(3)]
    reference = [_scores("a", s, folds) for s in range(3)]
    out = fold_mean_diff(runs, reference, n_boot=2000)
    assert out["fold_diff"]["mean"] == pytest.approx(0.05)
    assert out["fold_diff"]["ci95"] == pytest.approx([0.05, 0.05])


def test_fold_mean_diff_rejects_different_folds() -> None:
    runs = [_scores("b", 0, {"fold_0": 0.6, "fold_1": 0.6})]
    reference = [_scores("a", 0, {"fold_0": 0.5, "fold_2": 0.5})]
    with pytest.raises(ValueError):
        fold_mean_diff(runs, reference)


def test_fold_mean_diff_rejects_seeds_with_different_folds() -> None:
    runs = [
        _scores("b", 0, {"fold_0": 0.6, "fold_1": 0.6}),
        _scores("b", 1, {"fold_0": 0.6}),
    ]
    reference = [_scores("a", 0, {"fold_0": 0.5, "fold_1": 0.5})]
    with pytest.raises(ValueError):
        fold_mean_diff(runs, reference)


def test_fold_mean_diff_val_diff() -> None:
    folds = {"fold_0": 0.5, "fold_1": 0.5}
    runs = [_scores("b", 0, folds, 0.80), _scores("b", 1, folds, 0.90)]
    reference = [_scores("a", 0, folds, 0.70), _scores("a", 1, folds, 0.74)]
    out = fold_mean_diff(runs, reference, n_boot=100)
    assert out["val_diff"] == pytest.approx(0.85 - 0.72)
    missing = [_scores("b", 0, folds, 0.80), _scores("b", 1, folds, None)]
    assert fold_mean_diff(missing, reference, n_boot=100)["val_diff"] is None


def test_fold_mean_diff_is_seeded() -> None:
    runs = [_scores("b", 0, {f"fold_{k}": 0.5 + 0.1 * k for k in range(4)})]
    reference = [_scores("a", 0, {f"fold_{k}": 0.5 for k in range(4)})]
    first = fold_mean_diff(runs, reference, n_boot=500, seed=3)
    assert fold_mean_diff(runs, reference, n_boot=500, seed=3) == first


def test_load_run_reads_false_alarm_rates(tmp_path: Path) -> None:
    run = tmp_path / "x_s0"
    run.mkdir()
    metrics = {
        "cv": {
            "folds": [{"fold": "fold_0", "f1_mean": 0.5}],
            "pooled": {"f1_mean": 0.5, "false_alarms_per_hour": 2.5},
        },
        "final": {"test": {"f1_mean": 0.6, "false_alarms_per_hour": 1.25}},
    }
    (run / "metrics.json").write_text(json.dumps(metrics))
    (run / "run.json").write_text(json.dumps({"seed": 0}))
    scores = load_run(run)
    assert scores.cv_fa_per_hour == pytest.approx(2.5)
    assert scores.val_fa_per_hour == pytest.approx(1.25)


def test_load_run_without_final_or_rates(tmp_path: Path) -> None:
    _write_run(tmp_path, "y", 0, [0.5], 0.5, None)
    scores = load_run(tmp_path / "y_s0")
    assert scores.val is None
    assert scores.cv_fa_per_hour is None
    assert scores.val_fa_per_hour is None
