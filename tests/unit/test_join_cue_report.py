"""Tests for the argument and label handling of scripts/join_cue_report.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "join_cue_report.py"


@pytest.fixture(scope="module")
def report() -> ModuleType:
    spec = importlib.util.spec_from_file_location("join_cue_report", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_prediction_label_is_parent_dir_and_stem(report: ModuleType) -> None:
    path = Path("results/shortcut_v1/oracle_cv_predictions.csv")
    assert report.prediction_label(path) == "shortcut_v1/oracle_cv_predictions"


def test_run_files_one_per_seed(report: ModuleType) -> None:
    files = report.run_files(Path("res"), "mctx_c10_a", [0, 2])
    assert files == [
        Path("res/mctx_c10_a_s0/cv_predictions.csv"),
        Path("res/mctx_c10_a_s2/cv_predictions.csv"),
    ]


def test_predictions_alone_need_no_seeds(report: ModuleType) -> None:
    args = report.parse_args(["--predictions", "a/x.csv", "b/y.csv"])
    assert args.predictions == [Path("a/x.csv"), Path("b/y.csv")]
    assert args.runs == [] and args.seeds is None


def test_runs_and_predictions_combine(report: ModuleType) -> None:
    args = report.parse_args(
        ["--runs", "r", "--seeds", "0", "1", "--predictions", "a/x.csv"]
    )
    assert args.runs == ["r"] and args.seeds == [0, 1]


def test_runs_require_seeds(
    report: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        report.parse_args(["--runs", "r"])
    assert "--seeds is required" in capsys.readouterr().err


def test_nothing_to_score_is_an_error(report: ModuleType) -> None:
    with pytest.raises(SystemExit):
        report.parse_args([])
