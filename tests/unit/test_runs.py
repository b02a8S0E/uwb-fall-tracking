"""Tests for config loading and run directories."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import yaml

from uwbfall.runs import (
    COMMIT_ENV,
    git_commit,
    load_config,
    start_run,
    with_seed,
    write_metrics,
)


def test_load_config_reads_yaml(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("exp_name: demo\nseed: 7\nnested:\n  a: 1.5\n", encoding="utf-8")
    config = load_config(path)
    assert config == {"exp_name": "demo", "seed": 7, "nested": {"a": 1.5}}


def test_load_config_requires_mapping(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(path)


def test_start_run_records_config_seed_and_commit(tmp_path: Path) -> None:
    config = {"exp_name": "demo", "seed": 3}
    run_dir = start_run(tmp_path, config)
    assert run_dir == tmp_path / "demo"
    assert yaml.safe_load((run_dir / "config.yaml").read_text()) == config
    info = json.loads((run_dir / "run.json").read_text())
    assert info["seed"] == 3
    assert isinstance(info["git_commit"], str) and info["git_commit"]
    assert "started" in info


def test_start_run_needs_name_and_seed(tmp_path: Path) -> None:
    with pytest.raises(KeyError):
        start_run(tmp_path, {"seed": 1})
    with pytest.raises(KeyError):
        start_run(tmp_path, {"exp_name": "x"})


def test_write_metrics(tmp_path: Path) -> None:
    write_metrics(tmp_path, {"f1_mean": 0.5, "folds": [1, 2]})
    assert json.loads((tmp_path / "metrics.json").read_text()) == {
        "f1_mean": 0.5,
        "folds": [1, 2],
    }


def test_load_config_extends_deep_merges(tmp_path: Path) -> None:
    (tmp_path / "base.yaml").write_text(
        "exp_name: base\nseed: 0\nnet:\n  hidden: 64\n  layers: 2\n", encoding="utf-8"
    )
    (tmp_path / "child.yaml").write_text(
        "extends: base.yaml\nexp_name: child\nnet:\n  layers: 3\n", encoding="utf-8"
    )
    config = load_config(tmp_path / "child.yaml")
    assert config == {
        "exp_name": "child",
        "seed": 0,
        "net": {"hidden": 64, "layers": 3},
    }


def test_load_config_extends_chain(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text("x: 1\ny: 1\nz: 1\n", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("extends: a.yaml\ny: 2\n", encoding="utf-8")
    (tmp_path / "c.yaml").write_text("extends: b.yaml\nz: 3\n", encoding="utf-8")
    assert load_config(tmp_path / "c.yaml") == {"x": 1, "y": 2, "z": 3}


def test_load_config_extends_cycle(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text("extends: b.yaml\n", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("extends: a.yaml\n", encoding="utf-8")
    with pytest.raises(ValueError, match="circular"):
        load_config(tmp_path / "a.yaml")


def test_load_config_extends_missing_file(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text("extends: nope.yaml\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "a.yaml")


def test_with_seed_sets_seed_and_name() -> None:
    config = {"exp_name": "mctx_c10_a", "seed": 0, "lgbm": {"n": 1}}
    out = with_seed(config, 2)
    assert out["seed"] == 2 and out["exp_name"] == "mctx_c10_a_s2"
    assert config == {"exp_name": "mctx_c10_a", "seed": 0, "lgbm": {"n": 1}}


def _no_git(*_args: object, **_kwargs: object) -> None:
    raise subprocess.CalledProcessError(128, "git")


def test_git_commit_falls_back_to_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(subprocess, "run", _no_git)
    monkeypatch.setenv(COMMIT_ENV, "abc123")
    assert git_commit(tmp_path / "missing") == "abc123"


def test_git_commit_falls_back_to_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(subprocess, "run", _no_git)
    monkeypatch.delenv(COMMIT_ENV, raising=False)
    stamp = tmp_path / ".git_commit"
    stamp.write_text("def456-dirty\n", encoding="utf-8")
    assert git_commit(stamp) == "def456-dirty"


def test_git_commit_unknown_without_any_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(subprocess, "run", _no_git)
    monkeypatch.delenv(COMMIT_ENV, raising=False)
    assert git_commit(tmp_path / "missing") == "unknown"
