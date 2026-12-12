"""Tests for the reviewer ablation report (scores, fold-bootstrap differences)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from uwbfall.ablation import build_report, summarise_row, to_markdown
from uwbfall.compare import collect, fold_mean_diff


def _write_run(
    root: Path,
    exp: str,
    seed: int,
    folds: list[float],
    pooled: float,
    val: float,
    cv_fa: float,
    val_fa: float,
    optimistic: float | None = None,
) -> None:
    """Minimal ``metrics.json`` and ``run.json`` of one run folder."""
    run = root / f"{exp}_s{seed}"
    run.mkdir(parents=True)
    final: dict[str, Any] = {"test": {"f1_mean": val, "false_alarms_per_hour": val_fa}}
    if optimistic is not None:
        final["optimistic_f1_mean_tuned_on_test"] = optimistic
    metrics = {
        "cv": {
            "folds": [{"fold": f"fold_{k}", "f1_mean": v} for k, v in enumerate(folds)],
            "pooled": {"f1_mean": pooled, "false_alarms_per_hour": cv_fa},
        },
        "final": final,
    }
    (run / "metrics.json").write_text(json.dumps(metrics))
    (run / "run.json").write_text(json.dumps({"seed": seed}))


def _fixture(root: Path) -> dict[str, Any]:
    """Two experiments (reference ``ref``, ablation ``abl_x``) and a report config."""
    _write_run(root, "ref", 0, [0.80, 0.70, 0.60], 0.70, 0.80, 2.0, 1.0, 0.82)
    _write_run(root, "ref", 1, [0.78, 0.72, 0.62], 0.72, 0.84, 3.0, 2.0, 0.86)
    _write_run(root, "abl_x", 0, [0.70, 0.70, 0.50], 0.64, 0.70, 4.0, 3.0)
    _write_run(root, "abl_x", 1, [0.72, 0.66, 0.52], 0.62, 0.76, 6.0, 1.0)
    return {
        "results_root": str(root),
        "n_boot": 2000,
        "boot_seed": 0,
        "postprocessing_on_val": "ref",
        "rows": [
            {"label": "Reference", "exp": "ref", "seeds": [0, 1]},
            {"label": "Ablation x", "exp": "abl_x", "seeds": [0, 1]},
        ],
        "comparisons": [{"exp": "abl_x", "reference": "ref"}],
    }


def test_report_summarises_rows(tmp_path: Path) -> None:
    report = build_report(_fixture(tmp_path))
    ref, abl = report["rows"]
    assert ref["label"] == "Reference"
    assert ref["exp"] == "ref"
    assert ref["seeds"] == [0, 1]
    assert ref["cv_pooled"] == pytest.approx({"mean": 0.71, "min": 0.70, "max": 0.72})
    assert ref["val"] == pytest.approx({"mean": 0.82, "min": 0.80, "max": 0.84})
    assert ref["cv_fa_per_hour"] == pytest.approx(2.5)
    assert ref["val_fa_per_hour"] == pytest.approx(1.5)
    assert abl["cv_fa_per_hour"] == pytest.approx(5.0)
    assert abl["val"]["min"] == pytest.approx(0.70)


def test_summarise_row_single_seed(tmp_path: Path) -> None:
    _write_run(tmp_path, "ens", 0, [0.9, 0.8], 0.85, 0.854, 2.9, 1.95)
    row = summarise_row("Ensemble", collect(tmp_path, "ens", [0]))
    assert row["seeds"] == [0]
    assert row["cv_pooled"] == pytest.approx({"mean": 0.85, "min": 0.85, "max": 0.85})
    assert row["val"]["mean"] == pytest.approx(0.854)


def test_report_comparison_equals_fold_mean_diff(tmp_path: Path) -> None:
    config = _fixture(tmp_path)
    report = build_report(config)
    expected = fold_mean_diff(
        collect(tmp_path, "abl_x", [0, 1]),
        collect(tmp_path, "ref", [0, 1]),
        n_boot=2000,
        seed=0,
    )
    assert report["comparisons"] == [expected]


def test_comparison_takes_its_seeds_from_the_rows(tmp_path: Path) -> None:
    config = _fixture(tmp_path)
    config["rows"][0]["seeds"] = [0]  # the reference row uses seed 0 only
    report = build_report(config)
    expected = fold_mean_diff(
        collect(tmp_path, "abl_x", [0, 1]),
        collect(tmp_path, "ref", [0]),
        n_boot=2000,
        seed=0,
    )
    assert report["comparisons"] == [expected]


def test_report_postprocessing_on_val(tmp_path: Path) -> None:
    report = build_report(_fixture(tmp_path))
    post = report["postprocessing_on_val"]
    assert post["exp"] == "ref"
    assert post["val"] == pytest.approx(0.82)
    assert post["val_tuned_on_val"] == pytest.approx(0.84)
    assert post["diff"] == pytest.approx(0.84 - 0.82)


def test_postprocessing_without_optimistic_score_is_rejected(tmp_path: Path) -> None:
    config = _fixture(tmp_path)
    config["postprocessing_on_val"] = "abl_x"  # written without the optimistic score
    with pytest.raises(KeyError, match="optimistic_f1_mean_tuned_on_test"):
        build_report(config)


def test_missing_run_names_the_run(tmp_path: Path) -> None:
    config = _fixture(tmp_path)
    config["rows"][1]["seeds"] = [0, 1, 2]
    (tmp_path / "abl_x_s1" / "metrics.json").unlink()
    with pytest.raises(FileNotFoundError, match="abl_x_s1"):
        build_report(config)


def test_comparison_of_unknown_exp_is_rejected(tmp_path: Path) -> None:
    config = _fixture(tmp_path)
    config["comparisons"] = [{"exp": "abl_y", "reference": "ref"}]
    with pytest.raises(ValueError, match="abl_y"):
        build_report(config)
    config["comparisons"] = [{"exp": "abl_x", "reference": "ref_y"}]
    with pytest.raises(ValueError, match="ref_y"):
        build_report(config)


def test_duplicate_rows_are_rejected(tmp_path: Path) -> None:
    config = _fixture(tmp_path)
    config["rows"].append({"label": "Again", "exp": "abl_x", "seeds": [0]})
    with pytest.raises(ValueError, match="abl_x"):
        build_report(config)


def test_markdown_has_one_line_per_row_and_comparison(tmp_path: Path) -> None:
    report = build_report(_fixture(tmp_path))
    text = to_markdown(report)
    lines = text.splitlines()
    assert sum(line.startswith("| Reference |") for line in lines) == 1
    assert sum(line.startswith("| Ablation x |") for line in lines) == 1
    assert sum(line.startswith("| abl_x | ref |") for line in lines) == 1
    # Scores with three decimals, mean (min-max).
    assert "0.710 (0.700–0.720)" in text
    diff = report["comparisons"][0]["fold_diff"]
    low, high = diff["ci95"]
    assert f"{diff['mean']:+.3f} [{low:+.3f}, {high:+.3f}]" in text
    assert sum("tuned on val" in line for line in lines) == 1
    assert "+0.020" in text  # post-processing gain 0.84 - 0.82


CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def test_report_config_covers_every_variant() -> None:
    """Every row is a config of this repo; every ablated row has a comparison."""
    from uwbfall.runs import load_config

    config = load_config(CONFIGS / "ablation_report.yaml")
    exps = [row["exp"] for row in config["rows"]]
    assert len(exps) == len(set(exps)) == 14
    for row in config["rows"]:
        assert (CONFIGS / f"{row['exp']}.yaml").is_file(), row["exp"]
        expected = [0] if row["exp"].startswith("ens_") else [0, 1, 2]
        assert row["seeds"] == expected, row["exp"]
    submitted = {"ens_all6_c10_a", "mctx_c10_a", "lstm_mctx_c10_a"}
    compared = {c["exp"] for c in config["comparisons"]}
    assert compared == set(exps) - submitted - {"abl_repeat_only_a"}
    reruns = {"ens_repro_c10_a", "repro_lstm_mctx_c10_a"}
    assert {c["reference"] for c in config["comparisons"]} == submitted | reruns
    pairs = {(c["exp"], c["reference"]) for c in config["comparisons"]}
    # The rerun references measure rerun noise and serve the BiLSTM-trained ablations.
    assert ("repro_lstm_mctx_c10_a", "lstm_mctx_c10_a") in pairs
    assert ("ens_repro_c10_a", "ens_all6_c10_a") in pairs
    for exp in ("abl_nofill_lstm_mctx_c10_a", "abl_nomctx_lstm_c10_a"):
        assert (exp, "repro_lstm_mctx_c10_a") in pairs
    for exp in ("ens_abl_nofill_c10_a", "ens_abl_nomctx_c10_a"):
        assert (exp, "ens_repro_c10_a") in pairs
    assert config["postprocessing_on_val"] == "ens_all6_c10_a"
