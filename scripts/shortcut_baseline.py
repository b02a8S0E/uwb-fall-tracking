"""Shortcut diagnostic: how far do segment joins / scene changes alone get?

Runs every variant as leave-subjects-out CV (fold train -> fold holdout, plus
all holdouts pooled) and as official train -> validation (scored with the
official command-line evaluator).

Usage::

    uv run python scripts/shortcut_baseline.py --config configs/shortcut.yaml
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

from uwbfall.datasets import fold_set, official_set
from uwbfall.evaluate import evaluate_predictions, run_official_cli
from uwbfall.io import Prediction, write_submission
from uwbfall.reporting import summarise_report
from uwbfall.runs import load_config, start_run, write_metrics
from uwbfall.shortcut import ShortcutConfig, run_shortcut

LOG = logging.getLogger("shortcut_baseline")


def run_variant(variant: str, config: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    """CV over all folds plus official train -> val for one variant."""
    raw_root = Path(config["raw_root"])
    settings = ShortcutConfig(**config["shortcut"])
    fold_dirs = sorted(Path(config["folds_dir"]).glob("fold_*"))
    folds: list[dict[str, Any]] = []
    pooled_preds: list[Prediction] = []
    pooled_events = []
    pooled_durations: dict[str, float] = {}
    for fold_dir in fold_dirs:
        train = fold_set(fold_dir, "train", raw_root)
        holdout = fold_set(fold_dir, "holdout", raw_root)
        result = run_shortcut(train, holdout, variant, settings, raw_root)
        folds.append(
            {
                "fold": fold_dir.name,
                "params": result["params"],
                **summarise_report(result["test"]),
            }
        )
        pooled_preds.extend(result["predictions"])
        pooled_events.extend(holdout.events)
        pooled_durations.update(holdout.durations)
    pooled = evaluate_predictions(
        pooled_preds, pooled_events, pooled_durations, raw_root
    )
    write_submission(pooled_preds, run_dir / f"{variant}_cv_predictions.csv")

    # Official train -> validation, reported with the official CLI.
    val = official_set(raw_root, "val")
    result = run_shortcut(
        official_set(raw_root, "train"), val, variant, settings, raw_root
    )
    val_csv = run_dir / f"{variant}_val_predictions.csv"
    write_submission(result["predictions"], val_csv)
    val_report = run_official_cli(
        val_csv,
        raw_root,
        raw_root / "streams" / "val",
        run_dir / f"{variant}_val_report.json",
    )
    f1s = [f["f1_mean"] for f in folds]
    mean = sum(f1s) / len(f1s)
    std = (sum((v - mean) ** 2 for v in f1s) / len(f1s)) ** 0.5
    return {
        "cv_folds": folds,
        "cv_f1_mean_over_folds": {"mean": mean, "std": std},
        "cv_pooled": summarise_report(pooled),
        "val": {"params": result["params"], **summarise_report(val_report)},
    }


def main() -> None:
    """Run all configured variants and write ``metrics.json``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    config = load_config(args.config)
    run_dir = start_run(Path(config["results_root"]), config)
    metrics = {v: run_variant(v, config, run_dir) for v in config["variants"]}
    write_metrics(run_dir, metrics)
    for variant, m in metrics.items():
        LOG.info(
            "%s: CV f1_mean %.3f ± %.3f (pooled %.3f) | val f1_mean %.3f "
            "(F1@0.1/0.3/0.5 = %s)",
            variant,
            m["cv_f1_mean_over_folds"]["mean"],
            m["cv_f1_mean_over_folds"]["std"],
            m["cv_pooled"]["f1_mean"],
            m["val"]["f1_mean"],
            [round(m["val"]["f1"][t], 3) for t in ("0.1", "0.3", "0.5")],
        )


if __name__ == "__main__":
    main()
