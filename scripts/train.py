"""Train and evaluate one model: leave-subjects-out CV, then train -> validation.

The model family is chosen by the ``model`` key of the config: ``baseline_a``
(window features + LightGBM) or ``seq_a`` (bidirectional LSTM over the same
features). Every CV fold trains on its training streams and predicts its
holdout streams (``data/processed/folds``, from ``scripts/prepare_folds.py``);
post-processing is tuned nested over the folds. The final model trains on the
13 official training streams and is scored on the official validation streams.
Output: ``results/<exp_name>_s<seed>/``.

Usage::

    uv run python scripts/train.py --config configs/mctx_c10_a.yaml --seed 0
    uv run python scripts/train.py --config configs/lstm_mctx_c10_a.yaml --seed 0
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from uwbfall.baseline_a import run_baseline_a
from uwbfall.datasets import fold_set, official_set
from uwbfall.runs import load_config, start_run, with_seed, write_metrics
from uwbfall.seq_a import run_seq_a

LOG = logging.getLogger("train")


def main() -> None:
    """Run CV over the prepared folds and (unless --cv-only) train -> val."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--folds",
        nargs="*",
        help="only these folds (e.g. fold_0 fold_1); for quick checks",
    )
    parser.add_argument(
        "--seed", type=int, help="override the config seed; adds _s<seed> to exp_name"
    )
    parser.add_argument(
        "--cv-only", action="store_true", help="skip the final train -> val run"
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    config = load_config(args.config)
    if args.seed is not None:
        config = with_seed(config, args.seed)
    runners = {"baseline_a": run_baseline_a, "seq_a": run_seq_a}
    if config.get("model") not in runners:
        raise ValueError(f"unsupported model {config.get('model')!r}")
    raw_root = Path(config["raw_root"])
    run_dir = start_run(Path(config["results_root"]), config)

    fold_dirs = sorted(Path(config["folds_dir"]).glob("fold_*"))
    if args.folds:
        fold_dirs = [d for d in fold_dirs if d.name in set(args.folds)]
    folds = [
        (d.name, fold_set(d, "train", raw_root), fold_set(d, "holdout", raw_root))
        for d in fold_dirs
    ]
    final = (
        None
        if args.cv_only
        else (official_set(raw_root, "train"), official_set(raw_root, "val"))
    )
    metrics = runners[config["model"]](
        folds, final, config, run_dir, raw_root, raw_root / "streams" / "val"
    )
    write_metrics(run_dir, metrics)
    cv = metrics["cv"]
    LOG.info(
        "CV f1_mean %.3f ± %.3f over folds, pooled %.3f (F1@0.1/0.3/0.5 %s)",
        cv["f1_mean_over_folds"]["mean"],
        cv["f1_mean_over_folds"]["std"],
        cv["pooled"]["f1_mean"],
        [round(cv["pooled"]["f1"][t], 3) for t in ("0.1", "0.3", "0.5")],
    )
    val = metrics["final"]
    if val is None:
        return
    LOG.info(
        "val f1_mean %.3f (F1@0.1/0.3/0.5 %s), FA/h %.1f, start err %.2f s",
        val["test"]["f1_mean"],
        [round(val["test"]["f1"][t], 3) for t in ("0.1", "0.3", "0.5")],
        val["test"]["false_alarms_per_hour"],
        val["test"]["start_error_median_abs"] or float("nan"),
    )


if __name__ == "__main__":
    main()
