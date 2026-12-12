"""Write leave-subjects-out CV fold plans from the training segments.

Usage::

    uv run python scripts/prepare_folds.py --config configs/prepare_folds.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from uwbfall.folds import make_loso_folds, prepare_fold
from uwbfall.runs import load_config
from uwbfall.synth import build_pool

LOG = logging.getLogger("prepare_folds")


def main() -> None:
    """Build the pool, pair subjects and write every fold."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    config = load_config(args.config)

    raw_root = Path(config["raw_root"])
    out_dir = Path(config["out_dir"])
    pool = build_pool(raw_root, split="train")
    fall_subjects = sorted({p.subject for p in pool if p.kind != "adl"})
    adl_subjects = sorted({p.subject for p in pool if p.kind == "adl"})
    folds = make_loso_folds(
        fall_subjects, adl_subjects, seed=int(config["pairing_seed"])
    )

    summaries = [
        prepare_fold(
            pool,
            fold,
            raw_root,
            out_dir,
            seed=int(config["seed"]),
            density_per_hour=float(config["density_per_hour"]),
            split_rule=str(config["split_rule"]),
        )
        for fold in folds
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "folds.json").write_text(
        json.dumps({"config": config, "folds": summaries}, indent=2), encoding="utf-8"
    )
    for s in summaries:
        LOG.info(
            "fold %d (fall %d, adl %d): train %.2f h %d falls | "
            "holdout %.2f h %d falls (%d evaluable, %.1f/h)",
            s["fold"], s["fall_subject"], s["adl_subject"],
            s["train"]["hours"], s["train"]["falls"],
            s["holdout"]["hours"], s["holdout"]["falls"],
            s["holdout"]["falls_evaluable"], s["holdout"]["falls_per_hour"],
        )  # fmt: skip


if __name__ == "__main__":
    main()
