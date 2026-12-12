"""Ensemble of finished runs from their saved curves (no retraining).

Averages the probability curves of the member runs (``uwbfall.ensemble``) for
every CV fold holdout and for val (``curves/final.npz``), tunes the
``postprocess_grid`` nested over the folds exactly as ``scripts/train.py``
does, and scores val with the official CLI. When every member has test curves
(``curves/test.npz``), it also writes ``test_predictions.csv`` checked with the
official validator. Output: ``results/<exp_name>_s<seed>/`` in the layout of
``scripts/train.py``.

Usage::

    uv run python scripts/ensemble_curves.py \\
        --config configs/ens_all6_c10_a.yaml --seed 0

``--results <dir>`` reads the members from (and writes the ensemble run to)
``<dir>`` instead of the config's ``results_root``, e.g. the submission bundle
``submission/models``.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from uwbfall.datasets import StreamSet, fold_set, official_set
from uwbfall.ensemble import expand_members, load_ensemble_curves
from uwbfall.evaluate import validate_submission
from uwbfall.experiment import run_cv_and_final
from uwbfall.io import write_submission
from uwbfall.postprocess import Curve, PostprocessParams, curves_to_predictions
from uwbfall.runs import git_commit, load_config, start_run, with_seed, write_metrics

LOG = logging.getLogger("ensemble")


def main() -> None:
    """Average the members' curves, re-tune post-processing and score one seed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, help="seed for 'same'-seed members")
    parser.add_argument(
        "--results", type=Path, help="members' root folder (default: results_root)"
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    config = load_config(args.config)
    seed = int(config["seed"] if args.seed is None else args.seed)
    config = with_seed(config, seed)
    if args.results is not None:
        config["results_root"] = str(args.results)
    results_root = Path(config["results_root"])
    members = expand_members(config["members"], seed)
    LOG.info("members: %s", [(m.run_dir, round(m.weight, 3)) for m in members])

    # Data locations and the time grid come from the members' own configs;
    # they must agree, or the curves would not line up.
    sources = [load_config(results_root / m.run_dir / "config.yaml") for m in members]
    for key in ("raw_root", "folds_dir"):
        if len({str(s[key]) for s in sources}) != 1:
            raise ValueError(f"members disagree on {key}")
    if len({float(s["features"]["hop_s"]) for s in sources}) != 1:
        raise ValueError("members disagree on features.hop_s")
    raw_root = Path(sources[0]["raw_root"])
    hop_s = float(sources[0]["features"]["hop_s"])

    folds = [
        (d.name, fold_set(d, "train", raw_root), fold_set(d, "holdout", raw_root))
        for d in sorted(Path(sources[0]["folds_dir"]).glob("fold_*"))
    ]
    final = (official_set(raw_root, "train"), official_set(raw_root, "val"))

    def averaged(tag: str, _train: StreamSet, _test: StreamSet) -> dict[str, Curve]:
        # The members' averaged curves stand in for training: nothing is refitted.
        return load_ensemble_curves(results_root, members, tag)

    run_dir = start_run(results_root, config)
    metrics = run_cv_and_final(
        folds,
        final,
        averaged,
        config["postprocess_grid"],
        hop_s,
        run_dir,
        raw_root,
        raw_root / "streams" / "val",
    )
    metrics["members"] = [m.__dict__ for m in members]
    write_metrics(run_dir, metrics)
    cv = metrics["cv"]
    LOG.info(
        "CV f1_mean %.3f ± %.3f over folds, pooled %.3f; val %.3f; params %s",
        cv["f1_mean_over_folds"]["mean"],
        cv["f1_mean_over_folds"]["std"],
        cv["pooled"]["f1_mean"],
        metrics["final"]["test"]["f1_mean"],
        cv["all_folds_params"],
    )

    test_curves = [results_root / m.run_dir / "curves" / "test.npz" for m in members]
    if all(path.is_file() for path in test_curves):
        test = official_set(raw_root, "test")
        params = PostprocessParams(**cv["all_folds_params"])
        preds = curves_to_predictions(
            load_ensemble_curves(results_root, members, "test"),
            test.durations,
            params,
            hop_s,
        )
        csv_path = run_dir / "test_predictions.csv"
        write_submission(preds, csv_path)
        rows = validate_submission(csv_path, raw_root / "streams" / "test", raw_root)
        counts = Counter(p.stream_id for p in preds)
        summary = {
            "run": run_dir.name,
            "members": [m.__dict__ for m in members],
            "split": "test",
            "git_commit": git_commit(),
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
            "params": params.__dict__,
            "predictions_per_stream": {s: counts[s] for s in test.stream_ids},
            "validated_rows": rows,
        }
        (run_dir / "test_predict.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        LOG.info("%s: %d test predictions, validated", csv_path, rows)
    else:
        LOG.info("not every member has test curves: no test predictions written")


if __name__ == "__main__":
    main()
