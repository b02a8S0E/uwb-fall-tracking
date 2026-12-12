"""Join-cue report: recall by join-to-onset gap, FA/h and FA share per run.

Reads ``results/<run>_s<seed>/cv_predictions.csv`` (``--runs``/``--seeds``) and/or
any prediction CSVs given with ``--predictions`` (e.g. the shortcut runs'
``results/shortcut_v1/oracle_cv_predictions.csv``; one row per file, labelled
``<parent dir>/<file stem>``), splits the predictions by the
fold prefix of the stream id (``fold<k>-holdout_XX``) and scores each part on that
fold's holdout. Counts are pooled over folds and seeds as sums.

Usage::

    uv run python scripts/join_cue_report.py --results results \\
        --runs ens_all6_c10_a --seeds 0 --out results/join_cue.json
    uv run python scripts/join_cue_report.py \\
        --predictions results/shortcut_v1/oracle_cv_predictions.csv
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from uwbfall.datasets import StreamSet, fold_set
from uwbfall.io import Prediction, read_submission
from uwbfall.joincue import BIN_LABELS, join_cue

LOG = logging.getLogger("join_cue_report")
_FOLD = re.compile(r"^fold(\d+)-holdout_")


def prediction_label(path: Path) -> str:
    """Row label of a prediction file: ``<parent dir>/<file stem>``."""
    path = Path(path)
    return f"{path.parent.name}/{path.stem}"


def run_files(results: Path, run: str, seeds: list[int]) -> list[Path]:
    """The ``cv_predictions.csv`` of every seed of ``run``."""
    return [results / f"{run}_s{seed}" / "cv_predictions.csv" for seed in seeds]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line; ``--seeds`` is required exactly with ``--runs``.

    Raises:
        SystemExit: (via ``parser.error``) if neither ``--runs`` nor
            ``--predictions`` is given, or ``--runs`` comes without ``--seeds``.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--folds-dir", type=Path, default=Path("data/processed/folds"))
    parser.add_argument("--runs", nargs="+", default=[])
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--predictions", type=Path, nargs="+", default=[])
    parser.add_argument("--theta", type=float, default=0.3)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if not args.runs and not args.predictions:
        parser.error("give --runs (with --seeds) and/or --predictions")
    if args.runs and not args.seeds:
        parser.error("--seeds is required with --runs")
    return args


def pooled_run(
    run: str,
    files: list[Path],
    holdouts: dict[int, StreamSet],
    folds_dir: Path,
    raw_root: Path,
    theta: float,
) -> dict[str, Any]:
    """Score every prediction file of ``run``, pooling counts over folds and files.

    Raises:
        FileNotFoundError: if a prediction file is missing.
        ValueError: if a stream id has no ``fold<k>-holdout`` prefix.
    """
    fold_ids = sorted(int(p.name.split("_")[1]) for p in folds_dir.glob("fold_*"))
    n = dict.fromkeys(BIN_LABELS, 0)
    hits = dict.fromkeys(BIN_LABELS, 0)
    fas = fa_fall = 0
    hours = 0.0
    for file in files:
        preds = read_submission(file)
        by_fold: dict[int, list[Prediction]] = defaultdict(list)
        for pred in preds:
            match = _FOLD.match(pred.stream_id)
            if not match:
                raise ValueError(f"no fold prefix in stream id {pred.stream_id!r}")
            by_fold[int(match.group(1))].append(pred)
        unknown = set(by_fold) - set(fold_ids)
        if unknown:
            raise ValueError(f"predictions for unknown folds {sorted(unknown)}")
        # Folds without predictions still count: their misses and hours matter.
        for fold in fold_ids:
            if fold not in holdouts:
                holdouts[fold] = fold_set(
                    folds_dir / f"fold_{fold}", "holdout", raw_root
                )
            res = join_cue(by_fold.get(fold, []), holdouts[fold], raw_root, theta)
            for label in BIN_LABELS:
                n[label] += res["recall_by_gap"][label]["n"]
                hits[label] += res["recall_by_gap"][label]["hits"]
            fas += res["n_false_alarms"]
            fa_fall += res["n_fa_in_fall"]
            hours += res["hours"]
    return {
        "run": run,
        "files": [str(f) for f in files],
        "recall_by_gap": {
            label: {
                "n": n[label],
                "hits": hits[label],
                "recall": hits[label] / n[label] if n[label] else None,
            }
            for label in BIN_LABELS
        },
        "false_alarms_per_hour": fas / hours if hours else 0.0,
        "fa_share_in_fall_segments": fa_fall / fas if fas else 0.0,
        "n_false_alarms": fas,
        "hours": hours,
    }


def main() -> None:
    """Print one Markdown row per run or prediction file; optionally write JSON."""
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    holdouts: dict[int, StreamSet] = {}
    # One row per run (pooled over its seeds) and one per --predictions file.
    jobs = [(run, run_files(args.results, run, args.seeds)) for run in args.runs]
    jobs += [(prediction_label(f), [f]) for f in args.predictions]
    reports = [
        pooled_run(label, files, holdouts, args.folds_dir, args.raw_root, args.theta)
        for label, files in jobs
    ]
    head = " | ".join(f"{label} s" for label in BIN_LABELS)
    print(f"| run | {head} | FA/h | FA in fall rec. |")
    print("|---|" + "---|" * (len(BIN_LABELS) + 2))
    for rep in reports:
        cells = " | ".join(
            f"{'n/a' if b['recall'] is None else format(b['recall'], '.2f')}"
            f" (n={b['n']})"
            for b in rep["recall_by_gap"].values()
        )
        print(
            f"| {rep['run']} | {cells} | {rep['false_alarms_per_hour']:.1f}"
            f" | {rep['fa_share_in_fall_segments']:.0%} |"
        )
    if args.out:
        args.out.write_text(json.dumps(reports, indent=2), encoding="utf-8")
        LOG.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
