"""Thin wrapper around the official evaluator (``data/raw/src/abc2027/evaluate.py``).

All numbers come from the official functions; this module only wires paths.
``evaluate_files`` runs in-process (needed for generated CV streams, which have
no HDF5 files); ``run_official_cli`` runs the exact command-line entry point
for reported validation numbers.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from uwbfall.io import FallEvent, Prediction, write_events, write_submission
from uwbfall.official import load_official

LOG = logging.getLogger(__name__)


def stream_durations(streams_dir: Path, raw_root: Path) -> dict[str, float]:
    """Stream id -> seconds, as computed by the official evaluator."""
    official = load_official("evaluate", raw_root)
    durations: dict[str, float] = official.stream_durations(Path(streams_dir))
    return durations


def validate_submission(pred_csv: Path, streams_dir: Path, raw_root: Path) -> int:
    """Check a submission CSV with the official validator; no ground truth needed.

    This is the check the test README asks for before submitting: stream ids
    must exist below ``streams_dir`` and times must lie inside their stream.
    Returns the number of valid prediction rows.

    Raises:
        ValueError: (official ``ValidationError``) for malformed submissions.
    """
    official = load_official("evaluate", raw_root)
    durations = stream_durations(streams_dir, raw_root)
    records = official.validate_predictions(Path(pred_csv), durations)
    LOG.info("%s: %d valid rows for %d streams", pred_csv, len(records), len(durations))
    return len(records)


def evaluate_files(
    gt_csv: Path,
    pred_csv: Path,
    durations: dict[str, float],
    raw_root: Path,
    ignore_flagged: bool = True,
) -> dict[str, Any]:
    """Score a submission CSV in-process with the official functions.

    Raises:
        ValueError: (official ``ValidationError``) for malformed submissions.
    """
    official = load_official("evaluate", raw_root)
    ground = official.load_ground_truth(Path(gt_csv), ignore_flagged=ignore_flagged)
    predictions = official.validate_predictions(Path(pred_csv), durations)
    report: dict[str, Any] = official.evaluate(ground, predictions, durations)
    LOG.info("f1_mean=%.4f", report["ranking_score"]["f1_mean"])
    return report


def evaluate_predictions(
    predictions: Sequence[Prediction],
    events: Sequence[FallEvent],
    durations: dict[str, float],
    raw_root: Path,
    ignore_flagged: bool = True,
) -> dict[str, Any]:
    """Score in-memory predictions against in-memory events (official code).

    Both are written to temporary CSV files in the official formats and read
    back by the official loaders, so the official parsing and rules apply.
    Only streams in ``durations`` are scored.
    """
    with tempfile.TemporaryDirectory() as tmp:
        gt_csv = Path(tmp) / "events.csv"
        pred_csv = Path(tmp) / "predictions.csv"
        write_events(events, gt_csv)
        write_submission(predictions, pred_csv)
        return evaluate_files(gt_csv, pred_csv, durations, raw_root, ignore_flagged)


def run_official_cli(
    pred_csv: Path,
    raw_root: Path,
    streams_dir: Path,
    out_json: Path,
    gt_csv: Path | None = None,
    ignore_flagged: bool = True,
) -> dict[str, Any]:
    """Run ``python -m abc2027.evaluate`` exactly as the README documents.

    Raises:
        subprocess.CalledProcessError: if the evaluator fails.
    """
    raw_root = Path(raw_root).resolve()
    gt_csv = Path(gt_csv) if gt_csv else raw_root / "streams_events.csv"
    command = [
        sys.executable,
        "-m",
        "abc2027.evaluate",
        "--gt",
        str(Path(gt_csv).resolve()),
        "--pred",
        str(Path(pred_csv).resolve()),
        "--streams",
        str(Path(streams_dir).resolve()),
        "--out",
        str(Path(out_json).resolve()),
    ]
    if ignore_flagged:
        command.append("--ignore-flagged")
    env = {**os.environ, "PYTHONPATH": str(raw_root / "src")}
    LOG.info("running official evaluator: %s", " ".join(command))
    result = subprocess.run(
        command, env=env, check=True, capture_output=True, text=True
    )
    LOG.info("official evaluator: %s", result.stdout.strip())
    report: dict[str, Any] = json.loads(Path(out_json).read_text(encoding="utf-8"))
    return report
