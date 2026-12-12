"""Tests for the join-cue diagnostic (recall by join-to-onset gap, FA/h)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from uwbfall.datasets import StreamSet
from uwbfall.io import CompositionRow, FallEvent, Prediction
from uwbfall.joincue import GAP_BINS, event_gaps, join_cue

RAW_ROOT = Path(__file__).resolve().parents[2] / "data" / "raw"
pytestmark = pytest.mark.skipif(
    not (RAW_ROOT / "src" / "abc2027" / "evaluate.py").is_file(),
    reason="needs the official evaluator in data/raw",
)

FALL = "falls/Dataset 1/Test_P1_1/Chute01_1.json"
ADL = "activities/Marcher_4.json"


def _row(seg: str, kind: str, path: str, t0: float, t1: float) -> CompositionRow:
    return CompositionRow("s", seg, kind, path, "x", "", t0, t1, 0.0, t1 - t0)


def _event(seg: str, t0: float, t1: float, flagged: bool = False) -> FallEvent:
    quality = "low" if flagged else "normal"
    return FallEvent(
        "s", seg, t0, t1, "Chute01", False, quality, False, FALL, 1.0, 2.0, ""
    )


def _holdout() -> StreamSet:
    """One 200 s stream, three falls: gaps 0.5 s, 2.5 s and 6.0 s (flagged)."""
    composition = [
        _row("s_0000", "adl", ADL, 0.0, 50.0),
        _row("s_a", "fall", FALL, 49.8, 80.0),
        _row("s_0002", "adl", ADL, 79.8, 120.0),
        _row("s_b", "fall", FALL, 119.8, 150.0),
        _row("s_c", "fall", FALL, 149.8, 200.0),
    ]
    events = [
        _event("s_a", 50.3, 52.0),
        _event("s_b", 122.3, 124.0),
        _event("s_c", 155.8, 157.5, flagged=True),
    ]

    def no_cir(stream_id: str) -> np.ndarray:
        raise AssertionError("no CIR needed")

    return StreamSet("demo", ["s"], events, composition, {"s": 200.0}, no_cir)


def _pred(t0: float, t1: float, score: float = 0.9) -> Prediction:
    return Prediction("s", t0, t1, score)


def test_bins_are_fixed() -> None:
    assert (0.0, 1.0, 2.0, 3.0, 5.0, float("inf")) == GAP_BINS


def test_recall_by_gap_counts_only_matched_non_flagged() -> None:
    # Hit on the 0.5 s fall; nothing on the 2.5 s fall; the 6.0 s fall is flagged.
    result = join_cue([_pred(50.3, 52.0)], _holdout(), RAW_ROOT)
    recall = result["recall_by_gap"]
    assert recall["0-1"]["n"] == 1 and recall["0-1"]["recall"] == 1.0
    assert recall["2-3"]["n"] == 1 and recall["2-3"]["recall"] == 0.0
    assert recall[">=5"]["n"] == 0 and recall[">=5"]["recall"] is None
    assert recall["1-2"]["n"] == 0 and recall["3-5"]["n"] == 0


def test_false_alarm_share_inside_fall_segments() -> None:
    preds = [
        _pred(50.3, 52.0),  # hit
        _pred(130.0, 132.0),  # FA, midpoint inside fall row s_b
        _pred(90.0, 92.0),  # FA, ADL row
        _pred(155.8, 157.5),  # overlaps a flagged (ignored) fall: not an FA
    ]
    result = join_cue(preds, _holdout(), RAW_ROOT)
    assert result["n_false_alarms"] == 2
    assert result["fa_share_in_fall_segments"] == pytest.approx(0.5)
    assert result["false_alarms_per_hour"] == pytest.approx(2 / (200 / 3600))
    assert result["hours"] == pytest.approx(200 / 3600)


def test_empty_predictions() -> None:
    result = join_cue([], _holdout(), RAW_ROOT)
    bins = result["recall_by_gap"].values()
    assert all(b["recall"] == 0.0 for b in bins if b["n"])
    assert all(b["recall"] is None for b in bins if not b["n"])
    assert result["false_alarms_per_hour"] == 0.0
    assert result["fa_share_in_fall_segments"] == 0.0


def test_predictions_of_other_streams_are_ignored() -> None:
    other = Prediction("zzz", 10.0, 12.0, 0.9)
    assert join_cue([other], _holdout(), RAW_ROOT)["n_false_alarms"] == 0


def test_module_does_not_import_torch() -> None:
    code = "import sys, uwbfall.joincue; sys.exit(int('torch' in sys.modules))"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_event_gaps_are_rounded_to_the_csv_grid() -> None:
    # Join at 49.8 s, onset 50.3 s: 0.5 s, not 0.49999... at a bin edge.
    assert event_gaps(_holdout()) == {"s_a": 0.5, "s_b": 2.5, "s_c": 6.0}


def test_event_gaps_need_the_composition_row() -> None:
    holdout = _holdout()
    orphan = StreamSet(
        "demo",
        ["s"],
        [_event("s_9", 1.0, 2.0)],
        holdout.composition,
        holdout.durations,
        holdout.loader,
    )
    with pytest.raises(ValueError, match="s_9"):
        event_gaps(orphan)
