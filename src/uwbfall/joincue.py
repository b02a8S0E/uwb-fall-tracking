"""Join-cue diagnostic: does the detector lean on "a fall follows a join"?

Streams are spliced from separate recordings, so the join between two segments
is visible in the signal, and real falls start 0-8 s after their join. A model
could learn that timing instead of the fall itself. This module scores
predictions against a holdout ``StreamSet`` with the official matcher and
reports

* the recall of non-flagged falls per join-to-onset gap bin,
* false alarms per hour of stream, and
* the share of false alarms whose midpoint lies inside a fall recording.

It stays free of torch: LightGBM crashes on macOS if torch was loaded first.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from uwbfall.datasets import StreamSet
from uwbfall.io import Prediction
from uwbfall.official import load_official

LOG = logging.getLogger(__name__)

GAP_BINS: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0, 5.0, math.inf)
BIN_LABELS: tuple[str, ...] = ("0-1", "1-2", "2-3", "3-5", ">=5")


def gap_bin(gap_s: float) -> str:
    """Label of the bin holding ``gap_s`` (lower edge inclusive, upper exclusive).

    Raises:
        ValueError: if ``gap_s`` is negative or NaN.
    """
    for label, low, high in zip(BIN_LABELS, GAP_BINS[:-1], GAP_BINS[1:], strict=True):
        if low <= gap_s < high:
            return label
    raise ValueError(f"gap {gap_s} lies outside the bins")


def event_gaps(stream_set: StreamSet) -> dict[str, float]:
    """Event id -> seconds from the start of its segment (the join) to onset.

    The segment is the composition row whose ``segment_id`` equals the event
    id. Both times are on the 1 ms grid of the CSVs, so the difference is
    rounded to 1 ms: a gap of exactly 1.0 s must not become 0.99999...

    Raises:
        ValueError: if an event has no composition row.
    """
    starts = {row.segment_id: row.t_start for row in stream_set.composition}
    gaps: dict[str, float] = {}
    for event in stream_set.events:
        if event.event_id not in starts:
            raise ValueError(f"event {event.event_id} has no composition row")
        gaps[event.event_id] = round(event.t_start - starts[event.event_id], 3)
    return gaps


def join_cue(
    predictions: Sequence[Prediction],
    holdout: StreamSet,
    raw_root: Path,
    theta: float = 0.3,
) -> dict[str, Any]:
    """Score ``predictions`` on ``holdout`` and split the recall by join gap.

    Matching is the official ``_match_stream`` with ``--ignore-flagged`` rules:
    flagged events are ignore zones, so they are neither counted in the bins
    nor can predictions on them be false alarms. Predictions of streams that are
    not in ``holdout`` are dropped.

    Returns:
        ``recall_by_gap`` (``{label: {"n", "hits", "recall"}}``; recall is None
        for a bin without events),
        ``false_alarms_per_hour``, ``fa_share_in_fall_segments`` and the raw
        sums ``n_events``, ``n_hits``, ``n_false_alarms``, ``n_fa_in_fall`` and
        ``hours`` (use these, not the rates, to pool several runs).

    Raises:
        ValueError: if a holdout event has no composition row.
    """
    official = load_official("evaluate", raw_root)
    margin = official.IGNORE_MARGIN_S
    gaps = event_gaps(holdout)
    by_stream: dict[str, list[Prediction]] = defaultdict(list)
    for pred in predictions:
        if pred.stream_id in holdout.durations:
            by_stream[pred.stream_id].append(pred)

    n = dict.fromkeys(BIN_LABELS, 0)
    hits = dict.fromkeys(BIN_LABELS, 0)
    n_fa = n_fa_fall = 0
    for sid in holdout.stream_ids:
        events = holdout.events_of(sid)
        ground = [
            {
                "t_start": e.t_start,
                "t_end": e.t_end,
                "ignore": e.ignore or e.flagged,
            }
            for e in events
        ]
        preds = by_stream.get(sid, [])
        pred_dicts = [
            {"t_start": p.t_start, "t_end": p.t_end, "score": p.score} for p in preds
        ]
        result = official._match_stream(ground, pred_dicts, theta)
        scored_events = [
            e for e, g in zip(events, ground, strict=True) if not g["ignore"]
        ]
        for event in scored_events:
            n[gap_bin(gaps[event.event_id])] += 1
        for _pred_i, gt_i, _iou in result["pairs"]:
            hits[gap_bin(gaps[scored_events[gt_i].event_id])] += 1
        # The matcher only returns the FA count; rebuild which predictions it was.
        matched = {pair[0] for pair in result["pairs"]}
        ignored = [g for g in ground if g["ignore"]]
        fall_rows = [r for r in holdout.composition_of(sid) if r.kind == "fall"]
        stream_fa = 0
        for i, p in enumerate(pred_dicts):
            if i in matched or any(
                official._intervals_overlap(
                    p["t_start"],
                    p["t_end"],
                    g["t_start"] - margin,
                    g["t_end"] + margin,
                )
                for g in ignored
            ):
                continue
            stream_fa += 1
            mid = (p["t_start"] + p["t_end"]) / 2
            n_fa_fall += any(r.t_start <= mid < r.t_end for r in fall_rows)
        if stream_fa != result["false_positive"]:
            raise RuntimeError(f"{sid}: false alarm count disagrees with the matcher")
        n_fa += stream_fa

    hours = sum(holdout.durations.values()) / 3600.0
    recall = {
        label: {
            "n": n[label],
            "hits": hits[label],
            "recall": hits[label] / n[label] if n[label] else None,
        }
        for label in BIN_LABELS
    }
    LOG.debug("join cue on %s: n=%s hits=%s fa=%d", holdout.name, n, hits, n_fa)
    return {
        "recall_by_gap": recall,
        "false_alarms_per_hour": n_fa / hours if hours else 0.0,
        "fa_share_in_fall_segments": n_fa_fall / n_fa if n_fa else 0.0,
        "n_events": sum(n.values()),
        "n_hits": sum(hits.values()),
        "n_false_alarms": n_fa,
        "n_fa_in_fall": n_fa_fall,
        "hours": hours,
    }
