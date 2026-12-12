"""Leave-subjects-out cross-validation folds.

The test set uses unseen subjects, so each fold holds out one fall-corpus
subject and one ADL-corpus subject. The two corpora share no person IDs, so
the pairing is arbitrary; it is fixed by a seed for reproducibility.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from uwbfall.io import write_composition, write_events
from uwbfall.synth import (
    DENSITY_PER_HOUR,
    RATE_HZ,
    PoolItem,
    plan_streams,
    render_stream,
    save_plans,
)

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Fold:
    """Subjects held out in one CV fold."""

    index: int
    fall_subject: int
    adl_subject: int


def make_loso_folds(
    fall_subjects: Sequence[int], adl_subjects: Sequence[int], seed: int
) -> list[Fold]:
    """Pair every fall subject with one ADL subject (seeded permutation).

    Raises:
        ValueError: if the two subject lists differ in length.
    """
    if len(fall_subjects) != len(adl_subjects):
        raise ValueError(
            f"need as many fall subjects ({len(fall_subjects)}) "
            f"as ADL subjects ({len(adl_subjects)})"
        )
    order = np.random.default_rng(seed).permutation(len(adl_subjects))
    adl_sorted = sorted(adl_subjects)
    folds = [
        Fold(index=i, fall_subject=f, adl_subject=adl_sorted[int(order[i])])
        for i, f in enumerate(sorted(fall_subjects))
    ]
    LOG.info("folds: %s", [(f.fall_subject, f.adl_subject) for f in folds])
    return folds


def split_pool(
    pool: Sequence[PoolItem], fold: Fold
) -> tuple[list[PoolItem], list[PoolItem]]:
    """Split a pool into (train, holdout) for ``fold``.

    Fall and "other" recordings belong to the fall corpus; activities to the
    ADL corpus.
    """
    train: list[PoolItem] = []
    holdout: list[PoolItem] = []
    for item in pool:
        held_subject = fold.adl_subject if item.kind == "adl" else fold.fall_subject
        (holdout if item.subject == held_subject else train).append(item)
    LOG.debug("fold %d: %d train, %d holdout", fold.index, len(train), len(holdout))
    return train, holdout


def _write_part(
    items: Sequence[PoolItem],
    prefix: str,
    folder: Path,
    raw_root: Path,
    rng: np.random.Generator,
    density_per_hour: float,
    split_rule: str,
) -> dict[str, Any]:
    """Plan, render once (for ground truth) and write one side of a fold."""
    planned = plan_streams(
        items, raw_root, rng, density_per_hour=density_per_hour, split_rule=split_rule
    )
    plans = {f"{prefix}_{i:02d}": segments for i, segments in enumerate(planned)}
    events = []
    composition = []
    durations: dict[str, float] = {}
    for stream_id, segments in plans.items():
        rendered = render_stream(segments, Path(raw_root) / "segments", stream_id)
        events.extend(rendered.events)
        composition.extend(rendered.composition)
        durations[stream_id] = rendered.cir.shape[1] / RATE_HZ
    folder.mkdir(parents=True, exist_ok=True)
    save_plans(plans, folder / "plans.json")
    write_events(events, folder / "events.csv")
    write_composition(composition, folder / "composition.csv")
    (folder / "streams.json").write_text(
        json.dumps(durations, indent=1), encoding="utf-8"
    )
    hours = sum(durations.values()) / 3600.0
    return {
        "streams": len(plans),
        "hours": hours,
        "falls": len(events),
        "falls_evaluable": sum(not e.flagged for e in events),
        "falls_per_hour": len(events) / hours if hours else 0.0,
    }


def prepare_fold(
    pool: Sequence[PoolItem],
    fold: Fold,
    raw_root: Path,
    out_dir: Path,
    seed: int,
    density_per_hour: float = DENSITY_PER_HOUR,
    split_rule: str = "train",
) -> dict[str, Any]:
    """Write the train and holdout stream plans of one fold.

    Output in ``out_dir/fold_<k>/{train,holdout}/``: ``plans.json`` (exact
    segments, used to render CIR on demand), ``events.csv`` (ground truth in
    the official format), ``composition.csv`` and ``streams.json`` (stream id
    -> seconds, needed by the official evaluator). Stream ids are
    ``fold<k>-train_XX`` and ``fold<k>-holdout_XX``.
    """
    train_items, holdout_items = split_pool(pool, fold)
    folder = Path(out_dir) / f"fold_{fold.index}"
    summary: dict[str, Any] = {
        "fold": fold.index,
        "fall_subject": fold.fall_subject,
        "adl_subject": fold.adl_subject,
    }
    for offset, (part, items) in enumerate(
        (("train", train_items), ("holdout", holdout_items))
    ):
        # Independent, reproducible random streams per fold and side.
        rng = np.random.default_rng([seed, fold.index, offset])
        summary[part] = _write_part(
            items,
            f"fold{fold.index}-{part}",
            folder / part,
            raw_root,
            rng,
            density_per_hour,
            split_rule,
        )
    (folder / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    LOG.info("fold %d: %s", fold.index, summary)
    return summary
