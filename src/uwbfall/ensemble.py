"""Ensembles of finished runs: weighted mean of their saved probability curves.

A member is one run folder ``results/<run>_s<seed>``. Its curves (per CV fold
holdout, val and optionally test) are averaged stream by stream; the result is
post-processed like any single run (``scripts/ensemble_curves.py``). Nothing is
retrained. All members must share the stream sets and the time grid (the 0.2 s
feature hop for Baseline A and the feature LSTM).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from uwbfall.experiment import load_curves
from uwbfall.postprocess import Curve

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Member:
    """One run folder name (``<run>_s<seed>``) and its weight in the ensemble."""

    run_dir: str
    weight: float


def expand_members(specs: Sequence[Mapping[str, Any]], seed: int) -> list[Member]:
    """Turn config member specs into run folders with weights.

    Each spec has ``run`` (experiment name), ``weight`` (> 0) and ``seeds``:
    ``"same"`` uses the ensemble's own ``seed`` (a per-seed pairing of runs);
    a list of seeds averages those seeds of the run, splitting its weight
    equally among them.

    Raises:
        ValueError: on a non-positive weight, an empty seed list or an unknown
            ``seeds`` value.
    """
    members: list[Member] = []
    for spec in specs:
        weight = float(spec["weight"])
        if weight <= 0:
            raise ValueError(f"member {spec['run']}: weight must be positive")
        seeds = spec["seeds"]
        if seeds == "same":
            members.append(Member(f"{spec['run']}_s{int(seed)}", weight))
            continue
        if isinstance(seeds, str) or not seeds:
            raise ValueError(f"member {spec['run']}: seeds must be 'same' or a list")
        for member_seed in seeds:
            members.append(
                Member(f"{spec['run']}_s{int(member_seed)}", weight / len(seeds))
            )
    return members


def average_curves(
    curves: Sequence[Mapping[str, Curve]], weights: Sequence[float]
) -> dict[str, Curve]:
    """Weighted mean of several runs' curves, stream by stream.

    Weights are normalised to sum to 1.

    Raises:
        ValueError: if there are no curves, the weights do not match or are not
            all positive, the runs cover different streams, or a stream's time
            grids differ between runs.
    """
    if not curves:
        raise ValueError("no curves to average")
    if len(weights) != len(curves):
        raise ValueError(f"{len(curves)} curve sets but {len(weights)} weights")
    w = np.asarray(weights, dtype=np.float64)
    if np.any(w <= 0):
        raise ValueError("weights must be positive")
    w = w / w.sum()
    streams = set(curves[0])
    for other in curves[1:]:
        if set(other) != streams:
            raise ValueError("members cover different streams")
    out: dict[str, Curve] = {}
    for sid in sorted(streams):
        times = curves[0][sid][0]
        total = np.zeros_like(curves[0][sid][1], dtype=np.float64)
        for weight, member in zip(w, curves, strict=True):
            member_times, probs = member[sid]
            if member_times.shape != times.shape or not np.allclose(
                member_times, times, atol=1e-6
            ):
                raise ValueError(f"{sid}: members use a different time grid")
            total += weight * probs
        out[sid] = (times, total)
    LOG.debug("averaged %d members over %d streams", len(curves), len(out))
    return out


def load_ensemble_curves(
    results_root: Path, members: Sequence[Member], tag: str
) -> dict[str, Curve]:
    """Average ``curves/<tag>.npz`` of every member run folder.

    Raises:
        FileNotFoundError: if a member has no curves for ``tag``.
        ValueError: see :func:`average_curves`.
    """
    sets = []
    for member in members:
        path = Path(results_root) / member.run_dir / "curves" / f"{tag}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"missing curves {path}")
        sets.append(load_curves(path))
    return average_curves(sets, [m.weight for m in members])
