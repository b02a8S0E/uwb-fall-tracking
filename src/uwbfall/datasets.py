"""Uniform access to sets of streams: official HDF5 splits and CV fold plans.

A ``StreamSet`` bundles stream ids, ground-truth events, composition rows and
durations, and loads the raw CIR of one stream on demand. Official streams are
read from ``data/raw/streams/<split>/``; fold streams are rendered from their
saved plans (see ``uwbfall.folds``).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
import numpy.typing as npt

from uwbfall.io import (
    CompositionRow,
    FallEvent,
    load_composition,
    load_events,
    load_stream,
    stream_paths,
)
from uwbfall.synth import FADE_S, RATE_HZ, load_plans, render_stream

LOG = logging.getLogger(__name__)

CirLoader = Callable[[str], npt.NDArray[np.float32]]


@dataclass
class StreamSet:
    """Streams with their ground truth; CIR is loaded per stream on demand."""

    name: str
    stream_ids: list[str]
    events: list[FallEvent]
    composition: list[CompositionRow]
    durations: dict[str, float]
    loader: CirLoader = field(repr=False)

    def load_cir(self, stream_id: str) -> npt.NDArray[np.float32]:
        """Raw CIR ``(3, T, 368)`` of one stream.

        Raises:
            KeyError: if the stream is not part of this set.
        """
        if stream_id not in self.durations:
            raise KeyError(f"{stream_id} is not in stream set {self.name}")
        return self.loader(stream_id)

    def subset(self, stream_ids: list[str]) -> StreamSet:
        """A set with only ``stream_ids`` (same loader).

        Raises:
            KeyError: if a stream is not part of this set.
        """
        missing = [sid for sid in stream_ids if sid not in self.durations]
        if missing:
            raise KeyError(f"{missing} not in stream set {self.name}")
        keep = set(stream_ids)
        return StreamSet(
            name=f"{self.name}[{len(stream_ids)}]",
            stream_ids=sorted(keep),
            events=[e for e in self.events if e.stream_id in keep],
            composition=[r for r in self.composition if r.stream_id in keep],
            durations={k: v for k, v in self.durations.items() if k in keep},
            loader=self.loader,
        )

    def composition_of(self, stream_id: str) -> list[CompositionRow]:
        """Composition rows of one stream, in stream order."""
        return [row for row in self.composition if row.stream_id == stream_id]

    def events_of(self, stream_id: str) -> list[FallEvent]:
        """Ground-truth falls of one stream."""
        return [e for e in self.events if e.stream_id == stream_id]

    def joins_s(self, stream_id: str) -> npt.NDArray[np.float64]:
        """Centre time of every segment join (middle of the crossfade)."""
        rows = self.composition_of(stream_id)
        return np.array([row.t_start + FADE_S / 2 for row in rows[1:]])


def official_set(raw_root: Path, split: str) -> StreamSet:
    """Published streams of ``split`` (``train`` or ``val``)."""
    raw_root = Path(raw_root)
    paths = stream_paths(raw_root / "streams", splits=(split,))
    durations = {}
    for sid, path in paths.items():
        with h5py.File(path, "r") as handle:
            durations[sid] = handle["cir"].shape[1] / RATE_HZ
    events = [
        e for e in load_events(raw_root / "streams_events.csv") if e.stream_id in paths
    ]
    composition = [
        r
        for r in load_composition(raw_root / "streams_composition.csv")
        if r.stream_id in paths
    ]

    def loader(stream_id: str) -> npt.NDArray[np.float32]:
        return load_stream(paths[stream_id]).cir

    LOG.info("official %s: %d streams, %d falls", split, len(paths), len(events))
    return StreamSet(split, sorted(paths), events, composition, durations, loader)


def fold_set(fold_dir: Path, part: str, raw_root: Path) -> StreamSet:
    """Train or holdout streams of one prepared fold (rendered on demand)."""
    folder = Path(fold_dir) / part
    plans = load_plans(folder / "plans.json")
    durations = {
        k: float(v)
        for k, v in json.loads((folder / "streams.json").read_text()).items()
    }
    segments_dir = Path(raw_root) / "segments"

    def loader(stream_id: str) -> npt.NDArray[np.float32]:
        return render_stream(plans[stream_id], segments_dir, stream_id).cir

    name = f"{Path(fold_dir).name}/{part}"
    events = load_events(folder / "events.csv")
    LOG.info("%s: %d streams, %d falls", name, len(plans), len(events))
    return StreamSet(
        name,
        sorted(plans),
        events,
        load_composition(folder / "composition.csv"),
        durations,
        loader,
    )
