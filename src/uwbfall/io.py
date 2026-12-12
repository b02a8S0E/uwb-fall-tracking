"""Loading the official challenge package: streams, events, composition, subjects.

Layout: every stream is an HDF5 file
``streams/<split>/stream_XX.h5`` with ``cir`` of shape ``(3, T, 368)`` on a
50 Hz grid. Stream ids are ``<split>_<XX>``.
"""

from __future__ import annotations

import csv
import logging
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import h5py
import numpy as np
import numpy.typing as npt

LOG = logging.getLogger(__name__)

RATE_HZ = 50.0
SPLITS = ("train", "val", "test")

# falls/Dataset <position>/Test_P<position>_<subject>/<file>.json
_FALL_SUBJECT = re.compile(r"Test_P\d+_(\d+)/")
# activities/<Activity_name>_<subject>.json
_ADL_SUBJECT = re.compile(r"^activities/.+_(\d+)\.json$")


@dataclass(frozen=True)
class FallEvent:
    """One annotated fall, as in ``streams_events.csv``."""

    stream_id: str
    event_id: str
    t_start: float
    t_end: float
    fall_type: str
    ignore: bool
    quality: str
    needs_review: bool
    source_path: str
    source_t_start: float
    source_t_end: float
    dataset: str

    @property
    def flagged(self) -> bool:
        """True when the official ``--ignore-flagged`` rule ignores this event."""
        return self.quality == "low" or self.needs_review


@dataclass(frozen=True)
class CompositionRow:
    """One source segment of a stream, as in ``streams_composition.csv``."""

    stream_id: str
    segment_id: str
    kind: str
    path: str
    label: str
    dataset: str
    t_start: float
    t_end: float
    source_t0: float
    source_t1: float


@dataclass(frozen=True)
class Stream:
    """CIR of one stream (or a slice of it)."""

    stream_id: str
    cir: npt.NDArray[np.float32]
    serials: tuple[int, ...]
    rate_hz: float = RATE_HZ

    @property
    def duration_s(self) -> float:
        """Duration of the loaded frames in seconds."""
        return float(self.cir.shape[1]) / self.rate_hz


@dataclass(frozen=True)
class Prediction:
    """One predicted fall interval in the official submission format."""

    stream_id: str
    t_start: float
    t_end: float
    score: float
    t_alarm: float | None = None


def _as_bool(text: str) -> bool:
    return text.strip().lower() in {"1", "true", "yes"}


def _read_rows(path: Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_events(path: Path) -> list[FallEvent]:
    """Load ``streams_events.csv`` (or a file with the same columns)."""
    events = [
        FallEvent(
            stream_id=row["stream_id"],
            event_id=row["event_id"],
            t_start=float(row["t_start"]),
            t_end=float(row["t_end"]),
            fall_type=row["fall_type"],
            ignore=_as_bool(row["ignore"]),
            quality=row["quality"].strip().lower(),
            needs_review=_as_bool(row["needs_review"]),
            source_path=row["source_path"],
            source_t_start=float(row["source_t_start"]),
            source_t_end=float(row["source_t_end"]),
            dataset=row["dataset"],
        )
        for row in _read_rows(path)
    ]
    LOG.info("loaded %d events from %s", len(events), path)
    return events


def load_composition(path: Path) -> list[CompositionRow]:
    """Load ``streams_composition.csv``."""
    rows = [
        CompositionRow(
            stream_id=row["stream_id"],
            segment_id=row["segment_id"],
            kind=row["kind"],
            path=row["path"],
            label=row["label"],
            dataset=row["dataset"],
            t_start=float(row["t_start"]),
            t_end=float(row["t_end"]),
            source_t0=float(row["source_t0"]),
            source_t1=float(row["source_t1"]),
        )
        for row in _read_rows(path)
    ]
    LOG.info("loaded %d composition rows from %s", len(rows), path)
    return rows


def corpus_subject(source_path: str) -> tuple[str, int]:
    """Return ``(corpus, subject)`` for a source recording path.

    Fall, "Autre" and "Empty" recordings live in ``Test_P<position>_<subject>``
    folders and belong to the fall corpus. Activity files end in ``_<subject>``.
    The two corpora share no person IDs.

    Raises:
        ValueError: if the path matches neither corpus.
    """
    if source_path.startswith("falls/"):
        match = _FALL_SUBJECT.search(source_path)
        if match:
            return "fall", int(match.group(1))
    match = _ADL_SUBJECT.match(source_path)
    if match:
        return "adl", int(match.group(1))
    raise ValueError(f"cannot find a subject in {source_path!r}")


def segment_file(segments_dir: Path, source_path: str) -> Path:
    """Path of the aligned ``.npy`` array that holds one source recording.

    Recordings live flat in ``segments_dir`` (``/`` becomes ``__``).
    """
    return Path(segments_dir) / (source_path.replace("/", "__") + ".npy")


def stream_paths(streams_dir: Path, splits: Iterable[str] = SPLITS) -> dict[str, Path]:
    """Map official stream ids to HDF5 files below ``streams_dir/<split>/``."""
    paths: dict[str, Path] = {}
    for split in splits:
        for path in sorted((Path(streams_dir) / split).glob("stream_*.h5")):
            index = int(path.stem.split("_")[1])
            paths[f"{split}_{index:02d}"] = path
    LOG.debug("found %d streams below %s", len(paths), streams_dir)
    return paths


def load_stream(
    path: Path, start: int | None = None, stop: int | None = None
) -> Stream:
    """Load the CIR of one stream, optionally only frames ``start:stop``.

    The stream id is derived from the folder (split) and file name.

    Raises:
        FileNotFoundError: if ``path`` does not exist.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    stream_id = f"{path.parent.name}_{int(path.stem.split('_')[1]):02d}"
    with h5py.File(path, "r") as handle:
        cir = np.asarray(handle["cir"][:, start:stop, :], dtype=np.float32)
        serials = tuple(int(s) for s in handle["radar_serials"][:])
    LOG.debug("loaded %s frames %s:%s -> %s", stream_id, start, stop, cir.shape)
    return Stream(stream_id=stream_id, cir=cir, serials=serials)


def _cell(value: object) -> str:
    """CSV text for one value; floats keep full precision (``repr``)."""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        return repr(value)
    return str(value)


def _write_rows(rows: Iterable[object], columns: list[str], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in rows:
            values = asdict(row)  # type: ignore[call-overload]
            writer.writerow([_cell(values[name]) for name in columns])


def write_events(events: Iterable[FallEvent], path: Path) -> None:
    """Write events with the columns of ``streams_events.csv``."""
    _write_rows(events, [f.name for f in fields(FallEvent)], path)
    LOG.debug("wrote events to %s", path)


def write_composition(rows: Iterable[CompositionRow], path: Path) -> None:
    """Write rows with the columns of ``streams_composition.csv``."""
    _write_rows(rows, [f.name for f in fields(CompositionRow)], path)
    LOG.debug("wrote composition to %s", path)


def write_submission(predictions: Iterable[Prediction], path: Path) -> None:
    """Write an official submission CSV (``stream_id,t_start,t_end,score,t_alarm``).

    Times are written with 3 decimals (the grid is 0.02 s), the score with 6
    significant digits after the point, and an empty ``t_alarm`` when unset.

    Raises:
        ValueError: if a prediction does not satisfy ``t_start < t_end``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["stream_id", "t_start", "t_end", "score", "t_alarm"])
        for pred in predictions:
            if not pred.t_start < pred.t_end:
                raise ValueError(f"t_start must be < t_end: {pred}")
            alarm = "" if pred.t_alarm is None else f"{pred.t_alarm:.3f}"
            writer.writerow(
                [
                    pred.stream_id,
                    f"{pred.t_start:.3f}",
                    f"{pred.t_end:.3f}",
                    f"{pred.score:.6f}",
                    alarm,
                ]
            )
            count += 1
    LOG.info("wrote %d predictions to %s", count, path)


def read_submission(path: Path) -> list[Prediction]:
    """Read a submission CSV written by ``write_submission`` (its inverse).

    An empty ``t_alarm`` cell becomes ``None``.

    Raises:
        FileNotFoundError: if ``path`` does not exist.
        KeyError: if a required column is missing.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    predictions = [
        Prediction(
            stream_id=row["stream_id"],
            t_start=float(row["t_start"]),
            t_end=float(row["t_end"]),
            score=float(row["score"]),
            t_alarm=float(row["t_alarm"]) if row["t_alarm"].strip() else None,
        )
        for row in _read_rows(path)
    ]
    LOG.info("read %d predictions from %s", len(predictions), path)
    return predictions
