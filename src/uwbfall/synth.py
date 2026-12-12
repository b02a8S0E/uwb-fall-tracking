"""Build continuous streams from the source segments in ``data/raw/segments``.

Two steps, both following the organisers' generator (``scripts/build_streams.py``
and ``src/abc2027/streams.py``):

1. *Plan*: choose fall clips (random margins), ADL chunks and "other"
   recordings, shuffle them and pack them into streams of at most 30 min.
   This calls the official planner, so the statistics match the published
   streams.
2. *Render*: cut the planned pieces from the memory-mapped segment arrays and
   join them with the official 0.2 s crossfade. The fade never touches a fall
   interval. ``render_stream`` reproduces the published streams bit for bit
   (see ``tests/integration``).

Streams are rendered on demand rather than cached: one 30 min stream takes
about a second, while caching every CV fold would cost several GB each.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from uwbfall.io import (
    CompositionRow,
    FallEvent,
    corpus_subject,
    load_composition,
    load_events,
    segment_file,
)
from uwbfall.official import load_official

LOG = logging.getLogger(__name__)

RATE_HZ = 50.0
FADE_S = 0.2
# Official target density (configs/streams.yaml, target_falls_per_hour).
DENSITY_PER_HOUR = 57.1864


@dataclass(frozen=True)
class Segment:
    """One planned piece of a stream: a time span of one source recording."""

    kind: str
    path: str
    label: str
    source_t0: float
    source_t1: float
    dataset: str = ""
    event_t0: float | None = None
    event_t1: float | None = None
    fall_type: str = ""
    quality: str = ""
    needs_review: bool = False


@dataclass(frozen=True)
class PoolItem:
    """One whole source recording that the planner may draw from."""

    kind: str
    path: str
    label: str
    subject: int
    n_frames: int
    dataset: str = ""
    event_t0: float | None = None
    event_t1: float | None = None
    fall_type: str = ""
    quality: str = ""
    needs_review: bool = False


@dataclass
class RenderedStream:
    """CIR plus the ground truth and composition of a rendered stream."""

    stream_id: str
    cir: npt.NDArray[np.float32]
    events: list[FallEvent]
    composition: list[CompositionRow]


@dataclass(frozen=True)
class Block:
    """One cut piece of a source recording before splicing.

    ``event_a``/``event_b`` are the fall bounds in frames of this block (None
    for non-fall pieces). A transform that changes the block length must
    move them accordingly.
    """

    data: npt.NDArray[np.float32]
    event_a: int | None = None
    event_b: int | None = None


# (block, its planned segment, stream id, segment order) -> transformed block.
# Must be deterministic: streams are re-rendered on every load.
BlockTransform = Callable[[Block, Segment, str, int], Block]


def build_pool(raw_root: Path, split: str) -> list[PoolItem]:
    """Collect every source recording used by the published ``split`` streams.

    Fall timing comes from ``streams_events.csv`` (``source_t_start/end``),
    lengths from the segment arrays.
    """
    raw_root = Path(raw_root)
    events = {e.source_path: e for e in load_events(raw_root / "streams_events.csv")}
    segments_dir = raw_root / "segments"
    pool: list[PoolItem] = []
    seen: set[str] = set()
    for row in load_composition(raw_root / "streams_composition.csv"):
        if not row.stream_id.startswith(f"{split}_") or row.path in seen:
            continue
        seen.add(row.path)
        n_frames = int(
            np.load(segment_file(segments_dir, row.path), mmap_mode="r").shape[1]
        )
        _corpus, subject = corpus_subject(row.path)
        if row.kind == "fall":
            event = events[row.path]
            pool.append(
                PoolItem(
                    kind="fall",
                    path=row.path,
                    label=row.label,
                    subject=subject,
                    n_frames=n_frames,
                    dataset=row.dataset,
                    event_t0=event.source_t_start,
                    event_t1=event.source_t_end,
                    fall_type=event.fall_type,
                    quality=event.quality,
                    needs_review=event.needs_review,
                )
            )
        else:
            pool.append(
                PoolItem(
                    kind=row.kind,
                    path=row.path,
                    label=row.label,
                    subject=subject,
                    n_frames=n_frames,
                    dataset=row.dataset,
                )
            )
    LOG.info("pool for %s: %d recordings", split, len(pool))
    return pool


def _official_rows(
    pool: Sequence[PoolItem], rate_hz: float
) -> dict[str, list[dict[str, Any]]]:
    """Convert pool items into the row dicts the official planner expects."""
    falls: list[dict[str, Any]] = []
    adl: list[dict[str, Any]] = []
    others: list[dict[str, Any]] = []
    for item in pool:
        seconds = item.n_frames / rate_hz
        if item.kind == "fall":
            falls.append(
                {
                    "path": item.path,
                    "t_start": item.event_t0,
                    "t_end": item.event_t1,
                    "t_last": seconds,
                    "quality": item.quality,
                    "needs_review": str(item.needs_review).lower(),
                    "fall_type": item.fall_type,
                    "dataset": item.dataset,
                }
            )
        elif item.kind == "adl":
            adl.append({"path": item.path, "label": item.label, "duration_s": seconds})
        else:
            position = item.dataset.removeprefix("Dataset ").strip()
            others.append(
                {
                    "path": item.path,
                    "label": item.label,
                    "position": position,
                    "duration_s": seconds,
                }
            )
    return {"falls": falls, "adl": adl, "others": others}


def plan_streams(
    pool: Sequence[PoolItem],
    raw_root: Path,
    rng: np.random.Generator,
    density_per_hour: float = DENSITY_PER_HOUR,
    split_rule: str = "train",
    rate_hz: float = RATE_HZ,
) -> list[list[Segment]]:
    """Plan streams from ``pool`` with the official planner.

    ``split_rule`` picks the official per-split settings (how often each ADL
    file is reused). If the pool holds too little ADL for ``density_per_hour``
    the planner uses all of it and the density ends up higher.
    """
    official = load_official("streams", raw_root)
    rows = _official_rows(pool, rate_hz)
    bundle = official.prepare_split(
        split_rule, rows["falls"], rows["adl"], rows["others"], rng=rng
    )
    plan = official.finish_plan(bundle, density_per_hour)
    LOG.info(
        "planned %d streams, %.2f h, %.1f falls/h",
        len(plan.streams),
        plan.duration / 3600.0,
        plan.density_per_hour,
    )
    return [
        [
            Segment(
                kind=s.kind,
                path=s.path,
                label=s.label,
                source_t0=s.source_t0,
                source_t1=s.source_t1,
                dataset=s.dataset,
                event_t0=s.event_t0,
                event_t1=s.event_t1,
                fall_type=s.fall_type,
                quality=s.quality,
                needs_review=bool(s.needs_review),
            )
            for s in stream.segments
        ]
        for stream in plan.streams
    ]


def save_plans(plans: Mapping[str, Sequence[Segment]], path: Path) -> None:
    """Write planned streams (stream id -> segments) as JSON.

    JSON floats keep full precision, so a saved plan renders exactly.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {sid: [asdict(s) for s in segments] for sid, segments in plans.items()}
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    LOG.debug("saved %d stream plans to %s", len(plans), path)


def load_plans(path: Path) -> dict[str, list[Segment]]:
    """Read plans written by ``save_plans``."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return {sid: [Segment(**s) for s in segments] for sid, segments in payload.items()}


def segments_from_plan(
    composition: Sequence[CompositionRow],
    events: Sequence[FallEvent],
    rate_hz: float = RATE_HZ,
) -> list[Segment]:
    """Rebuild the planned segments of a published stream from its CSV rows.

    The CSV keeps source times to 3 decimals, which can land exactly on half a
    frame (e.g. 11.33 s = frame 566.5) and then round differently from the
    organisers' unrounded value. The frame-exact span is recovered instead:
    the block length is the difference of the stream frame indices, and for a
    fall the first source frame follows from where its event lands.
    """
    by_id = {e.event_id: e for e in events}
    segments = []
    for row in composition:
        event = by_id.get(row.segment_id) if row.kind == "fall" else None
        n_frames = int(round(row.t_end * rate_hz)) - int(round(row.t_start * rate_hz))
        if event is not None:
            # event frame in stream = origin + event frame in source - i0
            i0 = (
                int(round(row.t_start * rate_hz))
                + int(round(event.source_t_start * rate_hz))
                - int(round(event.t_start * rate_hz))
            )
        else:
            i0 = int(round(row.source_t0 * rate_hz))
        segments.append(
            Segment(
                kind=row.kind,
                path=row.path,
                label=row.label,
                source_t0=i0 / rate_hz,
                source_t1=(i0 + n_frames) / rate_hz,
                dataset=row.dataset,
                event_t0=event.source_t_start if event else None,
                event_t1=event.source_t_end if event else None,
                fall_type=event.fall_type if event else "",
                quality=event.quality if event else "",
                needs_review=event.needs_review if event else False,
            )
        )
    return segments


def render_stream(
    segments: Sequence[Segment],
    segments_dir: Path,
    stream_id: str,
    rate_hz: float = RATE_HZ,
    fade_s: float = FADE_S,
    transform: BlockTransform | None = None,
) -> RenderedStream:
    """Cut and join ``segments`` exactly like ``build_streams._write_stream``.

    Each piece is cross-faded linearly into the tail of the previous one. The
    fade is shortened so that it never reaches into a fall: not before the
    onset of an incoming fall, and not back over the end of the last fall.

    ``transform`` is applied to every cut block before the crossfade; with
    None the output is bit-exact with the official generator.

    Raises:
        ValueError: if ``segments`` is empty.
        FileNotFoundError: if a segment array is missing.
    """
    if not segments:
        raise ValueError("cannot render an empty plan")
    step = 1.0 / rate_hz
    fade_n = int(round(fade_s * rate_hz))
    arrays: dict[str, npt.NDArray[np.float32]] = {}
    chunks: list[npt.NDArray[np.float32]] = []
    events: list[FallEvent] = []
    composition: list[CompositionRow] = []
    cursor = 0
    last_event_end = -1
    for order, segment in enumerate(segments):
        if segment.path not in arrays:
            arrays[segment.path] = np.load(
                segment_file(segments_dir, segment.path), mmap_mode="r"
            )
        source = arrays[segment.path]
        # Same rounding as the official _slice (np.round, half to even).
        i0 = int(np.clip(np.round(segment.source_t0 / step), 0, source.shape[1] - 1))
        i1 = int(np.clip(np.round(segment.source_t1 / step), i0 + 1, source.shape[1]))
        block = np.array(source[:, i0:i1], dtype=np.float32)
        event_a = (
            int(np.round(segment.event_t0 / step)) - i0
            if segment.event_t0 is not None
            else None
        )
        event_b = (
            int(np.round(segment.event_t1 / step)) - i0
            if segment.event_t1 is not None
            else None
        )
        piece = Block(block, event_a, event_b)
        if transform is not None:
            piece = transform(piece, segment, stream_id, order)
        block = piece.data

        blend = 0
        if chunks:
            # Frames of the incoming block before its fall onset may be blended.
            protect = block.shape[1]
            if piece.event_a is not None:
                protect = max(0, piece.event_a)
            # Frames after the previous fall's end may be blended.
            tail_room = cursor - last_event_end
            blend = min(
                fade_n, block.shape[1], chunks[-1].shape[1], protect, max(tail_room, 0)
            )
            if blend > 0:
                weight = np.linspace(0.0, 1.0, blend, dtype=np.float32)[None, :, None]
                head = chunks[-1][:, -blend:]
                chunks[-1][:, -blend:] = (
                    head * (1.0 - weight) + block[:, :blend] * weight
                )
        origin = cursor - blend
        if block.shape[1] > blend:
            chunks.append(np.array(block[:, blend:], dtype=np.float32))
        cursor = origin + block.shape[1]

        segment_id = f"{stream_id}_{order:04d}"
        composition.append(
            CompositionRow(
                stream_id=stream_id,
                segment_id=segment_id,
                kind=segment.kind,
                path=segment.path,
                label=segment.label,
                dataset=segment.dataset,
                t_start=round(origin * step, 3),
                t_end=round(cursor * step, 3),
                source_t0=segment.source_t0,
                source_t1=segment.source_t1,
            )
        )
        if (
            segment.kind == "fall"
            and segment.event_t0 is not None
            and segment.event_t1 is not None
            and piece.event_a is not None
            and piece.event_b is not None
        ):
            stream_a = origin + piece.event_a
            stream_b = origin + piece.event_b
            last_event_end = max(last_event_end, stream_b)
            events.append(
                FallEvent(
                    stream_id=stream_id,
                    event_id=segment_id,
                    t_start=round(stream_a * step, 3),
                    t_end=round(stream_b * step, 3),
                    fall_type=segment.fall_type,
                    ignore=False,
                    quality=segment.quality,
                    needs_review=segment.needs_review,
                    source_path=segment.path,
                    source_t_start=segment.event_t0,
                    source_t_end=segment.event_t1,
                    dataset=segment.dataset,
                )
            )
    cir = np.concatenate(chunks, axis=1)
    LOG.debug("rendered %s: %d frames, %d falls", stream_id, cir.shape[1], len(events))
    return RenderedStream(
        stream_id=stream_id, cir=cir, events=events, composition=composition
    )
