"""Tests for rendering streams from source segments (official splice rules)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from uwbfall.synth import Block, Segment, render_stream

RATE = 50.0
ADL_A = "activities/A_1.json"
ADL_B = "activities/B_2.json"
FALL = "falls/Dataset 1/Test_P1_1/Chute01_1.json"


@pytest.fixture
def segments_dir(tmp_path: Path) -> Path:
    """Three constant-valued source recordings so blends are easy to check."""
    for name, value, frames in (
        (ADL_A, 1.0, 100),
        (ADL_B, 3.0, 100),
        (FALL, 5.0, 500),
    ):
        array = np.full((3, frames, 4), value, dtype=np.float32)
        np.save(tmp_path / (name.replace("/", "__") + ".npy"), array)
    return tmp_path


def adl(path: str, t0: float, t1: float) -> Segment:
    return Segment(kind="adl", path=path, label="x", source_t0=t0, source_t1=t1)


def fall(t0: float, t1: float, e0: float, e1: float) -> Segment:
    return Segment(
        kind="fall",
        path=FALL,
        label="Chute01",
        dataset="Dataset 1",
        source_t0=t0,
        source_t1=t1,
        event_t0=e0,
        event_t1=e1,
        fall_type="Chute01",
        quality="normal",
    )


def test_two_adl_segments_are_crossfaded(segments_dir: Path) -> None:
    out = render_stream([adl(ADL_A, 0, 1), adl(ADL_B, 0, 1)], segments_dir, "s_00")
    assert out.cir.shape == (3, 90, 4)  # 50 + 50 - 10 fade frames
    np.testing.assert_allclose(out.cir[:, :40], 1.0)
    ramp = 1.0 + 2.0 * np.linspace(0.0, 1.0, 10)
    np.testing.assert_allclose(out.cir[0, 40:50, 0], ramp, rtol=1e-6)
    np.testing.assert_allclose(out.cir[:, 50:], 3.0)
    assert [row.t_start for row in out.composition] == pytest.approx([0.0, 0.8])
    assert [row.t_end for row in out.composition] == pytest.approx([1.0, 1.8])
    assert out.events == []


def test_fade_never_reaches_into_fall_onset(segments_dir: Path) -> None:
    # The event starts 5 frames into the fall block, so only 5 frames blend.
    out = render_stream([adl(ADL_A, 0, 1), fall(2.0, 4.0, 2.1, 3.0)], segments_dir, "s")
    assert out.cir.shape[1] == 145
    (event,) = out.events
    assert event.t_start == pytest.approx(1.0)
    assert event.t_end == pytest.approx(1.9)
    assert event.event_id == "s_0001"
    assert event.source_t_start == pytest.approx(2.1)
    np.testing.assert_allclose(out.cir[:, 50:95], 5.0)


def test_fade_never_reaches_back_into_fall(segments_dir: Path) -> None:
    # The fall ends 5 frames before its block ends, so the next fade is 5 frames.
    segments = [adl(ADL_A, 0, 1), fall(2.0, 3.1, 2.1, 3.0), adl(ADL_B, 0, 1)]
    out = render_stream(segments, segments_dir, "s")
    assert out.cir.shape[1] == 145
    np.testing.assert_allclose(out.cir[:, 50:95], 5.0)
    assert out.composition[2].t_start == pytest.approx(1.9)


def test_render_rejects_empty_plan(segments_dir: Path) -> None:
    with pytest.raises(ValueError):
        render_stream([], segments_dir, "s")


def test_render_missing_segment_file(segments_dir: Path) -> None:
    with pytest.raises(FileNotFoundError):
        render_stream([adl("activities/Nope_3.json", 0, 1)], segments_dir, "s")


def _identity(block: Block, _segment: Segment, _sid: str, _order: int) -> Block:
    return block


def _double_fall(block: Block, segment: Segment, _sid: str, _order: int) -> Block:
    """Stretch a fall block x2 by repeating frames; leave ADL untouched."""
    if segment.kind != "fall":
        return block
    assert block.event_a is not None and block.event_b is not None
    return Block(np.repeat(block.data, 2, axis=1), block.event_a * 2, block.event_b * 2)


def test_identity_transform_is_bit_exact(segments_dir: Path) -> None:
    segments = [adl(ADL_A, 0, 1), fall(2.0, 3.1, 2.1, 3.0), adl(ADL_B, 0, 1)]
    plain = render_stream(segments, segments_dir, "s")
    hooked = render_stream(segments, segments_dir, "s", transform=_identity)
    np.testing.assert_array_equal(plain.cir, hooked.cir)
    assert plain.events == hooked.events
    assert plain.composition == hooked.composition


def test_transform_gets_block_event_frames(segments_dir: Path) -> None:
    seen: list[tuple[str, int | None, int | None, int]] = []

    def spy(block: Block, segment: Segment, sid: str, order: int) -> Block:
        seen.append((segment.kind, block.event_a, block.event_b, order))
        return block

    segments = [adl(ADL_A, 0, 1), fall(2.0, 4.0, 2.1, 3.0)]
    render_stream(segments, segments_dir, "s", transform=spy)
    assert seen == [("adl", None, None, 0), ("fall", 5, 50, 1)]


def test_stretched_fall_moves_events_and_fade_protection(segments_dir: Path) -> None:
    # Fall block 100 frames (event 5..50) becomes 200 frames (event 10..100).
    # The fade may use at most the 10 frames before the new onset.
    out = render_stream(
        [adl(ADL_A, 0, 1), fall(2.0, 4.0, 2.1, 3.0)],
        segments_dir,
        "s",
        transform=_double_fall,
    )
    assert out.cir.shape[1] == 50 + 200 - 10
    (event,) = out.events
    assert event.t_start == pytest.approx(1.0)  # (40 + 10) / 50
    assert event.t_end == pytest.approx(2.8)  # (40 + 100) / 50
    np.testing.assert_allclose(out.cir[:, 50:140], 5.0)  # fall frames unblended
