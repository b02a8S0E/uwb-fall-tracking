"""Integration tests against the official challenge package under data/raw/.

These check that our loaders, renderer, planner and evaluator wrapper agree
with the organisers' files and code.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from uwbfall.evaluate import (
    evaluate_files,
    evaluate_predictions,
    run_official_cli,
    stream_durations,
)
from uwbfall.io import (
    Prediction,
    load_composition,
    load_events,
    load_stream,
    stream_paths,
)
from uwbfall.official import load_official
from uwbfall.synth import build_pool, plan_streams, render_stream, segments_from_plan


def test_official_modules_load(raw_root: Path) -> None:
    evaluate = load_official("evaluate", raw_root)
    streams = load_official("streams", raw_root)
    assert evaluate.PRIMARY_THETA == 0.3
    assert streams.FADE_S == 0.2


def test_events_and_streams_agree(raw_root: Path) -> None:
    events = load_events(raw_root / "streams_events.csv")
    # The unlabeled test streams (streams/test) have no events.
    paths = stream_paths(raw_root / "streams", splits=("train", "val"))
    assert len(events) == 478
    assert len(paths) == 18
    assert {e.stream_id for e in events} == set(paths)


STREAM_IDS = [f"train_{i:02d}" for i in range(13)] + [f"val_{i:02d}" for i in range(5)]


@pytest.mark.parametrize("stream_id", STREAM_IDS)
def test_render_reproduces_official_stream(raw_root: Path, stream_id: str) -> None:
    """Our renderer rebuilds every published stream from its composition.

    The composition CSV keeps 3 decimals; an ADL start of exactly half a
    frame (e.g. 57.170 s = frame 2858.5) cannot be resolved from it. Frames
    may differ only inside such a segment or in the fade just before it.
    Everything else, including every fall and the stream length, is exact.
    """
    composition = [
        r
        for r in load_composition(raw_root / "streams_composition.csv")
        if r.stream_id == stream_id
    ]
    events = [
        e
        for e in load_events(raw_root / "streams_events.csv")
        if e.stream_id == stream_id
    ]
    rendered = render_stream(
        segments_from_plan(composition, events), raw_root / "segments", stream_id
    )
    split, index = stream_id.split("_")
    official = load_stream(raw_root / "streams" / split / f"stream_{index}.h5")
    assert rendered.cir.shape == official.cir.shape
    assert [(e.t_start, e.t_end) for e in rendered.events] == pytest.approx(
        [(e.t_start, e.t_end) for e in events]
    )

    ambiguous = np.zeros(official.cir.shape[1], dtype=bool)
    for row in composition:
        half_frame = abs((row.source_t0 * 50.0) % 1.0 - 0.5) < 1e-6
        if row.kind != "fall" and half_frame:
            first = int(round(row.t_start * 50.0)) - 10  # 0.2 s fade before it
            ambiguous[max(first, 0) : int(round(row.t_end * 50.0))] = True
    differs = np.any(rendered.cir != official.cir, axis=(0, 2))
    assert not np.any(differs & ~ambiguous)
    for event in events:
        a, b = int(round(event.t_start * 50.0)), int(round(event.t_end * 50.0))
        np.testing.assert_array_equal(rendered.cir[:, a:b], official.cir[:, a:b])


def test_build_pool_train(raw_root: Path) -> None:
    pool = build_pool(raw_root, split="train")
    kinds = Counter(p.kind for p in pool)
    assert kinds["fall"] == 359
    assert {p.subject for p in pool if p.kind in {"fall", "other"}} == {
        1,
        2,
        3,
        5,
        6,
        7,
    }
    assert {p.subject for p in pool if p.kind == "adl"} == {4, 5, 6, 9, 10, 12}
    assert all(p.n_frames > 0 for p in pool)
    falls = [p for p in pool if p.kind == "fall"]
    assert all(p.event_t0 is not None and p.event_t1 is not None for p in falls)


def test_plan_streams_uses_every_fall_once(raw_root: Path) -> None:
    pool = build_pool(raw_root, split="val")
    plans = plan_streams(pool, raw_root, rng=np.random.default_rng(0))
    falls = [s.path for plan in plans for s in plan if s.kind == "fall"]
    assert sorted(falls) == sorted(p.path for p in pool if p.kind == "fall")
    hours = sum(s.source_t1 - s.source_t0 for plan in plans for s in plan) / 3600
    assert 40.0 <= len(falls) / hours <= 70.0


def test_evaluator_wrapper_matches_cli(raw_root: Path, tmp_path: Path) -> None:
    """In-process scoring equals the official CLI on the sample submission."""
    durations = stream_durations(raw_root / "streams" / "val", raw_root)
    report = evaluate_files(
        raw_root / "streams_events.csv",
        raw_root / "sample_submission.csv",
        durations,
        raw_root,
    )
    cli = run_official_cli(
        raw_root / "sample_submission.csv",
        raw_root,
        raw_root / "streams" / "val",
        tmp_path / "report.json",
    )
    assert report["ranking_score"] == cli["ranking_score"]
    # README: energy baseline with --ignore-flagged has F1 mean 0.315.
    assert report["ranking_score"]["f1_mean"] == pytest.approx(0.315, abs=5e-4)
    assert json.loads((tmp_path / "report.json").read_text())["theta"] == 0.3


def test_evaluate_predictions_perfect_score(raw_root: Path) -> None:
    """Ground truth submitted as predictions scores F1 = 1 under --ignore-flagged."""
    events = [
        e
        for e in load_events(raw_root / "streams_events.csv")
        if e.stream_id.startswith("val_")
    ]
    durations = stream_durations(raw_root / "streams" / "val", raw_root)
    preds = [Prediction(e.stream_id, e.t_start, e.t_end, 1.0) for e in events]
    report = evaluate_predictions(preds, events, durations, raw_root)
    assert report["ranking_score"]["f1_mean"] == pytest.approx(1.0)
    assert report["by_theta"]["0.3"]["fp"] == 0


def test_tune_postprocess_finds_perfect_setting(raw_root: Path) -> None:
    """Curves that are high exactly on the falls tune to F1 = 1."""
    from uwbfall.postprocess import tune_postprocess

    events = [e for e in load_events(raw_root / "streams_events.csv")
              if e.stream_id == "val_04"]  # fmt: skip
    duration = 15570 / 50.0
    times = np.arange(0.0, duration, 0.2)
    probs = np.full(times.size, 0.1)
    for e in events:
        probs[(times >= e.t_start) & (times < e.t_end)] = 0.9
    best, f1, table = tune_postprocess(
        {"val_04": (times, probs)},
        events,
        {"val_04": duration},
        {"t_high": [0.5, 0.95], "low_ratio": [1.0]},
        hop_s=0.2,
        raw_root=raw_root,
    )
    assert f1 == pytest.approx(1.0)
    assert best.t_high == 0.5
    assert len(table) == 2
