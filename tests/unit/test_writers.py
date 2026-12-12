"""Round trips for the CSV/JSON writers (events, composition, plans, submissions)."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from uwbfall.io import (
    CompositionRow,
    FallEvent,
    Prediction,
    load_composition,
    load_events,
    write_composition,
    write_events,
    write_submission,
)
from uwbfall.synth import Segment, load_plans, save_plans


def _event(stream_id: str = "f0-holdout_00", flagged: bool = False) -> FallEvent:
    return FallEvent(
        stream_id=stream_id,
        event_id=f"{stream_id}_0003",
        t_start=12.34,
        t_end=14.02,
        fall_type="Chute02",
        ignore=False,
        quality="low" if flagged else "normal",
        needs_review=False,
        source_path="falls/Dataset 2/Test_P2_5/Chute02_9.json",
        source_t_start=4.123456789,
        source_t_end=5.8,
        dataset="Dataset 2",
    )


def test_events_round_trip(tmp_path: Path) -> None:
    events = [_event(), _event("f0-holdout_01", flagged=True)]
    write_events(events, tmp_path / "events.csv")
    assert load_events(tmp_path / "events.csv") == events


def test_written_events_have_official_columns(tmp_path: Path) -> None:
    write_events([_event()], tmp_path / "events.csv")
    with (tmp_path / "events.csv").open(encoding="utf-8") as handle:
        header = next(csv.reader(handle))
    assert header == [
        "stream_id", "event_id", "t_start", "t_end", "fall_type", "ignore",
        "quality", "needs_review", "source_path", "source_t_start",
        "source_t_end", "dataset",
    ]  # fmt: skip


def test_composition_round_trip(tmp_path: Path) -> None:
    rows = [
        CompositionRow(
            stream_id="s_00",
            segment_id="s_00_0000",
            kind="adl",
            path="activities/Boire_4.json",
            label="Boire",
            dataset="",
            t_start=0.0,
            t_end=10.94,
            source_t0=144.84512345,
            source_t1=155.778,
        )
    ]
    write_composition(rows, tmp_path / "comp.csv")
    assert load_composition(tmp_path / "comp.csv") == rows


def test_submission_format(tmp_path: Path) -> None:
    preds = [
        Prediction("val_00", 1.0, 2.5, 0.9, t_alarm=1.2),
        Prediction("val_01", 3.0, 4.0, 0.1),
    ]
    write_submission(preds, tmp_path / "sub.csv")
    with (tmp_path / "sub.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0]) == ["stream_id", "t_start", "t_end", "score", "t_alarm"]
    assert rows[0]["t_alarm"] == "1.200"
    assert rows[1]["t_alarm"] == ""
    assert float(rows[0]["score"]) == pytest.approx(0.9)


def test_submission_rejects_bad_interval(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        write_submission([Prediction("val_00", 2.0, 2.0, 1.0)], tmp_path / "s.csv")


def test_plans_round_trip_keep_full_precision(tmp_path: Path) -> None:
    plans = {
        "f1-train_00": [
            Segment("adl", "activities/Boire_4.json", "Boire", 1.0 / 3.0, 9.87654321),
            Segment(
                "fall",
                "falls/Dataset 1/Test_P1_1/Chute01_1.json",
                "Chute01",
                0.5,
                12.25,
                dataset="Dataset 1",
                event_t0=3.1,
                event_t1=4.9,
                fall_type="Chute01",
                quality="low",
                needs_review=True,
            ),
        ]
    }
    save_plans(plans, tmp_path / "plans.json")
    assert load_plans(tmp_path / "plans.json") == plans
