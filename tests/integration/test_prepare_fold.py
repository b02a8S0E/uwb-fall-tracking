"""Integration test: writing one leave-subjects-out fold from the real segments."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from uwbfall.folds import Fold, prepare_fold
from uwbfall.io import corpus_subject, load_composition, load_events
from uwbfall.synth import build_pool, load_plans, render_stream


@pytest.fixture(scope="module")
def fold_dir(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, dict[str, object]]:
    raw = Path(__file__).resolve().parents[2] / "data" / "raw"
    if not (raw / "streams_events.csv").is_file():
        pytest.skip("challenge package not found under data/raw")
    out = tmp_path_factory.mktemp("folds")
    pool = build_pool(raw, split="train")
    summary = prepare_fold(pool, Fold(0, 3, 9), raw, out, seed=11)
    return out / "fold_0", summary


def test_fold_files_exist(fold_dir: tuple[Path, dict[str, object]]) -> None:
    folder, _summary = fold_dir
    for part in ("train", "holdout"):
        for name in ("plans.json", "events.csv", "composition.csv", "streams.json"):
            assert (folder / part / name).is_file()


def test_holdout_has_only_held_out_subjects(
    fold_dir: tuple[Path, dict[str, object]],
) -> None:
    folder, _summary = fold_dir
    held = {
        corpus_subject(r.path)
        for r in load_composition(folder / "holdout" / "composition.csv")
    }
    train = {
        corpus_subject(r.path)
        for r in load_composition(folder / "train" / "composition.csv")
    }
    assert held == {("fall", 3), ("adl", 9)}
    assert not held & train


def test_events_match_rendered_plan(fold_dir: tuple[Path, dict[str, object]]) -> None:
    folder, _summary = fold_dir
    raw = Path(__file__).resolve().parents[2] / "data" / "raw"
    plans = load_plans(folder / "holdout" / "plans.json")
    events = load_events(folder / "holdout" / "events.csv")
    durations = json.loads((folder / "holdout" / "streams.json").read_text())
    assert set(durations) == set(plans)
    sid = sorted(plans)[0]
    rendered = render_stream(plans[sid], raw / "segments", sid)
    assert rendered.cir.shape[1] / 50.0 == pytest.approx(durations[sid])
    assert rendered.events == [e for e in events if e.stream_id == sid]


def test_summary_counts(fold_dir: tuple[Path, dict[str, object]]) -> None:
    folder, summary = fold_dir
    holdout = summary["holdout"]
    assert isinstance(holdout, dict)
    n_events = len(load_events(folder / "holdout" / "events.csv"))
    assert holdout["falls"] == n_events
    assert 0 < holdout["falls_evaluable"] <= n_events
    assert 40.0 <= holdout["falls_per_hour"] <= 90.0
