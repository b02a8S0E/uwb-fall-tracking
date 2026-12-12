"""Tests for loading streams, events, composition and subject IDs."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from uwbfall.io import (
    corpus_subject,
    load_composition,
    load_events,
    load_stream,
    segment_file,
    stream_paths,
)

EVENTS_CSV = (
    "stream_id,event_id,t_start,t_end,fall_type,ignore,quality,needs_review,"
    "source_path,source_t_start,source_t_end,dataset\n"
    "train_00,train_00_0017,193.520,195.580,Chute03,false,normal,false,"
    "falls/Dataset 3/Test_P3_3/Chute03_152.json,4.500,6.560,Dataset 3\n"
    "val_01,val_01_0005,45.200,46.440,Chute02,false,low,true,"
    "falls/Dataset 3/Test_P3_8/Chute02_271.json,4.860,6.100,Dataset 3\n"
)

COMPOSITION_CSV = (
    "stream_id,segment_id,kind,path,label,dataset,t_start,t_end,source_t0,source_t1\n"
    "train_00,train_00_0000,adl,activities/Faire_pates_9.json,Faire_pates,,"
    "0.000,10.940,144.845,155.778\n"
)


def test_load_events_parses_types(tmp_path: Path) -> None:
    path = tmp_path / "events.csv"
    path.write_text(EVENTS_CSV, encoding="utf-8")
    events = load_events(path)
    assert len(events) == 2
    first, second = events
    assert first.stream_id == "train_00"
    assert first.t_start == pytest.approx(193.52)
    assert first.t_end == pytest.approx(195.58)
    assert first.fall_type == "Chute03"
    assert first.ignore is False
    assert first.flagged is False
    assert second.quality == "low"
    assert second.needs_review is True
    assert second.flagged is True


def test_flagged_by_needs_review_only(tmp_path: Path) -> None:
    path = tmp_path / "events.csv"
    path.write_text(EVENTS_CSV.replace("low,true", "normal,true"), encoding="utf-8")
    assert load_events(path)[1].flagged is True


def test_load_composition(tmp_path: Path) -> None:
    path = tmp_path / "comp.csv"
    path.write_text(COMPOSITION_CSV, encoding="utf-8")
    (row,) = load_composition(path)
    assert row.kind == "adl"
    assert row.path == "activities/Faire_pates_9.json"
    assert row.dataset == ""
    assert row.t_end == pytest.approx(10.94)
    assert row.source_t0 == pytest.approx(144.845)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("falls/Dataset 3/Test_P3_3/Chute03_152.json", ("fall", 3)),
        ("falls/Dataset 1/Test_P1_9/Autre9.json", ("fall", 9)),
        ("falls/Dataset 3/Test_P3_2/Emtpy_00000000000.json", ("fall", 2)),
        ("activities/Faire_pates_9.json", ("adl", 9)),
        ("activities/Enfiler_une_veste_12.json", ("adl", 12)),
        ("activities/Boire_0.json", ("adl", 0)),
    ],
)
def test_corpus_subject(source: str, expected: tuple[str, int]) -> None:
    assert corpus_subject(source) == expected


def test_corpus_subject_rejects_unknown_path() -> None:
    with pytest.raises(ValueError):
        corpus_subject("somewhere/else.json")


def test_segment_file_maps_slashes(tmp_path: Path) -> None:
    got = segment_file(tmp_path, "falls/Dataset 1/Test_P1_1/Chute01_1.json")
    assert got == tmp_path / "falls__Dataset 1__Test_P1_1__Chute01_1.json.npy"


def _write_h5(path: Path, n_frames: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.create_dataset(
            "cir",
            data=np.arange(3 * n_frames * 4, dtype=np.float32).reshape(3, n_frames, 4),
        )
        handle.create_dataset("t", data=np.arange(n_frames) * 0.02)
        handle.create_dataset("radar_serials", data=np.array([1, 2, 3], dtype=np.int32))


def test_stream_paths_uses_official_ids(tmp_path: Path) -> None:
    _write_h5(tmp_path / "train" / "stream_00.h5", 5)
    _write_h5(tmp_path / "train" / "stream_12.h5", 5)
    _write_h5(tmp_path / "val" / "stream_03.h5", 5)
    paths = stream_paths(tmp_path)
    assert sorted(paths) == ["train_00", "train_12", "val_03"]
    assert paths["val_03"] == tmp_path / "val" / "stream_03.h5"


def test_stream_paths_single_split(tmp_path: Path) -> None:
    _write_h5(tmp_path / "val" / "stream_01.h5", 5)
    assert list(stream_paths(tmp_path, splits=("val",))) == ["val_01"]


def test_load_stream_full_and_slice(tmp_path: Path) -> None:
    path = tmp_path / "val" / "stream_00.h5"
    _write_h5(path, 10)
    stream = load_stream(path)
    assert stream.stream_id == "val_00"
    assert stream.cir.shape == (3, 10, 4)
    assert stream.serials == (1, 2, 3)
    assert stream.duration_s == pytest.approx(0.2)
    part = load_stream(path, start=2, stop=5)
    np.testing.assert_array_equal(part.cir, stream.cir[:, 2:5])


def test_load_stream_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_stream(tmp_path / "train" / "stream_00.h5")


def test_segment_file_flattens_the_source_path(tmp_path: Path) -> None:
    p = "activities/sub/x_1.json"
    assert segment_file(tmp_path, p) == tmp_path / "activities__sub__x_1.json.npy"


def test_read_submission_roundtrip(tmp_path: Path) -> None:
    from uwbfall.io import Prediction, read_submission, write_submission

    preds = [
        Prediction("a_00", 1.5, 3.25, 0.8, 1.5),
        Prediction("a_00", 10.0, 12.0, 0.123457, None),
    ]
    path = tmp_path / "sub.csv"
    write_submission(preds, path)
    assert read_submission(path) == preds
