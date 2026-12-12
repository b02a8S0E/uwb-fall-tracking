"""Tests for leave-subjects-out fold construction."""

from __future__ import annotations

import pytest

from uwbfall.folds import Fold, make_loso_folds, split_pool
from uwbfall.synth import PoolItem

FALL_SUBJECTS = [1, 2, 3, 5, 6, 7]
ADL_SUBJECTS = [4, 5, 6, 9, 10, 12]


def item(corpus_kind: str, subject: int, path: str) -> PoolItem:
    return PoolItem(
        kind=corpus_kind, path=path, label="x", subject=subject, n_frames=100
    )


def test_folds_pair_every_subject_once() -> None:
    folds = make_loso_folds(FALL_SUBJECTS, ADL_SUBJECTS, seed=0)
    assert [f.index for f in folds] == list(range(6))
    assert sorted(f.fall_subject for f in folds) == FALL_SUBJECTS
    assert sorted(f.adl_subject for f in folds) == ADL_SUBJECTS


def test_folds_are_deterministic_per_seed() -> None:
    assert make_loso_folds(FALL_SUBJECTS, ADL_SUBJECTS, seed=3) == make_loso_folds(
        FALL_SUBJECTS, ADL_SUBJECTS, seed=3
    )


def test_seed_changes_pairing() -> None:
    pairings = {
        tuple(f.adl_subject for f in make_loso_folds(FALL_SUBJECTS, ADL_SUBJECTS, s))
        for s in range(5)
    }
    assert len(pairings) > 1


def test_unequal_subject_counts_are_rejected() -> None:
    with pytest.raises(ValueError):
        make_loso_folds([1, 2], [4, 5, 6], seed=0)


def test_split_pool_holds_out_both_subjects() -> None:
    pool = [
        item("fall", 1, "falls/Dataset 1/Test_P1_1/Chute01_1.json"),
        item("other", 1, "falls/Dataset 1/Test_P1_1/Autre.json"),
        item("fall", 2, "falls/Dataset 1/Test_P1_2/Chute01_2.json"),
        item("adl", 4, "activities/Boire_4.json"),
        item("adl", 5, "activities/Boire_5.json"),
    ]
    train, holdout = split_pool(pool, Fold(index=0, fall_subject=1, adl_subject=5))
    assert {p.path for p in holdout} == {
        "falls/Dataset 1/Test_P1_1/Chute01_1.json",
        "falls/Dataset 1/Test_P1_1/Autre.json",
        "activities/Boire_5.json",
    }
    assert {p.path for p in train} == {
        "falls/Dataset 1/Test_P1_2/Chute01_2.json",
        "activities/Boire_4.json",
    }
