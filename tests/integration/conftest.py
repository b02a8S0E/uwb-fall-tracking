"""Integration tests need the unpacked challenge package under data/raw/."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _require_raw(raw_root: Path) -> None:
    """Skip every integration test when the challenge package is missing."""
    if not (raw_root / "streams_events.csv").is_file():
        pytest.skip("challenge package not found under data/raw")


@pytest.fixture
def linked_raw(tmp_path: Path, raw_root: Path) -> Path:
    """``tmp/data/raw`` whose entries are symlinks to every entry of data/raw.

    The real segments, CSVs and official code are read through the links, while
    anything derived stays in the temporary tree. Nothing is ever written into
    data/raw.
    """
    linked = tmp_path / "data" / "raw"
    linked.mkdir(parents=True)
    for entry in sorted(raw_root.iterdir()):
        (linked / entry.name).symlink_to(entry.resolve())
    return linked
