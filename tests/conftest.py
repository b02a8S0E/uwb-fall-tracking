"""Shared pytest fixtures."""

from __future__ import annotations

import os
from pathlib import Path

# LightGBM (Homebrew libomp) and PyTorch (bundled libomp) load two different
# OpenMP runtimes. Using both with thread pools in one process deadlocks on
# macOS (seen in torch's CPU batch_norm after a LightGBM fit). The test suite
# runs both in one process, so OpenMP is limited to one thread here. This must
# happen before torch or lightgbm start their thread pools.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import pytest

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw"


@pytest.fixture
def raw_root() -> Path:
    """Root of the official challenge package."""
    return RAW
