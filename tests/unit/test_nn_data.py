"""Tests for the LSTM's random training crops."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from uwbfall.nn_data import CropDataset, StreamArrays


def _streams() -> list[StreamArrays]:
    x = np.arange(1000, dtype=np.float16)[:, None, None, None] * np.ones(
        (1, 3, 1, 4), dtype=np.float16
    )
    y = np.zeros(1000, dtype=np.float32)
    y[500:520] = 1.0
    return [StreamArrays("s0", x, y)]


def test_crop_dataset_shapes_and_alignment() -> None:
    data = CropDataset(_streams(), crop_frames=100, n_crops=8, pos_fraction=0.0, seed=0)
    assert len(data) == 8
    x, y = data[0]
    assert isinstance(x, torch.Tensor) and x.dtype == torch.float32
    assert x.shape == (100, 3, 1, 4)
    assert y.shape == (100,)
    # Frame value equals its index, so labels must line up with x.
    start = int(x[0, 0, 0, 0])
    expected = (torch.arange(start, start + 100) >= 500) & (
        torch.arange(start, start + 100) < 520
    )
    assert torch.equal(y.bool(), expected)


def test_crop_dataset_positive_crops_contain_falls() -> None:
    data = CropDataset(
        _streams(), crop_frames=100, n_crops=50, pos_fraction=1.0, seed=0
    )
    assert all(data[i][1].sum() > 0 for i in range(len(data)))


def test_crop_dataset_is_reproducible_per_epoch() -> None:
    a = CropDataset(_streams(), 100, 10, 0.5, seed=3)
    b = CropDataset(_streams(), 100, 10, 0.5, seed=3)
    assert all(torch.equal(a[i][0], b[i][0]) for i in range(10))
    b.set_epoch(1)
    assert not all(torch.equal(a[i][0], b[i][0]) for i in range(10))


def test_crop_dataset_rejects_short_streams() -> None:
    with pytest.raises(ValueError):
        CropDataset(_streams(), crop_frames=2000, n_crops=1, pos_fraction=0.0, seed=0)
