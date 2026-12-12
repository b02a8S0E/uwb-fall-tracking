"""Tests for the LSTM's data module, callbacks and chunked inference."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from uwbfall.models.lit import (
    CropEpochCallback,
    EpochLogCallback,
    FallDataModule,
    predict_stream,
)
from uwbfall.nn_data import StreamArrays


def _streams(n: int = 2, frames: int = 400) -> list[StreamArrays]:
    """Synthetic feature streams: label 1 where feature 0 shows a strong bump."""
    rng = np.random.default_rng(0)
    out = []
    for i in range(n):
        x = rng.normal(size=(frames, 6)).astype(np.float16)
        y = np.zeros(frames, dtype=np.float32)
        for start in (100, 300):
            x[start : start + 20, 0] += 4.0
            y[start : start + 20] = 1.0
        out.append(StreamArrays(f"s{i}", x, y))
    return out


def _datamodule() -> FallDataModule:
    return FallDataModule(
        _streams(),
        _streams(1),
        crop_frames=100,
        n_crops=32,
        pos_fraction=0.5,
        batch_size=8,
        seed=0,
        val_chunk_frames=100,
    )


class _WindowNet(torch.nn.Module):
    """One logit per step from a 5-step window of the features (reach +-2)."""

    def __init__(self, n_features: int) -> None:
        super().__init__()
        self.conv = torch.nn.Conv1d(n_features, 1, kernel_size=5, padding=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.conv(x.transpose(1, 2)).squeeze(1)
        return out


def test_datamodule_batches() -> None:
    dm = _datamodule()
    x, y = next(iter(dm.train_dataloader()))
    assert x.shape == (8, 100, 6)
    assert y.shape == (8, 100)
    val_batches = list(dm.val_dataloader())
    # 400 frames in chunks of 100 -> 4 chunks.
    assert sum(b[0].shape[0] for b in val_batches) == 4


def test_crop_epoch_callback_advances_epoch() -> None:
    dm = _datamodule()

    class _Trainer:
        current_epoch = 4
        datamodule = dm

    CropEpochCallback().on_train_epoch_start(_Trainer(), None)  # type: ignore[arg-type]
    assert dm.train_set.epoch == 4


def test_predict_stream_chunks_match_a_full_pass() -> None:
    torch.manual_seed(0)
    net = _WindowNet(6).eval()
    x = np.random.default_rng(1).normal(size=(500, 6)).astype(np.float16)
    with torch.no_grad():
        full = torch.sigmoid(net(torch.from_numpy(x.astype(np.float32))[None]))[0]
    chunked = predict_stream(net, x, chunk_frames=64, context_frames=20, device="cpu")
    assert chunked.shape == (500,)
    np.testing.assert_allclose(chunked, full.numpy(), atol=1e-6)


def test_predict_stream_rejects_bad_chunk() -> None:
    net = _WindowNet(6).eval()
    with pytest.raises(ValueError):
        predict_stream(net, np.zeros((10, 6), np.float16), 0, 0, "cpu")


def test_epoch_log_callback_reports_metrics(caplog: pytest.LogCaptureFixture) -> None:
    class _Trainer:
        current_epoch = 2
        max_epochs = 20
        callback_metrics = {
            "train_loss": torch.tensor(0.5),
            "val_ap": torch.tensor(0.25),
        }

    with caplog.at_level("INFO", logger="uwbfall.models.lit"):
        EpochLogCallback("fold_0").on_validation_epoch_end(_Trainer(), None)  # type: ignore[arg-type]
    assert "fold_0 epoch 3/20" in caplog.text
    assert "train_loss 0.5000" in caplog.text
    assert "val_ap 0.2500" in caplog.text
