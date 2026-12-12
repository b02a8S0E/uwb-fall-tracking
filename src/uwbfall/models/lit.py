"""Lightning helpers for the feature LSTM: data module, callbacks, inference.

- ``FallDataModule``: random training crops (``CropDataset``) and
  consecutive validation chunks of the held-back streams.
- ``CropEpochCallback``: new random crops every epoch.
- ``EpochLogCallback``: one log line per epoch.
- ``predict_stream``: chunked inference over a whole stream with context on
  both sides of every chunk, so chunk borders do not matter.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import lightning as L
import numpy as np
import numpy.typing as npt
import torch
from torch.utils.data import DataLoader, Dataset

from uwbfall.nn_data import CropDataset, StreamArrays

LOG = logging.getLogger(__name__)

Batch = tuple[torch.Tensor, torch.Tensor]


class ChunkDataset(Dataset[Batch]):
    """Consecutive chunks of every stream; a final partial chunk is end-aligned."""

    def __init__(self, streams: Sequence[StreamArrays], chunk_frames: int) -> None:
        self.streams = list(streams)
        self.chunk = chunk_frames
        self.index: list[tuple[int, int]] = []
        for k, stream in enumerate(self.streams):
            n = stream.x.shape[0]
            if n < chunk_frames:
                continue
            starts = list(range(0, n - chunk_frames + 1, chunk_frames))
            if starts[-1] + chunk_frames < n:
                starts.append(n - chunk_frames)
            self.index += [(k, s) for s in starts]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> Batch:
        k, start = self.index[i]
        stream = self.streams[k]
        x = torch.from_numpy(stream.x[start : start + self.chunk].astype(np.float32))
        y = torch.from_numpy(stream.y[start : start + self.chunk].copy())
        return x, y


class FallDataModule(L.LightningDataModule):
    """Training crops and validation chunks held in memory."""

    def __init__(
        self,
        train_streams: Sequence[StreamArrays],
        val_streams: Sequence[StreamArrays],
        crop_frames: int,
        n_crops: int,
        pos_fraction: float,
        batch_size: int,
        seed: int,
        val_chunk_frames: int,
    ) -> None:
        super().__init__()
        self.train_set = CropDataset(
            train_streams, crop_frames, n_crops, pos_fraction, seed
        )
        self.val_set = ChunkDataset(val_streams, val_chunk_frames)
        self.batch_size = batch_size

    def train_dataloader(self) -> DataLoader[Batch]:
        """Shuffling is unnecessary: every item is already a random crop."""
        return DataLoader(self.train_set, batch_size=self.batch_size, shuffle=False)

    def val_dataloader(self) -> DataLoader[Batch]:
        """Validation chunks in stream order."""
        return DataLoader(self.val_set, batch_size=self.batch_size, shuffle=False)


class CropEpochCallback(L.Callback):
    """Give the crop dataset the epoch number so each epoch draws new crops."""

    def on_train_epoch_start(
        self, trainer: L.Trainer, pl_module: L.LightningModule
    ) -> None:
        """Forward the current epoch to the training dataset."""
        datamodule = trainer.datamodule  # type: ignore[attr-defined]
        datamodule.train_set.set_epoch(trainer.current_epoch)


class EpochLogCallback(L.Callback):
    """Log one INFO line per epoch (loss and ``val_ap``) to follow long runs."""

    def __init__(self, tag: str) -> None:
        self.tag = tag

    def on_validation_epoch_end(
        self, trainer: L.Trainer, pl_module: L.LightningModule
    ) -> None:
        """Report the metrics Lightning has collected so far this epoch."""
        metrics = trainer.callback_metrics
        parts = [
            f"{key} {float(metrics[key]):.4f}"
            for key in ("train_loss", "val_loss", "val_ap")
            if key in metrics
        ]
        LOG.info(
            "%s epoch %d/%s: %s",
            self.tag,
            trainer.current_epoch + 1,
            trainer.max_epochs,
            ", ".join(parts),
        )


@torch.no_grad()
def predict_stream(
    net: torch.nn.Module,
    x: npt.NDArray[np.float16],
    chunk_frames: int,
    context_frames: int,
    device: str,
) -> npt.NDArray[np.float64]:
    """Fall probability for every step of one stream ``(T, ...)`` (time first).

    The stream is cut into chunks of ``chunk_frames``; each chunk is run with
    up to ``context_frames`` extra frames on both sides, and only the chunk's
    own outputs are kept.

    Raises:
        ValueError: if ``chunk_frames`` < 1 or ``context_frames`` < 0.
    """
    if chunk_frames < 1 or context_frames < 0:
        raise ValueError("need chunk_frames >= 1 and context_frames >= 0")
    net.eval()
    n = x.shape[0]
    probs = np.empty(n, dtype=np.float64)
    for start in range(0, n, chunk_frames):
        stop = min(n, start + chunk_frames)
        a, b = max(0, start - context_frames), min(n, stop + context_frames)
        window = torch.from_numpy(x[a:b].astype(np.float32))[None].to(device)
        logits = net(window)[0].float().cpu().numpy()
        probs[start:stop] = 1.0 / (1.0 + np.exp(-logits[start - a : stop - a]))
    return probs
