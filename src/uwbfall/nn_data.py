"""Training data for the feature LSTM: per-stream arrays and random crops."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch
from torch.utils.data import Dataset

LOG = logging.getLogger(__name__)


@dataclass
class StreamArrays:
    """Standardised feature rows and per-step labels of one stream."""

    stream_id: str
    x: npt.NDArray[np.float16]
    y: npt.NDArray[np.float32]


class CropDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """``n_crops`` random crops per epoch, reproducible from (seed, epoch, index).

    With probability ``pos_fraction`` a crop is placed around a random fall
    frame; otherwise a stream is chosen in proportion to its length and the
    crop start is uniform. Streams shorter than a crop are skipped.
    """

    def __init__(
        self,
        streams: Sequence[StreamArrays],
        crop_frames: int,
        n_crops: int,
        pos_fraction: float,
        seed: int,
    ) -> None:
        self.streams = [s for s in streams if s.x.shape[0] >= crop_frames]
        if not self.streams:
            raise ValueError(f"no stream has at least {crop_frames} frames")
        if len(self.streams) < len(streams):
            LOG.warning(
                "skipped %d streams shorter than one crop",
                len(streams) - len(self.streams),
            )
        self.crop = crop_frames
        self.n_crops = n_crops
        self.pos_fraction = pos_fraction
        self.seed = seed
        self.epoch = 0
        lengths = np.array([s.x.shape[0] for s in self.streams], dtype=np.float64)
        self.weights = lengths / lengths.sum()
        self.positives = [np.flatnonzero(s.y > 0.5) for s in self.streams]
        self.with_falls = [i for i, p in enumerate(self.positives) if p.size]

    def set_epoch(self, epoch: int) -> None:
        """Draw a new set of crops (called at the start of every epoch)."""
        self.epoch = epoch

    def __len__(self) -> int:
        return self.n_crops

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng([self.seed, self.epoch, index])
        if self.with_falls and rng.random() < self.pos_fraction:
            k = int(rng.choice(self.with_falls))
            frame = int(rng.choice(self.positives[k]))
            n = self.streams[k].x.shape[0]
            # Any start that keeps the chosen fall frame inside the crop.
            low = max(0, frame - self.crop + 1)
            high = min(frame, n - self.crop)
            start = int(rng.integers(low, high + 1))
        else:
            k = int(rng.choice(len(self.streams), p=self.weights))
            start = int(rng.integers(0, self.streams[k].x.shape[0] - self.crop + 1))
        stream = self.streams[k]
        x = torch.from_numpy(stream.x[start : start + self.crop].astype(np.float32))
        y = torch.from_numpy(stream.y[start : start + self.crop].copy())
        return x, y
