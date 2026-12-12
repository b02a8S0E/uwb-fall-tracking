"""Bidirectional LSTM over Baseline A feature sequences -> per-step fall logit.

Input ``(batch, T, F)``: one row of window features every ``hop_s`` seconds
(``uwbfall.features``), standardised with training statistics. A linear
projection with LayerNorm feeds a bidirectional LSTM; a linear head gives one
logit per step. The model sees the whole input in both directions (non-causal
processing of a stream is allowed by the challenge README v1.1).

Losses for the 3 % positive rate:

* ``balanced_bce``: binary cross-entropy with fall steps weighted by the
  negative/positive ratio of the training rows, so both classes weigh the same
  in total (the counterpart of LightGBM's ``class_weight="balanced"``);
* ``focal``: focal loss (Lin et al., "Focal Loss for Dense Object Detection",
  ICCV 2017) with ``alpha`` set to the negative share of the training rows.

``LitSeqNet`` logs the frame-level average precision on the validation chunks
(``val_ap``), which the runner uses for early stopping and to keep the best
weights. Its validation streams are held-back *training* streams, never a CV
holdout or the official validation streams.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any

import lightning as L
import numpy as np
import numpy.typing as npt
import torch
from sklearn.metrics import average_precision_score
from torch import nn

LOG = logging.getLogger(__name__)

LOSSES = ("balanced_bce", "focal")
Batch = tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class SeqNetConfig:
    """Architecture settings; ``in_features`` comes from the data."""

    in_features: int
    proj_dim: int = 64
    hidden: int = 64
    layers: int = 2
    dropout: float = 0.2


class FeatureLSTM(nn.Module):
    """Per-step fall logits ``(batch, T)`` for feature sequences ``(batch, T, F)``."""

    def __init__(self, config: SeqNetConfig) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(config.in_features, config.proj_dim),
            nn.LayerNorm(config.proj_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        self.lstm = nn.LSTM(
            config.proj_dim,
            config.hidden,
            num_layers=config.layers,
            batch_first=True,
            bidirectional=True,
            dropout=config.dropout if config.layers > 1 else 0.0,
        )
        self.head = nn.Linear(2 * config.hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Logits ``(batch, T)``."""
        out, _state = self.lstm(self.proj(x))
        logits: torch.Tensor = self.head(out).squeeze(-1)
        return logits


def balanced_pos_weight(y: npt.NDArray[np.float32]) -> float:
    """Negative/positive ratio of the labels ``y`` (0/1).

    Raises:
        ValueError: if ``y`` has no positive label.
    """
    positives = float(np.count_nonzero(y > 0.5))
    if positives == 0:
        raise ValueError("no fall rows in the training data")
    return (float(y.size) - positives) / positives


def weighted_bce(
    logits: torch.Tensor, y: torch.Tensor, pos_weight: float
) -> torch.Tensor:
    """Mean binary cross-entropy with fall steps weighted by ``pos_weight``."""
    weight = torch.tensor(pos_weight, device=logits.device, dtype=logits.dtype)
    loss: torch.Tensor = nn.functional.binary_cross_entropy_with_logits(
        logits, y, pos_weight=weight
    )
    return loss


def focal_loss(
    logits: torch.Tensor, y: torch.Tensor, gamma: float, alpha: float
) -> torch.Tensor:
    """Mean binary focal loss ``-alpha_t (1 - p_t)^gamma log(p_t)``.

    ``alpha`` weighs the fall steps and ``1 - alpha`` the others.
    """
    bce = nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
    p = torch.sigmoid(logits)
    p_t = y * p + (1 - y) * (1 - p)
    alpha_t = y * alpha + (1 - y) * (1 - alpha)
    loss: torch.Tensor = (alpha_t * (1 - p_t) ** gamma * bce).mean()
    return loss


class LitSeqNet(L.LightningModule):
    """Feature LSTM trained with an imbalance-aware loss; logs ``val_ap``."""

    def __init__(
        self,
        net: dict[str, Any],
        lr: float,
        weight_decay: float,
        loss: str,
        pos_weight: float,
        focal_gamma: float = 2.0,
    ) -> None:
        super().__init__()
        if loss not in LOSSES:
            raise ValueError(f"loss must be one of {LOSSES}")
        self.save_hyperparameters()
        self.net = FeatureLSTM(SeqNetConfig(**net))
        self.lr = lr
        self.weight_decay = weight_decay
        self.loss_name = loss
        self.pos_weight = float(pos_weight)
        # Focal alpha: the negative share, i.e. pos_weight / (1 + pos_weight).
        self.focal_alpha = self.pos_weight / (1.0 + self.pos_weight)
        self.focal_gamma = float(focal_gamma)
        self._val_probs: list[torch.Tensor] = []
        self._val_labels: list[torch.Tensor] = []

    @classmethod
    def build(
        cls, config: SeqNetConfig, train: dict[str, Any], pos_weight: float
    ) -> LitSeqNet:
        """Module from the architecture and the ``train`` config section."""
        return cls(
            net=asdict(config),
            lr=float(train["lr"]),
            weight_decay=float(train["weight_decay"]),
            loss=str(train.get("loss", "balanced_bce")),
            pos_weight=pos_weight,
            focal_gamma=float(train.get("focal_gamma", 2.0)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Logits ``(batch, T)``."""
        out: torch.Tensor = self.net(x)
        return out

    def _loss(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.loss_name == "focal":
            return focal_loss(logits, y, self.focal_gamma, self.focal_alpha)
        return weighted_bce(logits, y, self.pos_weight)

    def training_step(self, batch: Batch, batch_idx: int) -> torch.Tensor:
        """Imbalance-aware loss over every step of every crop."""
        x, y = batch
        loss = self._loss(self(x), y)
        self.log("train_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch: Batch, batch_idx: int) -> None:
        """Collect step probabilities for the epoch-level AP."""
        x, y = batch
        logits = self(x)
        self.log("val_loss", self._loss(logits, y), on_step=False, on_epoch=True)
        self._val_probs.append(torch.sigmoid(logits).detach().float().cpu().flatten())
        self._val_labels.append(y.detach().cpu().flatten())

    def on_validation_epoch_end(self) -> None:
        """Frame-level average precision over all validation chunks (0 if no falls)."""
        if self._val_probs:
            labels = torch.cat(self._val_labels).numpy()
            probs = torch.cat(self._val_probs).numpy()
            ap = float(average_precision_score(labels, probs)) if labels.any() else 0.0
            self.log("val_ap", ap, prog_bar=True)
        self._val_probs.clear()
        self._val_labels.clear()

    def configure_optimizers(self) -> Any:
        """AdamW with cosine decay over the maximum number of epochs."""
        optimizer = torch.optim.AdamW(
            self.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        epochs = max(1, int(self.trainer.max_epochs or 1))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        return {"optimizer": optimizer, "lr_scheduler": scheduler}
