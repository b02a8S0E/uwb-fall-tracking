"""Tests for the LSTM on Baseline A feature sequences (model, losses, data prep)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from uwbfall.models.seq_net import (
    FeatureLSTM,
    SeqNetConfig,
    balanced_pos_weight,
    focal_loss,
    weighted_bce,
)
from uwbfall.seq_a import FeatureStats, split_stop_streams


def test_feature_lstm_gives_one_logit_per_step() -> None:
    net = FeatureLSTM(SeqNetConfig(in_features=7, proj_dim=8, hidden=8, layers=2))
    out = net(torch.randn(2, 50, 7))
    assert out.shape == (2, 50)
    assert torch.isfinite(out).all()


def test_feature_lstm_is_bidirectional() -> None:
    # A change at the last step must reach the first step's output.
    torch.manual_seed(0)
    net = FeatureLSTM(SeqNetConfig(in_features=3, proj_dim=4, hidden=4, layers=1))
    net.eval()
    x = torch.zeros(1, 20, 3)
    y = x.clone()
    y[0, -1] = 5.0
    with torch.no_grad():
        assert not torch.allclose(net(x)[0, 0], net(y)[0, 0])


def test_balanced_pos_weight_is_the_class_ratio() -> None:
    y = np.array([0] * 97 + [1] * 3, dtype=np.float32)
    assert balanced_pos_weight(y) == pytest.approx(97 / 3)
    with pytest.raises(ValueError):
        balanced_pos_weight(np.zeros(10, dtype=np.float32))


def test_weighted_bce_scales_the_fall_frames() -> None:
    logits = torch.tensor([0.3, -0.2])
    y = torch.tensor([1.0, 0.0])
    plain = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, y, reduction="none"
    )
    loss = weighted_bce(logits, y, pos_weight=10.0)
    assert float(loss) == pytest.approx(float((10.0 * plain[0] + plain[1]) / 2))


def test_focal_loss_reduces_to_bce_and_downweights_easy_frames() -> None:
    logits = torch.tensor([3.0, -3.0, 0.1])
    y = torch.tensor([1.0, 0.0, 1.0])
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
    assert float(focal_loss(logits, y, gamma=0.0, alpha=0.5)) == pytest.approx(
        float(bce) / 2
    )
    easy = focal_loss(logits[:1], y[:1], gamma=2.0, alpha=0.5)
    hard = focal_loss(logits[2:], y[2:], gamma=2.0, alpha=0.5)
    assert float(easy) < 0.01 * float(hard)


def test_split_stop_streams_holds_back_the_last_ones() -> None:
    fit, stop = split_stop_streams(["b", "a", "d", "c"], 2)
    assert fit == ["a", "b"] and stop == ["c", "d"]
    with pytest.raises(ValueError):
        split_stop_streams(["a", "b"], 2)
    with pytest.raises(ValueError):
        split_stop_streams(["a", "b"], 0)


def test_feature_stats_standardise_and_clip() -> None:
    rng = np.random.default_rng(0)
    X = np.column_stack(
        [rng.normal(5.0, 2.0, 1000), np.full(1000, -27.6), rng.normal(0, 1, 1000)]
    ).astype(np.float32)
    stats = FeatureStats.fit(X, clip=4.0)
    Z = stats.apply(X)
    assert Z.dtype == np.float16
    assert abs(float(Z[:, 0].astype(np.float32).mean())) < 0.05
    assert float(Z[:, 0].astype(np.float32).std()) == pytest.approx(1.0, abs=0.05)
    assert np.all(Z[:, 1] == 0)  # a constant column stays finite (0)
    assert float(np.abs(Z.astype(np.float32)).max()) <= 4.0
    far = stats.apply(np.array([[100.0, -27.6, 0.0]], dtype=np.float32))
    assert float(far[0, 0]) == 4.0
