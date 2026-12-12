"""LSTM on Baseline A feature sequences (``model: seq_a``): CV, then train -> val.

For every fold (and the final train -> val run):

1. Baseline A window features (``features`` section) and centre labels for
   every stream, one row every ``hop_s`` seconds;
2. the last ``train.stop_streams`` training streams (sorted ids) are held back
   for early stopping; standardisation statistics and the class ratio of the
   loss come from the remaining training streams only;
3. a fresh ``LitSeqNet`` trains on random crops of those streams; training
   stops when ``val_ap`` on the held-back streams has not improved for
   ``train.patience`` epochs, and the best epoch's weights are kept;
4. the best weights predict every test stream (in chunks with context).

Early stopping never looks at a CV holdout or at the official validation
streams: the held-back streams are training data of the same part. The shared
flow (nested post-processing tuning, official scoring) is
``uwbfall.experiment.run_cv_and_final``. Writes ``training.json`` (per tag:
streams, class weight, best epoch and ``val_ap``) and the best checkpoint per
tag under ``checkpoints/<tag>/``.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightning as L
import numpy as np
import numpy.typing as npt
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from uwbfall.baseline_a import build_table, feature_config
from uwbfall.datasets import StreamSet
from uwbfall.experiment import run_cv_and_final
from uwbfall.features import FeatureConfig
from uwbfall.models.lit import (
    CropEpochCallback,
    EpochLogCallback,
    FallDataModule,
    predict_stream,
)
from uwbfall.models.seq_net import LitSeqNet, SeqNetConfig, balanced_pos_weight
from uwbfall.nn_data import StreamArrays
from uwbfall.postprocess import Curve

LOG = logging.getLogger(__name__)

FloatArray = npt.NDArray[np.float64]
Rows = tuple[FloatArray, npt.NDArray[np.float32], npt.NDArray[np.float32]]


@dataclass
class FeatureStats:
    """Per-feature mean and std of the training rows, plus a clip for outliers."""

    mean: npt.NDArray[np.float32]
    std: npt.NDArray[np.float32]
    clip: float

    @classmethod
    def fit(cls, X: npt.NDArray[np.float32], clip: float) -> FeatureStats:
        """Statistics of ``X``; a constant column gets std 1 (it then maps to 0).

        Computed in float64: float32 rounding would give a constant column a
        tiny spurious std that standardisation would blow up.
        """
        X64 = X.astype(np.float64)
        mean = X64.mean(axis=0)
        std = X64.std(axis=0)
        std[std < 1e-6 * (1.0 + np.abs(mean))] = 1.0
        return cls(mean.astype(np.float32), std.astype(np.float32), float(clip))

    def apply(self, X: npt.NDArray[np.float32]) -> npt.NDArray[np.float16]:
        """Standardised, clipped to ``[-clip, clip]``, as float16."""
        Z = np.clip((X - self.mean) / self.std, -self.clip, self.clip)
        out: npt.NDArray[np.float16] = Z.astype(np.float16)
        return out

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly copy."""
        return {"mean": self.mean.tolist(), "std": self.std.tolist(), "clip": self.clip}


def split_stop_streams(
    stream_ids: Sequence[str], n_stop: int
) -> tuple[list[str], list[str]]:
    """``(fit, stop)``: the last ``n_stop`` of the sorted ids are held back.

    Raises:
        ValueError: unless ``1 <= n_stop < len(stream_ids)``.
    """
    ids = sorted(stream_ids)
    if not 1 <= n_stop < len(ids):
        raise ValueError(f"need 1 <= stop_streams < {len(ids)}, got {n_stop}")
    return ids[:-n_stop], ids[-n_stop:]


def stream_rows(stream_set: StreamSet, features: FeatureConfig) -> dict[str, Rows]:
    """``stream_id -> (times, X, y)``: feature rows and centre labels per stream."""
    table = build_table(stream_set, features)
    out: dict[str, Rows] = {}
    for sid in stream_set.stream_ids:
        keep = table.stream_ids == sid
        out[sid] = (
            table.times_s[keep],
            table.X[keep],
            table.y[keep].astype(np.float32),
        )
    return out


def run_seq_a(
    folds: Sequence[tuple[str, StreamSet, StreamSet]],
    final: tuple[StreamSet, StreamSet] | None,
    config: dict[str, Any],
    run_dir: Path,
    raw_root: Path,
    official_streams_dir: Path | None = None,
) -> dict[str, Any]:
    """Cross-validate the feature LSTM, then train -> score on ``final``."""
    run_dir = Path(run_dir)
    features = feature_config(config)
    hop_s = features.hop_s
    train_cfg = config["train"]
    trainer_cfg = config.get("trainer", {})
    inference = config["inference"]
    seed = int(config["seed"])
    summaries: dict[str, dict[str, Any]] = {}

    def steps(seconds: float) -> int:
        return int(round(float(seconds) / hop_s))

    def fit_predict(tag: str, train: StreamSet, test: StreamSet) -> dict[str, Curve]:
        L.seed_everything(seed, workers=True)
        fit_ids, stop_ids = split_stop_streams(
            train.stream_ids, int(train_cfg["stop_streams"])
        )
        train_rows = stream_rows(train, features)
        X_fit = np.concatenate([train_rows[s][1] for s in fit_ids])
        y_fit = np.concatenate([train_rows[s][2] for s in fit_ids])
        stats = FeatureStats.fit(X_fit, clip=float(train_cfg.get("clip", 6.0)))
        pos_weight = balanced_pos_weight(y_fit)

        def arrays(rows: dict[str, Rows], ids: Sequence[str]) -> list[StreamArrays]:
            return [StreamArrays(s, stats.apply(rows[s][1]), rows[s][2]) for s in ids]

        datamodule = FallDataModule(
            arrays(train_rows, fit_ids),
            arrays(train_rows, stop_ids),
            crop_frames=steps(train_cfg["crop_s"]),
            n_crops=int(train_cfg["crops_per_epoch"]),
            pos_fraction=float(train_cfg.get("pos_fraction", 0.0)),
            batch_size=int(train_cfg["batch_size"]),
            seed=seed,
            val_chunk_frames=steps(train_cfg["val_chunk_s"]),
        )
        net_config = SeqNetConfig(in_features=X_fit.shape[1], **config.get("net", {}))
        module = LitSeqNet.build(net_config, train_cfg, pos_weight)
        # Keep the best epoch by val_ap on the held-back training streams.
        best = ModelCheckpoint(
            dirpath=run_dir / "checkpoints" / tag,
            filename="best-{epoch:02d}",
            monitor="val_ap",
            mode="max",
            save_top_k=1,
        )
        early = EarlyStopping(
            monitor="val_ap", mode="max", patience=int(train_cfg["patience"])
        )
        trainer = L.Trainer(
            max_epochs=int(train_cfg["max_epochs"]),
            accelerator=trainer_cfg.get("accelerator", "auto"),
            devices=1,
            precision=trainer_cfg.get("precision", "32-true"),
            gradient_clip_val=trainer_cfg.get("gradient_clip_val"),
            logger=CSVLogger(run_dir / "logs", name=tag, version=""),
            callbacks=[CropEpochCallback(), EpochLogCallback(tag), early, best],
            enable_progress_bar=False,
            enable_model_summary=False,
            log_every_n_steps=1,
        )
        trainer.fit(module, datamodule=datamodule)
        model = LitSeqNet.load_from_checkpoint(best.best_model_path, map_location="cpu")
        # Lightning moves the model back to the CPU after fit; run inference on
        # the training device instead.
        device = str(trainer.strategy.root_device)
        net = model.net.to(device)
        curves: dict[str, Curve] = {}
        for sid, (times, X, _y) in stream_rows(test, features).items():
            probs = predict_stream(
                net,
                stats.apply(X),
                chunk_frames=steps(inference["chunk_s"]),
                context_frames=steps(inference["context_s"]),
                device=device,
            )
            curves[sid] = (times, probs)
        summaries[tag] = {
            "fit_streams": fit_ids,
            "stop_streams": stop_ids,
            "pos_weight": pos_weight,
            "best_checkpoint": Path(best.best_model_path).name,
            "best_val_ap": float(best.best_model_score or 0.0),
            "epochs_run": int(trainer.current_epoch),
            "stopped_early": bool(early.stopped_epoch),
        }
        stats_path = run_dir / "feature_stats" / f"{tag}.json"
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats_path.write_text(json.dumps(stats.to_dict()), encoding="utf-8")
        LOG.info("%s: %s", tag, summaries[tag])
        return curves

    metrics = run_cv_and_final(
        folds,
        final,
        fit_predict,
        config["postprocess_grid"],
        hop_s,
        run_dir,
        raw_root,
        official_streams_dir,
    )
    (run_dir / "training.json").write_text(
        json.dumps(summaries, indent=2), encoding="utf-8"
    )
    return metrics
