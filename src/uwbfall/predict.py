"""Apply a finished run's final model to unlabeled streams (e.g. the test set).

A run folder from ``scripts/train.py`` holds everything needed: the config
(feature settings), the model trained on the final training set and, in
``metrics.json``, the post-processing settings tuned on all CV folds. Nothing
is tuned on the streams being predicted.

- Baseline A (``model: baseline_a``): ``final_model.txt`` (LightGBM).
- Feature LSTM (``model: seq_a``): the best checkpoint of the final run
  (``checkpoints/final/*.ckpt``) and its standardisation statistics
  (``feature_stats/final.json``); inference uses the run's ``inference``
  chunking, as during training. Runs on the CPU.

Every stream is processed on its own (challenge README v1.1: "each test stream
must be processed independently"): features, probabilities and intervals of a
stream depend only on that stream's CIR and the fixed model.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import numpy.typing as npt

from uwbfall.baseline_a import feature_config
from uwbfall.datasets import StreamSet, official_set
from uwbfall.evaluate import validate_submission
from uwbfall.experiment import save_curves
from uwbfall.features import FeatureConfig, stream_features
from uwbfall.io import Prediction, write_submission
from uwbfall.postprocess import Curve, PostprocessParams, curves_to_predictions
from uwbfall.runs import git_commit, load_config

LOG = logging.getLogger(__name__)

SUPPORTED_MODELS = ("baseline_a", "seq_a")

# Feature rows of one stream (time order) -> fall probability per row.
RowScorer = Callable[[npt.NDArray[np.float32]], npt.NDArray[np.float64]]


@dataclass(frozen=True)
class FinalModel:
    """The final model of one run plus the settings to apply it."""

    exp_name: str
    features: FeatureConfig
    params: PostprocessParams
    n_features: int
    score_rows: RowScorer


def _lightgbm_scorer(run_dir: Path) -> tuple[RowScorer, int, str]:
    """Scorer of ``final_model.txt``, its feature count and a description.

    Raises:
        FileNotFoundError: if ``final_model.txt`` is missing.
    """
    model_path = run_dir / "final_model.txt"
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    booster = lgb.Booster(model_file=str(model_path))

    def score(X: npt.NDArray[np.float32]) -> npt.NDArray[np.float64]:
        # A binary LightGBM booster predicts the positive-class probability.
        return np.asarray(booster.predict(X), dtype=np.float64)

    return score, booster.num_feature(), f"{booster.num_trees()} trees"


def _seq_scorer(
    run_dir: Path, config: dict[str, Any], hop_s: float
) -> tuple[RowScorer, int, str]:
    """Scorer of the final feature-LSTM checkpoint, its feature count, a description.

    Raises:
        FileNotFoundError: if there is no final checkpoint or no statistics.
        ValueError: if there is more than one final checkpoint, or the
            statistics and the network disagree on the number of features.
    """
    # Imported here: LightGBM-only predictions should not load PyTorch (two
    # OpenMP runtimes in one process can deadlock on macOS).
    from uwbfall.models.lit import predict_stream
    from uwbfall.models.seq_net import LitSeqNet
    from uwbfall.seq_a import FeatureStats

    ckpts = sorted((run_dir / "checkpoints" / "final").glob("*.ckpt"))
    if not ckpts:
        raise FileNotFoundError(f"{run_dir}: no final checkpoint")
    if len(ckpts) > 1:
        raise ValueError(f"{run_dir}: {len(ckpts)} final checkpoints, expected one")
    stats_path = run_dir / "feature_stats" / "final.json"
    if not stats_path.is_file():
        raise FileNotFoundError(stats_path)
    raw = json.loads(stats_path.read_text(encoding="utf-8"))
    stats = FeatureStats(
        np.asarray(raw["mean"], dtype=np.float32),
        np.asarray(raw["std"], dtype=np.float32),
        float(raw["clip"]),
    )
    module = LitSeqNet.load_from_checkpoint(ckpts[0], map_location="cpu")
    net = module.net
    net.eval()
    n_features = int(module.hparams["net"]["in_features"])
    if stats.mean.size != n_features:
        raise ValueError(
            f"{run_dir}: statistics for {stats.mean.size} features, "
            f"the network expects {n_features}"
        )
    inference = config["inference"]
    chunk = int(round(float(inference["chunk_s"]) / hop_s))
    context = int(round(float(inference["context_s"]) / hop_s))

    def score(X: npt.NDArray[np.float32]) -> npt.NDArray[np.float64]:
        return predict_stream(
            net,
            stats.apply(X),
            chunk_frames=chunk,
            context_frames=context,
            device="cpu",
        )

    return score, n_features, f"checkpoint {ckpts[0].name}"


def load_final_model(run_dir: Path) -> FinalModel:
    """Load model, feature settings and CV-tuned post-processing of a run.

    Raises:
        ValueError: for an unsupported model family, or a CV-only run (no
            final model was trained).
        FileNotFoundError: if ``final_model.txt`` is missing.
    """
    run_dir = Path(run_dir)
    config = load_config(run_dir / "config.yaml")
    if config.get("model") not in SUPPORTED_MODELS:
        raise ValueError(
            f"{run_dir}: model {config.get('model')!r} is not supported "
            f"(only {', '.join(SUPPORTED_MODELS)})"
        )
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    if metrics.get("final") is None:
        raise ValueError(f"{run_dir}: CV-only run, no final model was trained")
    features = feature_config(config)
    if config["model"] == "seq_a":
        score, n_features, about = _seq_scorer(run_dir, config, features.hop_s)
    else:
        score, n_features, about = _lightgbm_scorer(run_dir)
    model = FinalModel(
        exp_name=str(config["exp_name"]),
        features=features,
        params=PostprocessParams(**metrics["final"]["params"]),
        n_features=n_features,
        score_rows=score,
    )
    LOG.info(
        "loaded final model of %s (%s), post-processing %s",
        model.exp_name,
        about,
        model.params,
    )
    return model


def stream_curve(model: FinalModel, cir: npt.NDArray[np.float32]) -> Curve:
    """Fall probability at every hop-grid centre of one stream.

    Raises:
        ValueError: if the run's feature settings do not give the number of
            features the model was trained on.
    """
    table = stream_features(cir, model.features)
    if table.X.shape[1] != model.n_features:
        raise ValueError(
            f"features: config gives {table.X.shape[1]} columns, "
            f"the model expects {model.n_features}"
        )
    return table.times_s, model.score_rows(table.X)


def predict_set(
    model: FinalModel, streams: StreamSet
) -> tuple[dict[str, Curve], list[Prediction]]:
    """Curves and fall intervals for every stream of ``streams``, one at a time."""
    curves: dict[str, Curve] = {}
    predictions: list[Prediction] = []
    for sid in streams.stream_ids:
        curve = stream_curve(model, streams.load_cir(sid))
        preds = curves_to_predictions(
            {sid: curve},
            {sid: streams.durations[sid]},
            model.params,
            model.features.hop_s,
        )
        LOG.info("%s: %d predicted falls", sid, len(preds))
        curves[sid] = curve
        predictions.extend(preds)
    return curves, predictions


def predict_split(run_dir: Path, raw_root: Path, split: str, out_dir: Path) -> Path:
    """Predict every stream of an official split and write a checked submission.

    Files in ``out_dir``: ``<split>_predictions.csv`` (official format, passed
    through the official validator), ``curves/<split>.npz`` and
    ``<split>_predict.json`` (run, commit, settings and counts). Returns the
    CSV path.

    Raises:
        ValueError: (official ``ValidationError``) if the CSV fails validation.
    """
    out_dir = Path(out_dir)
    model = load_final_model(run_dir)
    streams = official_set(raw_root, split)
    curves, predictions = predict_set(model, streams)
    save_curves(curves, out_dir / "curves" / f"{split}.npz")
    csv_path = out_dir / f"{split}_predictions.csv"
    write_submission(predictions, csv_path)
    rows = validate_submission(csv_path, Path(raw_root) / "streams" / split, raw_root)
    counts = Counter(p.stream_id for p in predictions)
    summary = {
        "run": model.exp_name,
        "split": split,
        "git_commit": git_commit(),
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "params": asdict(model.params),
        "streams_hours": sum(streams.durations.values()) / 3600,
        "predictions_per_stream": {sid: counts[sid] for sid in streams.stream_ids},
        "validated_rows": rows,
    }
    (out_dir / f"{split}_predict.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    LOG.info("%s: %d predictions on %s, validated", csv_path, rows, split)
    return csv_path
