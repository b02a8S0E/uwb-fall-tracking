"""Baseline A: window features + LightGBM -> per-window fall probability.

Each feature row is centred on a hop-grid time and labelled with the frame
label at that centre (flagged falls are positives). The model's probability
per centre forms a curve that ``uwbfall.postprocess`` turns into intervals.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import numpy.typing as npt

from uwbfall.datasets import StreamSet
from uwbfall.experiment import run_cv_and_final
from uwbfall.features import FeatureConfig, stream_features
from uwbfall.labels import intervals_to_mask
from uwbfall.postprocess import Curve

LOG = logging.getLogger(__name__)


@dataclass
class Table:
    """Training rows of a stream set."""

    X: npt.NDArray[np.float32]
    y: npt.NDArray[np.int8]
    stream_ids: npt.NDArray[np.str_]
    times_s: npt.NDArray[np.float64]
    names: list[str]


def build_table(stream_set: StreamSet, config: FeatureConfig) -> Table:
    """Features and centre labels for every stream of ``stream_set``."""
    blocks_x, blocks_y, blocks_sid, blocks_t = [], [], [], []
    names: list[str] = []
    for sid in stream_set.stream_ids:
        cir = stream_set.load_cir(sid)
        table = stream_features(cir, config)
        mask = intervals_to_mask(
            [(e.t_start, e.t_end) for e in stream_set.events_of(sid)],
            n_frames=cir.shape[1],
            rate_hz=config.rate_hz,
        )
        centres = np.round(table.times_s * config.rate_hz).astype(np.int64)
        blocks_x.append(table.X)
        blocks_y.append(mask[centres].astype(np.int8))
        blocks_sid.append(np.full(centres.size, sid))
        blocks_t.append(table.times_s)
        names = table.names
        LOG.debug(
            "%s: %d rows, %d positive", sid, centres.size, int(mask[centres].sum())
        )
    y = np.concatenate(blocks_y)
    LOG.info(
        "%s: %d rows x %d features, %.2f %% positive",
        stream_set.name,
        y.size,
        len(names),
        100.0 * y.mean(),
    )
    return Table(
        X=np.concatenate(blocks_x),
        y=y,
        stream_ids=np.concatenate(blocks_sid),
        times_s=np.concatenate(blocks_t),
        names=names,
    )


def fit_model(
    X: npt.NDArray[np.float32],
    y: npt.NDArray[np.int8],
    params: dict[str, Any],
    class_weight: str | None,
    seed: int,
) -> lgb.LGBMClassifier:
    """Fit a deterministic LightGBM classifier (scikit-learn API).

    ``params`` uses ``LGBMClassifier`` argument names (``n_estimators``,
    ``min_child_samples``, ``subsample``, ...). ``class_weight="balanced"``
    weights classes inversely to their frequency.

    Raises:
        ValueError: for a ``class_weight`` other than ``"balanced"`` or None.
    """
    if class_weight not in (None, "balanced"):
        raise ValueError(f"unknown class_weight {class_weight!r}")
    settings = {"verbose": -1, **params}
    model = lgb.LGBMClassifier(
        **settings,
        class_weight=class_weight,
        random_state=seed,
        deterministic=True,
        force_row_wise=True,
    )
    model.fit(X, y)
    LOG.info(
        "fitted LightGBM on %d rows (%d positive), %d trees",
        y.size,
        int(y.sum()),
        model.n_estimators,
    )
    return model


def positive_proba(
    model: lgb.LGBMClassifier, X: npt.NDArray[np.float32]
) -> npt.NDArray[np.float64]:
    """Probability of the fall class for every row of ``X``."""
    return np.asarray(model.predict_proba(X), dtype=np.float64)[:, 1]


def predict_curves(
    model: lgb.LGBMClassifier, stream_set: StreamSet, config: FeatureConfig
) -> dict[str, Curve]:
    """Fall probability at every hop-grid centre of every stream."""
    curves: dict[str, Curve] = {}
    for sid in stream_set.stream_ids:
        table = stream_features(stream_set.load_cir(sid), config)
        probs = positive_proba(model, table.X)
        curves[sid] = (table.times_s, probs)
    return curves


def feature_config(config: dict[str, Any]) -> FeatureConfig:
    """``FeatureConfig`` from the ``features`` section of a run config."""
    settings = dict(config.get("features", {}))
    for key in (
        "windows_s",
        "context_s",
        "shifts_s",
        "motion_context_s",
        "repeat_windows_s",
    ):
        if key in settings:
            settings[key] = tuple(float(w) for w in settings[key])
    return FeatureConfig(**settings)


def _top_features(
    model: lgb.LGBMClassifier, names: list[str], k: int = 20
) -> dict[str, float]:
    gain = model.booster_.feature_importance(importance_type="gain")
    order = np.argsort(-gain)[:k]
    return {names[i]: float(gain[i]) for i in order}


def _train_and_predict(
    train: StreamSet,
    test: StreamSet,
    config: dict[str, Any],
    features: FeatureConfig,
) -> tuple[lgb.LGBMClassifier, dict[str, Curve], list[str]]:
    table = build_table(train, features)
    model = fit_model(
        table.X,
        table.y,
        config["lgbm"],
        config.get("class_weight"),
        int(config["seed"]),
    )
    return model, predict_curves(model, test, features), table.names


def run_baseline_a(
    folds: Sequence[tuple[str, StreamSet, StreamSet]],
    final: tuple[StreamSet, StreamSet] | None,
    config: dict[str, Any],
    run_dir: Path,
    raw_root: Path,
    official_streams_dir: Path | None = None,
) -> dict[str, Any]:
    """Cross-validate Baseline A, then train on ``final[0]`` and score ``final[1]``.

    The flow (nested post-processing tuning, official scoring) is shared
    with the other baselines (``uwbfall.experiment``). Additionally writes
    the top feature importances per fold and the final LightGBM model.
    """
    run_dir = Path(run_dir)
    features = feature_config(config)
    importance: dict[str, dict[str, float]] = {}

    def fit_predict(tag: str, train: StreamSet, test: StreamSet) -> dict[str, Curve]:
        model, curves, names = _train_and_predict(train, test, config, features)
        importance[tag] = _top_features(model, names)
        if tag == "final":
            model.booster_.save_model(str(run_dir / "final_model.txt"))
        return curves

    metrics = run_cv_and_final(
        folds,
        final,
        fit_predict,
        config["postprocess_grid"],
        features.hop_s,
        run_dir,
        raw_root,
        official_streams_dir,
    )
    (run_dir / "feature_importance.json").write_text(
        json.dumps(importance, indent=2), encoding="utf-8"
    )
    return metrics
