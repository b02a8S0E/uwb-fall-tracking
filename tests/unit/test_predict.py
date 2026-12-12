"""Unit tests for applying a finished run's final model to unlabeled streams."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import numpy.typing as npt
import pytest
import yaml

from uwbfall.baseline_a import feature_config, fit_model, positive_proba
from uwbfall.datasets import StreamSet
from uwbfall.features import stream_features
from uwbfall.postprocess import PostprocessParams
from uwbfall.predict import load_final_model, predict_set, stream_curve

FEATURES = {"windows_s": [1.0], "clutter_s": 1.0, "hop_s": 0.2}
PARAMS = {
    "smooth_s": 0.4,
    "t_high": 0.6,
    "t_low": 0.3,
    "min_duration_s": 0.4,
    "merge_gap_s": 0.0,
}


def _cir(seed: int, n_frames: int = 1500) -> npt.NDArray[np.float32]:
    """Noise with two bursts of motion, so the model has something to fire on."""
    rng = np.random.default_rng(seed)
    cir = rng.normal(scale=1e-4, size=(3, n_frames, 368))
    for start in (400, 1000):
        cir[:, start : start + 80, :] += rng.normal(scale=1e-2, size=(3, 80, 368))
    return cir.astype(np.float32)


def _stream_set(cirs: dict[str, npt.NDArray[np.float32]]) -> StreamSet:
    return StreamSet(
        name="synthetic",
        stream_ids=sorted(cirs),
        events=[],
        composition=[],
        durations={sid: cir.shape[1] / 50.0 for sid, cir in cirs.items()},
        loader=cirs.__getitem__,
    )


def _make_run(
    run_dir: Path,
    cirs: dict[str, npt.NDArray[np.float32]],
    model: str = "baseline_a",
    final: bool = True,
) -> lgb.LGBMClassifier:
    """A run folder as ``scripts/train.py`` leaves it, with a tiny real model."""
    features = feature_config({"features": FEATURES})
    X = np.concatenate([stream_features(c, features).X for c in cirs.values()])
    # Label the top 10 % of the first feature, so both classes exist.
    y = (X[:, 0] > np.quantile(X[:, 0], 0.9)).astype(np.int8)
    clf = fit_model(X, y, {"n_estimators": 20, "min_child_samples": 5}, "balanced", 0)
    run_dir.mkdir(parents=True)
    clf.booster_.save_model(str(run_dir / "final_model.txt"))
    config = {"exp_name": "tiny", "model": model, "seed": 0, "features": FEATURES}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    metrics = {"cv": {}, "final": {"params": PARAMS} if final else None}
    (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    return clf


@pytest.fixture
def cirs() -> dict[str, npt.NDArray[np.float32]]:
    return {"test_00": _cir(0), "test_01": _cir(1, n_frames=1200)}


def test_load_final_model_reads_run_settings(
    tmp_path: Path, cirs: dict[str, npt.NDArray[np.float32]]
) -> None:
    _make_run(tmp_path / "run", cirs)
    model = load_final_model(tmp_path / "run")
    assert model.exp_name == "tiny"
    assert model.params == PostprocessParams(**PARAMS)
    assert model.features.windows_s == (1.0,)
    assert model.features.hop_s == 0.2


def test_loaded_model_matches_fitted_classifier(
    tmp_path: Path, cirs: dict[str, npt.NDArray[np.float32]]
) -> None:
    clf = _make_run(tmp_path / "run", cirs)
    model = load_final_model(tmp_path / "run")
    times, probs = stream_curve(model, cirs["test_00"])
    table = stream_features(cirs["test_00"], model.features)
    np.testing.assert_array_equal(times, table.times_s)
    np.testing.assert_allclose(probs, positive_proba(clf, table.X), rtol=0, atol=1e-12)


def test_load_final_model_rejects_other_model_families(
    tmp_path: Path, cirs: dict[str, npt.NDArray[np.float32]]
) -> None:
    _make_run(tmp_path / "run", cirs, model="other_model")
    with pytest.raises(ValueError, match="baseline_a"):
        load_final_model(tmp_path / "run")


def test_load_final_model_requires_a_final_run(
    tmp_path: Path, cirs: dict[str, npt.NDArray[np.float32]]
) -> None:
    _make_run(tmp_path / "run", cirs, final=False)
    with pytest.raises(ValueError, match="final"):
        load_final_model(tmp_path / "run")


def test_load_final_model_needs_the_model_file(
    tmp_path: Path, cirs: dict[str, npt.NDArray[np.float32]]
) -> None:
    _make_run(tmp_path / "run", cirs)
    (tmp_path / "run" / "final_model.txt").unlink()
    with pytest.raises(FileNotFoundError):
        load_final_model(tmp_path / "run")


def test_stream_curve_rejects_a_feature_mismatch(
    tmp_path: Path, cirs: dict[str, npt.NDArray[np.float32]]
) -> None:
    _make_run(tmp_path / "run", cirs)
    # The config no longer describes the features the model was trained on.
    config_path = tmp_path / "run" / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["features"]["windows_s"] = [1.0, 2.0]
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    model = load_final_model(tmp_path / "run")
    with pytest.raises(ValueError, match="features"):
        stream_curve(model, cirs["test_00"])


def test_predict_set_handles_each_stream_on_its_own(
    tmp_path: Path, cirs: dict[str, npt.NDArray[np.float32]]
) -> None:
    _make_run(tmp_path / "run", cirs)
    model = load_final_model(tmp_path / "run")
    both_curves, both = predict_set(model, _stream_set(cirs))
    alone: list[object] = []
    for sid in sorted(cirs):
        curves, preds = predict_set(model, _stream_set({sid: cirs[sid]}))
        np.testing.assert_array_equal(curves[sid][1], both_curves[sid][1])
        alone.extend(preds)
    assert both == alone


def test_predict_set_predictions_lie_inside_their_streams(
    tmp_path: Path, cirs: dict[str, npt.NDArray[np.float32]]
) -> None:
    _make_run(tmp_path / "run", cirs)
    model = load_final_model(tmp_path / "run")
    streams = _stream_set(cirs)
    curves, preds = predict_set(model, streams)
    assert sorted(curves) == sorted(cirs)
    assert preds, "the bursts should give at least one interval"
    for pred in preds:
        assert pred.stream_id in streams.durations
        assert 0.0 <= pred.t_start < pred.t_end <= streams.durations[pred.stream_id]
        assert pred.t_alarm == pred.t_start
        assert 0.0 <= pred.score <= 1.0


# --- Feature LSTM runs (model seq_a) -------------------------------------------

SEQ_NET: dict[str, Any] = {"proj_dim": 8, "hidden": 8, "layers": 1, "dropout": 0.0}
SEQ_TRAIN = {"lr": 0.001, "weight_decay": 0.0, "loss": "balanced_bce"}
INFERENCE = {"chunk_s": 20.0, "context_s": 4.0}


def _make_seq_run(
    run_dir: Path,
    cirs: dict[str, npt.NDArray[np.float32]],
    n_checkpoints: int = 1,
) -> tuple[object, object]:
    """A seq_a run folder as ``scripts/train.py`` leaves it (untrained tiny net).

    Returns the Lightning module and the feature statistics it was saved with.
    """
    import lightning as L
    import torch

    from uwbfall.models.seq_net import LitSeqNet, SeqNetConfig
    from uwbfall.seq_a import FeatureStats

    features = feature_config({"features": FEATURES})
    X = np.concatenate([stream_features(c, features).X for c in cirs.values()])
    stats = FeatureStats.fit(X, clip=6.0)
    torch.manual_seed(0)
    module = LitSeqNet.build(
        SeqNetConfig(in_features=X.shape[1], **SEQ_NET), SEQ_TRAIN, pos_weight=5.0
    )
    ckpt_dir = run_dir / "checkpoints" / "final"
    ckpt_dir.mkdir(parents=True)
    for k in range(n_checkpoints):
        torch.save(
            {
                "state_dict": module.state_dict(),
                "hyper_parameters": dict(module.hparams),
                "pytorch-lightning_version": L.__version__,
            },
            ckpt_dir / f"best-epoch={k:02d}.ckpt",
        )
    (run_dir / "feature_stats").mkdir()
    (run_dir / "feature_stats" / "final.json").write_text(
        json.dumps(stats.to_dict()), encoding="utf-8"
    )
    config = {
        "exp_name": "tiny_lstm",
        "model": "seq_a",
        "seed": 0,
        "features": FEATURES,
        "net": SEQ_NET,
        "inference": INFERENCE,
    }
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    metrics = {"cv": {}, "final": {"params": PARAMS}}
    (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    return module, stats


def test_seq_run_curve_matches_the_saved_network(
    tmp_path: Path, cirs: dict[str, npt.NDArray[np.float32]]
) -> None:
    from uwbfall.models.lit import predict_stream

    module, stats = _make_seq_run(tmp_path / "run", cirs)
    model = load_final_model(tmp_path / "run")
    assert model.exp_name == "tiny_lstm"
    assert model.params == PostprocessParams(**PARAMS)
    times, probs = stream_curve(model, cirs["test_00"])
    table = stream_features(cirs["test_00"], model.features)
    np.testing.assert_array_equal(times, table.times_s)
    # Same chunking as training-time inference: 20 s chunks, 4 s context.
    expected = predict_stream(
        module.net,  # type: ignore[attr-defined]
        stats.apply(table.X),  # type: ignore[attr-defined]
        chunk_frames=100,
        context_frames=20,
        device="cpu",
    )
    np.testing.assert_allclose(probs, expected, rtol=0, atol=1e-6)
    assert np.all((probs > 0) & (probs < 1))


def test_seq_run_needs_exactly_one_final_checkpoint(
    tmp_path: Path, cirs: dict[str, npt.NDArray[np.float32]]
) -> None:
    _make_seq_run(tmp_path / "two", cirs, n_checkpoints=2)
    with pytest.raises(ValueError, match="checkpoint"):
        load_final_model(tmp_path / "two")
    _make_seq_run(tmp_path / "none", cirs, n_checkpoints=0)
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        load_final_model(tmp_path / "none")


def test_seq_run_rejects_a_feature_mismatch(
    tmp_path: Path, cirs: dict[str, npt.NDArray[np.float32]]
) -> None:
    _make_seq_run(tmp_path / "run", cirs)
    config_path = tmp_path / "run" / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["features"]["windows_s"] = [1.0, 2.0]
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    model = load_final_model(tmp_path / "run")
    with pytest.raises(ValueError, match="features"):
        stream_curve(model, cirs["test_00"])


def test_seq_run_predicts_each_stream_on_its_own(
    tmp_path: Path, cirs: dict[str, npt.NDArray[np.float32]]
) -> None:
    _make_seq_run(tmp_path / "run", cirs)
    model = load_final_model(tmp_path / "run")
    both_curves, both = predict_set(model, _stream_set(cirs))
    for sid in sorted(cirs):
        curves, _preds = predict_set(model, _stream_set({sid: cirs[sid]}))
        np.testing.assert_array_equal(curves[sid][1], both_curves[sid][1])
