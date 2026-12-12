"""Unit tests for the LightGBM (scikit-learn API) model of Baseline A."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pytest

from uwbfall.baseline_a import fit_model, positive_proba


def _data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 3)).astype(np.float32)
    y = (X[:, 0] > 1.2).astype(np.int8)  # ~12 % positives
    return X, y


def test_fit_model_returns_sklearn_classifier() -> None:
    X, y = _data()
    model = fit_model(X, y, {"n_estimators": 10}, "balanced", 0)
    assert isinstance(model, lgb.LGBMClassifier)
    assert np.asarray(model.predict_proba(X)).shape == (600, 2)


def test_fit_model_learns_separable_rule() -> None:
    X, y = _data()
    model = fit_model(X, y, {"n_estimators": 30, "min_child_samples": 5}, "balanced", 0)
    probs = positive_proba(model, X)
    assert probs[y == 1].mean() > 0.8
    assert probs[y == 0].mean() < 0.2


def test_fit_model_is_deterministic() -> None:
    X, y = _data()
    params = {"n_estimators": 20, "subsample": 0.7, "subsample_freq": 1}
    a = fit_model(X, y, params, "balanced", 3).predict_proba(X)
    b = fit_model(X, y, params, "balanced", 3).predict_proba(X)
    np.testing.assert_array_equal(a, b)


def test_balanced_weights_raise_positive_scores() -> None:
    X, y = _data()
    params = {"n_estimators": 20, "min_child_samples": 5}
    plain = positive_proba(fit_model(X, y, params, None, 0), X)
    balanced = positive_proba(fit_model(X, y, params, "balanced", 0), X)
    assert balanced[y == 1].mean() > plain[y == 1].mean()


def test_fit_model_rejects_unknown_class_weight() -> None:
    X, y = _data()
    with pytest.raises(ValueError):
        fit_model(X, y, {"n_estimators": 5}, "inverse", 0)
