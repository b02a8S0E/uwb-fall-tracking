"""The fold bootstrap reproduces the paper's ensemble gains from the submission."""

from __future__ import annotations

from pathlib import Path

import pytest

from uwbfall.compare import collect, fold_mean_diff, load_run

ROOT = Path(__file__).resolve().parents[2]
ENSEMBLE = ROOT / "submission" / "ensemble"
MODELS = ROOT / "submission" / "models"

pytestmark = pytest.mark.skipif(
    not (ENSEMBLE / "ens_all6_c10_a_s0" / "metrics.json").is_file(),
    reason="submission bundle missing",
)


def test_fold_mean_diff_reproduces_the_paper() -> None:
    ensemble = collect(ENSEMBLE, "ens_all6_c10_a", [0])
    lgbm = collect(MODELS, "mctx_c10_a", [0, 1, 2])
    lstm = collect(MODELS, "lstm_mctx_c10_a", [0, 1, 2])

    vs_lgbm = fold_mean_diff(ensemble, lgbm, n_boot=10000, seed=0)
    assert vs_lgbm["n_folds"] == 6
    assert round(vs_lgbm["fold_diff"]["mean"], 3) == 0.050
    assert vs_lgbm["fold_diff"]["ci95"] == pytest.approx([0.014, 0.085], abs=0.002)

    vs_lstm = fold_mean_diff(ensemble, lstm, n_boot=10000, seed=0)
    assert round(vs_lstm["fold_diff"]["mean"], 3) == 0.041
    assert vs_lstm["fold_diff"]["ci95"] == pytest.approx([0.009, 0.071], abs=0.002)

    scores = load_run(ENSEMBLE / "ens_all6_c10_a_s0")
    assert scores.cv_fa_per_hour == pytest.approx(2.907, abs=1e-3)
    assert scores.val_fa_per_hour == pytest.approx(1.952, abs=1e-3)
