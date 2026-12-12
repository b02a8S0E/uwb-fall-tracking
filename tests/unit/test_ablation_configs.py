"""Reviewer ablation configs: each changes exactly one setting of a submitted run.

The submitted runs (``mctx_c10_a``, ``lstm_mctx_c10_a``, ``ens_all6_c10_a``) are
frozen. Every ablation, reproduction and ablation-ensemble config must extend
them with the intended difference only and must never reuse a submitted name.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import lightgbm
import pytest

from uwbfall.baseline_a import feature_config
from uwbfall.runs import load_config

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
SUBMITTED = {"mctx_c10_a", "lstm_mctx_c10_a", "ens_all6_c10_a"}


def _flatten(cfg: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Nested mapping -> ``{"a.b.c": value}``; lists stay values."""
    out: dict[str, Any] = {}
    for key, value in cfg.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(_flatten(value, f"{name}."))
        else:
            out[name] = value
    return out


def _load(name: str) -> dict[str, Any]:
    return load_config(CONFIGS / f"{name}.yaml")


def _differences(config: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    """Flattened keys (besides ``exp_name``) that differ, with the config's value.

    A key missing from one side counts as a difference; a key missing from
    ``config`` maps to the sentinel ``"<missing>"``.
    """
    ours, ref = _flatten(config), _flatten(reference)
    keys = (set(ours) | set(ref)) - {"exp_name"}
    return {
        k: ours.get(k, "<missing>")
        for k in sorted(keys)
        if ours.get(k, "<missing>") != ref.get(k, "<missing>")
    }


@pytest.mark.parametrize(
    ("name", "reference", "expected"),
    [
        ("abl_nofill_mctx_c10_a", "mctx_c10_a", {"features.fill_repeats": False}),
        (
            "abl_nofill_lstm_mctx_c10_a",
            "lstm_mctx_c10_a",
            {"features.fill_repeats": False},
        ),
        ("abl_nomctx_c10_a", "mctx_c10_a", {"features.motion_context_s": []}),
        ("abl_nomctx_lstm_c10_a", "lstm_mctx_c10_a", {"features.motion_context_s": []}),
        ("repro_mctx_c10_a", "mctx_c10_a", {}),
        ("repro_lstm_mctx_c10_a", "lstm_mctx_c10_a", {}),
    ],
)
def test_ablation_changes_one_setting(
    name: str, reference: str, expected: dict[str, Any]
) -> None:
    config = _load(name)
    assert _differences(config, _load(reference)) == expected
    assert config["exp_name"] == name


def test_lgbm_defaults_reset_every_tuned_argument() -> None:
    config = _load("abl_lgbm_defaults_mctx_c10_a")
    reference = _load("mctx_c10_a")
    assert set(config["lgbm"]) == set(reference["lgbm"])
    defaults = lightgbm.LGBMClassifier().get_params()
    for key, value in config["lgbm"].items():
        assert value == defaults[key], key
    assert config["class_weight"] == "balanced"
    differences = _differences(config, reference)
    assert differences, "the defaults run must differ from the tuned run"
    assert all(k.startswith("lgbm.") for k in differences), differences


ENSEMBLES = [
    ("ens_abl_nofill_c10_a", "abl_nofill_lstm_mctx_c10_a", "abl_nofill_mctx_c10_a"),
    ("ens_abl_nomctx_c10_a", "abl_nomctx_lstm_c10_a", "abl_nomctx_c10_a"),
    ("ens_abl_lgbm_defaults_c10_a", "lstm_mctx_c10_a", "abl_lgbm_defaults_mctx_c10_a"),
    # Same-environment reference: rerun BiLSTM members, submitted LightGBM members
    # (which reproduce exactly).
    ("ens_repro_c10_a", "repro_lstm_mctx_c10_a", "mctx_c10_a"),
]


@pytest.mark.parametrize(("name", "lstm_run", "lgbm_run"), ENSEMBLES)
def test_ablation_ensembles_mirror_the_submission(
    name: str, lstm_run: str, lgbm_run: str
) -> None:
    config = _load(name)
    submitted = _load("ens_all6_c10_a")
    assert config["members"] == [
        {"run": lstm_run, "seeds": [0, 1, 2], "weight": 0.5},
        {"run": lgbm_run, "seeds": [0, 1, 2], "weight": 0.5},
    ]
    assert config["postprocess_grid"] == submitted["postprocess_grid"]
    assert config["exp_name"] == name
    # Everything but the name and the members is the submitted ensemble's.
    assert (
        _differences(
            {k: v for k, v in config.items() if k != "members"},
            {k: v for k, v in submitted.items() if k != "members"},
        )
        == {}
    )


NEW_CONFIGS = sorted(
    p
    for pattern in ("abl_*.yaml", "repro_*.yaml", "ens_abl_*.yaml", "ens_repro_*.yaml")
    for p in CONFIGS.glob(pattern)
)


def test_new_configs_exist() -> None:
    """Guards the parametrised check below against an empty glob."""
    assert {p.stem for p in NEW_CONFIGS} >= {
        "abl_nofill_mctx_c10_a",
        "abl_nofill_lstm_mctx_c10_a",
        "abl_nomctx_c10_a",
        "abl_nomctx_lstm_c10_a",
        "abl_lgbm_defaults_mctx_c10_a",
        "repro_mctx_c10_a",
        "repro_lstm_mctx_c10_a",
        "ens_abl_nofill_c10_a",
        "ens_abl_nomctx_c10_a",
        "ens_abl_lgbm_defaults_c10_a",
        "ens_repro_c10_a",
    }


@pytest.mark.parametrize("path", NEW_CONFIGS, ids=lambda p: p.stem)
def test_new_runs_never_reuse_a_submitted_name(path: Path) -> None:
    config = load_config(path)
    assert config["exp_name"] == path.stem
    assert config["exp_name"] not in SUBMITTED


def test_repeat_only_config() -> None:
    config = _load("abl_repeat_only_a")
    reference = _load("mctx_c10_a")
    features = feature_config(config)
    assert features.windows_s == ()
    assert features.motion_context_s == ()
    assert features.repeat_windows_s == (2.0, 4.0, 8.0, 16.0)
    for key in ("lgbm", "class_weight", "model"):
        assert config[key] == reference[key], key
    assert config["exp_name"] == "abl_repeat_only_a"
