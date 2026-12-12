"""Experiment bookkeeping: YAML configs and ``results/<exp_name>/`` run folders.

Every run folder holds a copy of the config, the git commit, the seed and a
start time (``run.json``), plus ``metrics.json`` once results exist.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

LOG = logging.getLogger(__name__)


COMMIT_ENV = "UWB_GIT_COMMIT"
# Optional file with the commit hash, for copies of the code without .git.
COMMIT_FILE = Path(__file__).resolve().parents[2] / ".git_commit"


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Merge ``override`` into a copy of ``base``; nested mappings merge, rest wins."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: Path, _seen: frozenset[Path] = frozenset()) -> dict[str, Any]:
    """Load a YAML config whose top level is a mapping.

    ``extends: <file>`` (relative to this config) loads that config first and
    merges this one over it, so experiment configs only state what differs
    from a frozen baseline. Chains are allowed.

    Raises:
        ValueError: if the file does not hold a mapping or ``extends`` is circular.
        FileNotFoundError: if the config or an extended config is missing.
    """
    path = Path(path).resolve()
    if path in _seen:
        raise ValueError(f"{path}: circular extends")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    parent = data.pop("extends", None)
    if parent is None:
        return data
    base = load_config(path.parent / str(parent), _seen | {path})
    LOG.debug("%s extends %s", path.name, parent)
    return _deep_merge(base, data)


def with_seed(config: dict[str, Any], seed: int) -> dict[str, Any]:
    """Copy of ``config`` for one seed: ``seed`` set, ``_s<seed>`` added to the name."""
    out = dict(config)
    out["seed"] = int(seed)
    out["exp_name"] = f"{config['exp_name']}_s{int(seed)}"
    return out


def git_commit(commit_file: Path = COMMIT_FILE) -> str:
    """Current commit hash (``-dirty`` for local changes) or a recorded fallback.

    Order: ``git`` in the working tree, then the ``UWB_GIT_COMMIT``
    environment variable, then ``commit_file``; ``unknown`` if none works.
    """
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        return f"{commit}-dirty" if dirty else commit
    except (OSError, subprocess.CalledProcessError):
        LOG.debug("git not available, trying recorded commit")
    recorded = os.environ.get(COMMIT_ENV, "").strip()
    if recorded:
        return recorded
    if commit_file.is_file():
        recorded = commit_file.read_text(encoding="utf-8").strip()
        if recorded:
            return recorded
    LOG.warning("git commit not available")
    return "unknown"


def start_run(results_root: Path, config: dict[str, Any]) -> Path:
    """Create ``results_root/<exp_name>/`` with ``config.yaml`` and ``run.json``.

    Raises:
        KeyError: if ``exp_name`` or ``seed`` is missing from the config.
    """
    name = config["exp_name"]
    seed = config["seed"]
    run_dir = Path(results_root) / str(name)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    info = {
        "exp_name": name,
        "seed": seed,
        "git_commit": git_commit(),
        "started": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (run_dir / "run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    LOG.info("run %s in %s (commit %s)", name, run_dir, info["git_commit"])
    return run_dir


def write_metrics(run_dir: Path, metrics: dict[str, Any]) -> Path:
    """Write ``metrics.json`` into ``run_dir`` and return its path."""
    path = Path(run_dir) / "metrics.json"
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    LOG.info("wrote %s", path)
    return path
