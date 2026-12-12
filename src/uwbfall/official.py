"""Access to the organisers' code shipped in ``data/raw/src/abc2027``.

The official package pins old library versions, so it is not installed into
our environment. Its self-contained modules (``evaluate``, ``streams``) are
loaded straight from their files instead. Nothing here changes their logic.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path
from types import ModuleType

LOG = logging.getLogger(__name__)

# Modules that import nothing from abc2027 itself and can be loaded alone.
_STANDALONE = {"evaluate", "streams"}


def load_official(name: str, raw_root: Path) -> ModuleType:
    """Load ``abc2027.<name>`` from ``<raw_root>/src/abc2027/<name>.py``.

    The module is registered under ``abc2027_official.<name>`` so it never
    clashes with an installed ``abc2027`` package. Repeated calls reuse it.

    Raises:
        ValueError: for modules that depend on other ``abc2027`` modules.
        FileNotFoundError: if the source file is missing.
    """
    if name not in _STANDALONE:
        raise ValueError(f"official module {name!r} is not supported")
    path = Path(raw_root) / "src" / "abc2027" / f"{name}.py"
    if not path.is_file():
        raise FileNotFoundError(path)
    key = f"abc2027_official.{name}"
    cached = sys.modules.get(key)
    if cached is not None and Path(cached.__file__ or "") == path:
        return cached
    spec = importlib.util.spec_from_file_location(key, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    # Dataclasses look their module up in sys.modules while the module executes.
    sys.modules[key] = module
    spec.loader.exec_module(module)
    LOG.debug("loaded official module %s from %s", name, path)
    return module
