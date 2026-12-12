"""Reviewer ablation report: scores, fold-bootstrap differences, post-processing on val.

Reads finished runs only (``results/<exp>_s<seed>/metrics.json``), writes
``<out_dir>/ablation.json`` and ``<out_dir>/ablation.md`` and prints the
Markdown. Usage::

    uv run python scripts/ablation_report.py --config configs/ablation_report.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from uwbfall.ablation import build_report, to_markdown
from uwbfall.runs import load_config

LOG = logging.getLogger("ablation_report")


def main() -> None:
    """Build the report from the config and write it as JSON and Markdown."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    config = load_config(args.config)
    report = build_report(config)
    markdown = to_markdown(report)
    out_dir = Path(config["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path, md_path = out_dir / "ablation.json", out_dir / "ablation.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(markdown, encoding="utf-8")
    LOG.info("wrote %s and %s", json_path, md_path)
    print(markdown)


if __name__ == "__main__":
    main()
