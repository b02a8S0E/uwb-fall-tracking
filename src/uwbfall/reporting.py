"""Compact summaries of official evaluation reports."""

from __future__ import annotations

from typing import Any


def summarise_report(report: dict[str, Any]) -> dict[str, Any]:
    """Pick the numbers we track per run from an official report.

    Ranking score, F1 at each theta, and at theta 0.3: tp/fp/fn, false alarms
    per hour, median start/end error, mean tIoU and median latency.
    """
    at = report["by_theta"]["0.3"]
    return {
        "f1_mean": report["ranking_score"]["f1_mean"],
        "f1": {theta: v["f1"] for theta, v in report["by_theta"].items()},
        "tp": at["tp"],
        "fp": at["fp"],
        "fn": at["fn"],
        "false_alarms_per_hour": at["false_alarms_per_hour"],
        "start_error_median_abs": at["start_error_median_abs"],
        "end_error_median_abs": at["end_error_median_abs"],
        "mean_tiou": at["mean_tiou"],
        "latency_median": at["latency_median"],
    }
