"""Tests for report summaries."""

from __future__ import annotations

from uwbfall.reporting import summarise_report


def test_summarise_report_picks_theta_03() -> None:
    theta = {"tp": 3, "fp": 1, "fn": 2, "false_alarms_per_hour": 0.5,
             "start_error_median_abs": 0.2, "end_error_median_abs": 0.3,
             "mean_tiou": 0.6, "latency_median": 0.1}  # fmt: skip
    report = {
        "ranking_score": {"f1_mean": 0.4},
        "by_theta": {
            "0.1": {**theta, "f1": 0.5},
            "0.3": {**theta, "f1": 0.4},
            "0.5": {**theta, "tp": 9, "f1": 0.3},
        },
    }
    summary = summarise_report(report)
    assert summary["f1_mean"] == 0.4
    assert summary["f1"] == {"0.1": 0.5, "0.3": 0.4, "0.5": 0.3}
    assert summary["tp"] == 3
    assert summary["latency_median"] == 0.1
