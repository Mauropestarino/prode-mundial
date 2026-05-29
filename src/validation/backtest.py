from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class BacktestReport:
    mean: float
    median: float
    p90: float
    p99: float
    baseline_mean: float
    improvement_pct: float


def run_backtest(strategy_scores: list[float], baseline_scores: list[float]) -> BacktestReport:
    s = np.array(strategy_scores, dtype=float)
    b = np.array(baseline_scores, dtype=float)
    mean = float(np.mean(s)) if len(s) else 0.0
    baseline_mean = float(np.mean(b)) if len(b) else 1.0
    improvement = 100.0 * (mean - baseline_mean) / max(1e-9, baseline_mean)
    return BacktestReport(
        mean=mean,
        median=float(np.median(s)) if len(s) else 0.0,
        p90=float(np.percentile(s, 90)) if len(s) else 0.0,
        p99=float(np.percentile(s, 99)) if len(s) else 0.0,
        baseline_mean=baseline_mean,
        improvement_pct=improvement,
    )
