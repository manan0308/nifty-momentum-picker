from __future__ import annotations

import pandas as pd

from scripts.evo.benchmark_strategy_research import strategy_score


def _rows(strategy: str, *, full: float, holdout: float, stress: float, dd: float, turnover: float) -> pd.DataFrame:
    common = {
        "strategy": strategy,
        "execution_mode": "next_close",
        "sharpe": 1.5,
        "max_drawdown_pct": dd,
        "avg_turnover_pct": turnover,
        "missing_execution_closes": 0,
    }
    return pd.DataFrame(
        [
            {**common, "slice": "full_2020_2026", "cagr_pct": full},
            {**common, "slice": "holdout_post_2024", "cagr_pct": holdout, "sharpe": 1.0},
            {**common, "slice": "2025", "cagr_pct": stress},
        ]
    )


def test_strategy_score_rewards_holdout_and_stress_year() -> None:
    robust, _ = strategy_score("robust", _rows("robust", full=42.0, holdout=30.0, stress=14.0, dd=-18.0, turnover=80.0))
    overfit, _ = strategy_score("overfit", _rows("overfit", full=58.0, holdout=6.0, stress=-8.0, dd=-30.0, turnover=165.0))
    assert robust > overfit


def test_strategy_score_rejects_missing_required_slices() -> None:
    frame = _rows("broken", full=30.0, holdout=20.0, stress=5.0, dd=-20.0, turnover=80.0)
    frame = frame[frame["slice"].ne("2025")]
    score, details = strategy_score("broken", frame)
    assert score == 0.0
    assert details["failure_reason"] == "missing_required_slices"

