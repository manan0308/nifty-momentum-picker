from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import run_persistence_experiments as persistence
import validate_universe_rules as universe


def _group(n: int = 12) -> pd.DataFrame:
    symbols = [f"S{i:02d}" for i in range(n)]
    return pd.DataFrame(
        {
            "symbol": symbols,
            "trend_gate": [True] * n,
            "controlled_score": list(range(n, 0, -1)),
            "score_percentile": list(range(100, 100 - n, -1)),
            "xrank_ret_126d_pct": list(range(90, 90 - n, -1)),
            "xrank_ret_63d_pct": list(range(80, 80 - n, -1)),
            "anti_chase_score": list(range(n, 0, -1)),
            "actual_like_score": list(range(n, 0, -1)),
            "ret_63d_pct": [5.0] * n,
            "price_vs_20dema_pct": [5.0] * n,
            "price_vs_200dema_pct": [10.0] * n,
            "forward_return_pct": [np.nan] + [1.0] * (n - 1),
        }
    )


def test_ranked_uses_signal_features_not_future_return_availability() -> None:
    group = _group()
    ranked = persistence.ranked(group, "controlled_score")
    assert ranked.iloc[0]["symbol"] == "S00"
    assert pd.isna(ranked.iloc[0]["forward_return_pct"])


def test_fresh_selects_top_ten_by_score() -> None:
    selected = persistence.fresh("controlled_score")(_group(), [], {})
    assert selected == [f"S{i:02d}" for i in range(10)]


def test_rotate_worst_keeps_best_existing_holdings_then_fills() -> None:
    group = _group()
    holdings = ["S09", "S00", "S03", "S11", "S05", "S01", "S08", "S02"]
    selected = persistence.rotate_worst("controlled_score", rotate_n=3)(group, holdings, {})

    assert selected[:7] == ["S00", "S01", "S02", "S03", "S05", "S08", "S09"]
    assert len(selected) == 10
    assert len(set(selected)) == 10
    assert selected[-3:] == ["S04", "S06", "S07"]


def test_fill_to_ten_deduplicates_and_uses_trend_gated_fallback() -> None:
    group = _group()
    selected = persistence.fill_to_ten(group, ["S05", "S05", "S00"])
    assert selected[:2] == ["S05", "S00"]
    assert len(selected) == 10
    assert len(set(selected)) == 10


def test_winner_trailing_hold_prioritizes_valid_big_prior_winner() -> None:
    group = _group()
    chooser = persistence.winner_trailing_hold(winner_threshold_pct=10.0, max_winners=1)
    selected = chooser(group, ["S11", "S00"], {"last_returns": {"S11": 25.0, "S00": 2.0}})

    assert selected[0] == "S11"
    assert len(selected) == 10


def test_winner_trailing_hold_rejects_winner_that_loses_trend() -> None:
    group = _group()
    group.loc[group["symbol"].eq("S11"), "trend_gate"] = False
    chooser = persistence.winner_trailing_hold(winner_threshold_pct=10.0, max_winners=1)
    selected = chooser(group, ["S11", "S00"], {"last_returns": {"S11": 25.0, "S00": 2.0}})

    assert "S11" not in selected


def test_adaptive_breadth_switches_to_actual_like_when_breadth_is_weak() -> None:
    group = _group()
    group["trend_gate"] = [True, True, True, True] + [False] * 8
    group["actual_like_score"] = [1.0, 2.0, 3.0, 99.0] + [100.0] * 8

    selected = persistence.adaptive_breadth(group, [], {})

    assert selected[0] == "S03"
    assert set(selected).issubset({"S00", "S01", "S02", "S03"})


def test_core_satellite_fills_core_then_satellite_without_duplicates() -> None:
    group = _group()
    group["anti_chase_score"] = list(range(1, len(group) + 1))
    selected = persistence.core_satellite("controlled_score", "anti_chase_score", core_slots=6, rotate_core_n=2)(
        group,
        ["S00", "S01", "S02", "S03", "S04", "S05"],
        {},
    )

    assert selected[:4] == ["S00", "S01", "S02", "S03"]
    assert len(selected) == 10
    assert len(set(selected)) == 10
    assert "S11" in selected


def test_basket_return_does_not_filter_on_future_return_before_top_n() -> None:
    group = pd.DataFrame(
        {
            "symbol": ["A", "B", "C"],
            "controlled_score": [100.0, 90.0, 80.0],
            "xrank_ret_126d_pct": [10.0, 20.0, 30.0],
            "forward_return_pct": [np.nan, 10.0, 20.0],
        }
    )
    value, count, symbols = universe.basket_return(group, pd.Series([True, True, True]), top_n=2)

    assert count == 2
    assert symbols == "A,B"
    assert value == pytest.approx(10.0)
