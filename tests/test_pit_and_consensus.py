from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import run_consensus_strategy_experiment as consensus
import run_pit2014_strict_strategies as pit2014


def test_consensus_symbols_votes_rank_and_top_k() -> None:
    base_rows = {
        "a": pd.Series({"symbol_list": ["AAA", "BBB", "CCC"]}),
        "b": pd.Series({"symbol_list": ["BBB", "AAA", "DDD"]}),
        "c": pd.Series({"symbol_list": ["EEE", "AAA", "BBB"]}),
    }

    selected, votes = consensus.consensus_symbols(base_rows, min_votes=2)

    assert selected[:2] == ["AAA", "BBB"]
    vote_map = votes.set_index("symbol")["votes"].to_dict()
    assert vote_map["AAA"] == 3
    assert vote_map["BBB"] == 3

    top_only, _ = consensus.consensus_symbols(base_rows, min_votes=1, top_k_each=1)
    assert top_only == ["AAA", "BBB", "EEE"]


def test_pit_target_builder_carries_forward_only_executed_holdings(monkeypatch) -> None:
    monkeypatch.setattr(pit2014, "SLOTS", 2)
    market_dates = pd.DatetimeIndex(pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"]))
    signal_dates = pd.DatetimeIndex(pd.to_datetime(["2020-01-01", "2020-01-03"]))
    close_series = {
        "AAA": pd.Series([10.0, np.nan, 12.0, 13.0], index=market_dates),
        "BBB": pd.Series([20.0, 21.0, 22.0, 23.0], index=market_dates),
    }
    scored = pd.DataFrame(
        {
            "date": [pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-03"), pd.Timestamp("2020-01-03")],
            "symbol": ["AAA", "BBB", "AAA", "BBB"],
            "trend_gate": [True, True, True, True],
            "controlled_score": [2.0, 1.0, 2.0, 1.0],
            "score_percentile": [90.0, 80.0, 90.0, 80.0],
        }
    )
    seen_holdings: list[list[str]] = []

    def choose(group: pd.DataFrame, holdings: list[str], state: dict[str, object]) -> list[str]:
        seen_holdings.append(list(holdings))
        return ["AAA", "BBB"] if not holdings else holdings

    strategy = pit2014.Strategy("test", "test", "test strategy", choose)

    targets = pit2014.build_targets(scored, signal_dates, market_dates, close_series, strategy)

    assert seen_holdings == [[], ["BBB"]]
    assert targets.loc[0, "symbols"] == "AAA,BBB"
    assert targets.loc[1, "symbols"].startswith("BBB")


def test_pit_metric_slice_full_uses_start_capital_and_excludes_final_turnover(monkeypatch) -> None:
    monkeypatch.setattr(pit2014, "START_CAPITAL", 1_000.0)
    strategy = pit2014.Strategy("test", "simple", "desc", lambda group, holdings, state: [])
    curve = pd.DataFrame(
        {
            "date": pd.to_datetime(["2014-02-03", "2014-02-04", "2014-02-05"]),
            "nav": [990.0, 1_050.0, 1_100.0],
            "daily_return": [-0.01, 1_050.0 / 990.0 - 1.0, 1_100.0 / 1_050.0 - 1.0],
        }
    )
    trades = pd.DataFrame(
        {
            "date": pd.to_datetime(["2014-02-03", "2014-02-05"]),
            "turnover_pct_nav": [50.0, 100.0],
            "cost": [10.0, 5.0],
            "cost_bps_nav": [100.0, 50.0],
            "missing_count": [0, 0],
            "is_final_liquidation": [False, True],
        }
    )

    result = pit2014.metric_slice(strategy, curve, trades, "2014_2026", None, None)

    assert result["start_nav"] == 1_000.0
    assert result["total_return_pct"] == pytest.approx(10.0)
    assert result["avg_rebalance_turnover_pct"] == 50.0
