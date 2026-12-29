from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import run_weighting_experiments as weighting


def test_cap_and_normalize_respects_bounds_and_sum() -> None:
    result = weighting.cap_and_normalize(pd.Series({"A": 100.0, "B": 1.0, "C": 1.0, "D": 1.0}), floor=0.1, cap=0.5)
    assert sum(result.values()) == pytest.approx(1.0)
    assert all(0.1 <= value <= 0.5 for value in result.values())


def test_cap_and_normalize_falls_back_to_equal_for_bad_inputs() -> None:
    result = weighting.cap_and_normalize(pd.Series({"A": np.nan, "B": np.inf}), floor=0.1, cap=0.9)
    assert result == pytest.approx({"A": 0.5, "B": 0.5})


def test_weighting_functions_return_full_weight_maps() -> None:
    features = pd.DataFrame(
        {
            "symbol": ["A", "B", "C"],
            "controlled_score": [10.0, 5.0, 0.0],
            "realized_vol_21d_pct": [20.0, 10.0, 40.0],
        }
    )
    assert weighting.equal_weight(features) == pytest.approx({"A": 1 / 3, "B": 1 / 3, "C": 1 / 3})
    assert sum(weighting.rank_tilt(features).values()) == pytest.approx(1.0)
    assert sum(weighting.score_tilt(features).values()) == pytest.approx(1.0)
    assert sum(weighting.inverse_vol(features).values()) == pytest.approx(1.0)
    assert sum(weighting.score_inverse_vol(features).values()) == pytest.approx(1.0)


def test_parse_weights_normalizes_and_skips_bad_parts() -> None:
    assert weighting.parse_weights("aaa:2,BBB:1,bad,nope:x") == pytest.approx({"AAA": 2 / 3, "BBB": 1 / 3})
    assert weighting.parse_weights(np.nan) == {}


def test_build_weighted_periods_uses_feature_lookup_and_keeps_symbol_order() -> None:
    periods = pd.DataFrame(
        {
            "entry_date": [pd.Timestamp("2020-01-01")],
            "exit_date": [pd.Timestamp("2020-01-10")],
            "symbols": ["AAA,BBB"],
        }
    )
    lookup = {
        (pd.Timestamp("2020-01-01"), "AAA"): {
            "symbol": "AAA",
            "controlled_score": 10.0,
            "score_percentile": 99.0,
            "realized_vol_21d_pct": 20.0,
            "xrank_ret_126d_pct": 90.0,
            "xrank_ret_63d_pct": 80.0,
        },
        (pd.Timestamp("2020-01-01"), "BBB"): {
            "symbol": "BBB",
            "controlled_score": 1.0,
            "score_percentile": 20.0,
            "realized_vol_21d_pct": 10.0,
            "xrank_ret_126d_pct": 30.0,
            "xrank_ret_63d_pct": 20.0,
        },
    }

    out = weighting.build_weighted_periods(periods, lookup, "score_tilt_5_15")
    assert out.loc[0, "weights"].startswith("AAA:")
    assert ",BBB:" in out.loc[0, "weights"]


def test_run_weighted_backtest_missing_price_sleeve_stays_cash(monkeypatch) -> None:
    market_dates = pd.DatetimeIndex(pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"]))
    close = {
        "AAA": pd.Series([np.nan, 10.0, 11.0, 12.0], index=market_dates),
        "BBB": pd.Series([np.nan, np.nan, np.nan, np.nan], index=market_dates),
    }
    periods = pd.DataFrame(
        {
            "period_id": [1],
            "period_label": ["p1"],
            "entry_date": [pd.Timestamp("2020-01-01")],
            "exit_date": [pd.Timestamp("2020-01-04")],
            "symbols": ["AAA,BBB"],
            "weights": ["AAA:0.6,BBB:0.4"],
        }
    )

    monkeypatch.setattr(weighting, "START_CAPITAL", 1_000.0)
    monkeypatch.setattr(weighting, "groww_delivery_cost", lambda value, side: 0.0)
    monkeypatch.setattr(weighting, "load_market_dates", lambda price_dir, start, end: market_dates)
    monkeypatch.setattr(weighting, "load_close_series", lambda symbols, dates: close)

    curve, trades = weighting.run_weighted_backtest(periods, "custom")

    first_trade = trades.iloc[0]
    assert first_trade["buy_value"] == pytest.approx(600.0)
    assert first_trade["symbols"] == "AAA"
    assert first_trade["weights"] == "AAA:0.600000"
    assert first_trade["missing_count"] == 1
    assert curve.iloc[0]["cash"] == pytest.approx(400.0)
    assert curve.iloc[-1]["nav"] == pytest.approx(1_120.0)
    assert trades.iloc[-1]["is_final_liquidation"] is True


def test_weighting_metric_slice_excludes_final_liquidation_from_average_turnover(monkeypatch) -> None:
    monkeypatch.setattr(weighting, "START_CAPITAL", 1_000.0)
    curve = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-02", "2020-01-03"]),
            "nav": [990.0, 1_100.0],
            "daily_return": [-0.01, 1_100.0 / 990.0 - 1.0],
        }
    )
    trades = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-02", "2020-01-03"]),
            "turnover_pct_nav": [60.0, 100.0],
            "cost": [10.0, 5.0],
            "is_final_liquidation": [False, True],
        }
    )

    result = weighting.metric_slice("s", "equal", curve, trades, "full", None)
    assert result["total_return_pct"] == pytest.approx(10.0)
    assert result["avg_turnover_pct"] == pytest.approx(60.0)
