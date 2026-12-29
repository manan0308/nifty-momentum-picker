from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import run_strict_bias_audit as strict


def _expected_groww_cost(value: float, side: str) -> float:
    if value <= 0:
        return 0.0
    brokerage = max(min(0.001 * value, 20.0), 5.0)
    stt = 0.001 * value
    stamp = 0.00015 * value if side == "buy" else 0.0
    exchange = 0.0000297 * value
    sebi = 0.000001 * value
    ipft = 0.000001 * value
    dp = 20.0 if side == "sell" and value >= 100.0 else 0.0
    gst = 0.18 * (brokerage + exchange + sebi + ipft + dp)
    return brokerage + stt + stamp + exchange + sebi + ipft + dp + gst


@pytest.mark.parametrize("value,side", [(50_000.0, "buy"), (50_000.0, "sell"), (1_000.0, "buy"), (1_000.0, "sell")])
def test_groww_delivery_cost_matches_formula(value: float, side: str) -> None:
    assert strict.groww_delivery_cost(value, side) == pytest.approx(_expected_groww_cost(value, side))


def test_groww_delivery_cost_zero_or_negative() -> None:
    assert strict.groww_delivery_cost(0, "buy") == 0.0
    assert strict.groww_delivery_cost(-1, "sell") == 0.0


def test_parse_symbols_is_uppercase_and_ignores_blanks() -> None:
    assert strict.parse_symbols(" abc , DEF,, ghi ") == ["ABC", "DEF", "GHI"]
    assert strict.parse_symbols(np.nan) == []


def test_execution_date_modes_and_non_trading_snap() -> None:
    market_dates = pd.DatetimeIndex(pd.to_datetime(["2020-01-01", "2020-01-03", "2020-01-06"]))

    assert strict.execution_date(market_dates, pd.Timestamp("2020-01-01"), "same_close") == pd.Timestamp("2020-01-01")
    assert strict.execution_date(market_dates, pd.Timestamp("2020-01-01"), "next_close") == pd.Timestamp("2020-01-03")
    assert strict.execution_date(market_dates, pd.Timestamp("2020-01-02"), "same_close") == pd.Timestamp("2020-01-03")
    assert strict.execution_date(market_dates, pd.Timestamp("2020-01-06"), "next_close") is None


def test_load_close_series_preserves_raw_execution_gaps(tmp_path, monkeypatch) -> None:
    price_dir = tmp_path / "prices"
    price_dir.mkdir()
    pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-01", "2020-01-03"]),
            "close": [10.0, 12.0],
        }
    ).to_parquet(price_dir / "AAA.parquet")
    market_dates = pd.DatetimeIndex(pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]))

    monkeypatch.setattr(strict, "PRICE_DIR", price_dir)
    close = strict.load_close_series(["AAA"], market_dates)

    assert close["AAA"].loc[pd.Timestamp("2020-01-01")] == 10.0
    assert pd.isna(close["AAA"].loc[pd.Timestamp("2020-01-02")])
    assert close["AAA"].loc[pd.Timestamp("2020-01-03")] == 12.0


def test_value_holdings_uses_last_known_price_for_mark_to_market_only() -> None:
    dates = pd.DatetimeIndex(pd.to_datetime(["2020-01-01", "2020-01-02"]))
    close = {"AAA": pd.Series([10.0, np.nan], index=dates)}
    values, last_prices = strict.value_holdings({"AAA": 5.0}, close, pd.Timestamp("2020-01-01"), {})
    assert values["AAA"] == 50.0

    values, last_prices = strict.value_holdings({"AAA": 5.0}, close, pd.Timestamp("2020-01-02"), last_prices)
    assert values["AAA"] == 50.0
    assert last_prices["AAA"] == 10.0


def test_run_daily_backtest_missing_execution_price_becomes_cash_and_final_liquidates(monkeypatch) -> None:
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
        }
    )

    monkeypatch.setattr(strict, "START_CAPITAL", 1_000.0)
    monkeypatch.setattr(strict, "SLOTS", 2)
    monkeypatch.setattr(strict, "groww_delivery_cost", lambda value, side: 0.0)
    monkeypatch.setattr(strict, "load_market_dates", lambda price_dir, start, end: market_dates)
    monkeypatch.setattr(strict, "load_close_series", lambda symbols, dates: close)

    curve, trades, missing = strict.run_daily_backtest(periods, "next_close")

    first_trade = trades.iloc[0]
    assert first_trade["valid_count"] == 1
    assert first_trade["missing_count"] == 1
    assert first_trade["symbols"] == "AAA"
    assert first_trade["missing_symbols"] == "BBB"
    assert first_trade["buy_value"] == pytest.approx(500.0)
    assert first_trade["cash_after_rebalance"] == pytest.approx(500.0)
    assert missing["symbol"].tolist() == ["BBB"]

    final_trade = trades.iloc[-1]
    assert final_trade["is_final_liquidation"] is True
    assert final_trade["sell_value"] == pytest.approx(600.0)
    assert curve.iloc[-1]["nav"] == pytest.approx(1_100.0)
    assert curve.iloc[-1]["holdings_count"] == 0


def test_metric_slice_uses_original_start_capital_for_full_slice_and_excludes_final_turnover(monkeypatch) -> None:
    monkeypatch.setattr(strict, "START_CAPITAL", 1_000.0)
    curve = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-04"]),
            "nav": [990.0, 1_050.0, 1_100.0],
            "daily_return": [-0.01, 1_050.0 / 990.0 - 1.0, 1_100.0 / 1_050.0 - 1.0],
        }
    )
    trades = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-02", "2020-01-04"]),
            "turnover_pct_nav": [50.0, 100.0],
            "cost": [10.0, 5.0],
            "missing_count": [0, 0],
            "is_final_liquidation": [False, True],
        }
    )

    full = strict.metric_slice("s", "f", "next_close", curve, trades, "full", None, None)
    assert full["start_nav"] == 1_000.0
    assert full["total_return_pct"] == pytest.approx(10.0)
    assert full["avg_turnover_pct"] == pytest.approx(50.0)
    assert full["total_cost"] == pytest.approx(15.0)

    partial = strict.metric_slice("s", "f", "next_close", curve, trades, "partial", "2020-01-03", None)
    assert partial["start_nav"] == 1_050.0
