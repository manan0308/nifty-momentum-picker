from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import compute_extended_trade_features as extended
import enrich_trades as enrich
import mine_trade_patterns as mining


def test_clean_ticker_and_safe_name() -> None:
    assert enrich.clean_ticker(" abc.ns ") == "ABC"
    assert enrich.safe_name("A&B Ltd") == "A_B_LTD"
    assert extended.safe_ticker("M&M") == "M_M"


def test_enrich_normalize_ohlcv_uses_adj_close_and_keeps_last_duplicate() -> None:
    raw = pd.DataFrame(
        {
            "Open": ["1", "2", "3"],
            "High": ["2", "3", "4"],
            "Low": ["0.5", "1.5", "2.5"],
            "Adj Close": ["10", "11", np.nan],
            "Volume": ["100", "200", "300"],
        },
        index=pd.to_datetime(["2020-01-01", "2020-01-01", "2020-01-02"]),
    )

    out = enrich.normalize_ohlcv(raw)

    assert out.index.tolist() == [pd.Timestamp("2020-01-01")]
    assert out.loc[pd.Timestamp("2020-01-01"), "close"] == 11.0
    assert out.loc[pd.Timestamp("2020-01-01"), "volume"] == 200.0


def test_extended_normalize_ohlcv_replaces_infinite_values() -> None:
    raw = pd.DataFrame(
        {"open": [1], "high": [2], "low": [0.5], "close": [10], "volume": [np.inf]},
        index=pd.to_datetime(["2020-01-01"]),
    )
    out = extended.normalize_ohlcv(raw)
    assert pd.isna(out.loc[pd.Timestamp("2020-01-01"), "volume"])


def test_snap_next_handles_weekends_after_last_date() -> None:
    index = pd.DatetimeIndex(pd.to_datetime(["2020-01-01", "2020-01-03"]))
    assert enrich.snap_next(index, pd.Timestamp("2020-01-02")) == pd.Timestamp("2020-01-03")
    assert enrich.snap_next(index, pd.Timestamp("2020-01-04")) is None
    assert enrich.snap_next(index, None) is None


def test_read_trade_log_validates_required_columns_and_normalizes_dates(tmp_path) -> None:
    good = tmp_path / "trades.csv"
    pd.DataFrame(
        {
            "Stock Name": ["A"],
            "Ticker": ["abc.ns"],
            "Buy Date": ["2020-01-01 15:30"],
            "Sell Date": [""],
        }
    ).to_csv(good, index=False)

    parsed = enrich.read_trade_log(good)
    assert parsed.loc[0, "Ticker"] == "ABC"
    assert parsed.loc[0, "Buy Date"] == pd.Timestamp("2020-01-01")
    assert pd.isna(parsed.loc[0, "Sell Date"])

    bad = tmp_path / "bad.csv"
    pd.DataFrame({"Ticker": ["ABC"]}).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="missing required"):
        enrich.read_trade_log(bad)


def test_mining_base_features_and_closed_stats() -> None:
    df = pd.DataFrame(
        {
            "alpha_buy": [1, 2, 3],
            "beta_buy": [0, 0, 1],
            "alpha_sell": [1, 2, 3],
            "is_closed": [True, True, False],
            "return_pct_realized": [10.0, -5.0, np.nan],
            "return_pct_if_held": [20.0, -10.0, 30.0],
        }
    )

    assert mining.base_feature_names(df) == ["alpha", "beta"]
    stats = mining.closed_stats(pd.Series([True, True, True]), df)
    assert stats["rows"] == 3
    assert stats["closed_rows"] == 2
    assert stats["hit_rate_pct"] == 50.0
    assert stats["mean_if_held_pct"] == pytest.approx(40.0 / 3.0)


def test_mining_md_table_escapes_empty_frames_and_formats_numbers() -> None:
    assert mining.md_table(pd.DataFrame()) == "_No rows._"
    table = mining.md_table(pd.DataFrame({"a": [1.234], "b": ["x"]}), floatfmt=".1f")
    assert "1.2" in table
