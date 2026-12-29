from __future__ import annotations

import pandas as pd

from scripts.live.generate_live_signals import add_secondary_scores, build_live_signal


def test_add_secondary_scores_creates_live_strategy_inputs() -> None:
    df = pd.DataFrame(
        {
            "trend_gate": [True],
            "controlled_score": [10.0],
            "xrank_dollar_volume_20d_cr": [70.0],
            "xrank_ret_126d_pct": [80.0],
            "xrank_ret_63d_pct": [60.0],
            "volume_pctile_252d": [50.0],
            "weekly_rsi14": [55.0],
            "price_vs_20dema_pct": [4.0],
        }
    )
    out = add_secondary_scores(df)
    assert {"actual_like_score", "anti_chase_score", "liq_rank", "ret126_rank", "ret63_rank"}.issubset(out.columns)
    assert out["actual_like_score"].iloc[0] > 0


def test_build_live_signal_writes_buy_keep_sell_rows(tmp_path) -> None:
    symbols = [f"S{i}" for i in range(12)]
    scored = pd.DataFrame(
        {
            "symbol": symbols,
            "trend_gate": [True] * len(symbols),
            "controlled_score": list(range(20, 20 - len(symbols), -1)),
            "score_percentile": list(range(100, 100 - len(symbols), -1)),
            "xrank_dollar_volume_20d_cr": list(range(95, 95 - len(symbols), -1)),
            "xrank_ret_126d_pct": list(range(90, 90 - len(symbols), -1)),
            "xrank_ret_63d_pct": list(range(80, 80 - len(symbols), -1)),
            "ret_63d_pct": list(range(len(symbols))),
            "ret_126d_pct": list(range(len(symbols))),
            "turnover_rank": list(range(1, len(symbols) + 1)),
            "close": [100.0] * len(symbols),
            "volume_pctile_252d": [50.0] * len(symbols),
            "price_vs_20dema_pct": [4.0] * len(symbols),
            "weekly_rsi14": [55.0] * len(symbols),
        }
    )
    scored = add_secondary_scores(scored)
    pd.DataFrame(
        [
            {
                "period_id": 1,
                "symbols": ",".join(["S0", "S1", "S2", "OLD"]),
            }
        ]
    ).to_csv(tmp_path / "persistence_rotate3_score_periods.csv", index=False)
    live = build_live_signal(scored, tmp_path, "2026-05-05")
    rotate = live[live["strategy"].eq("rotate3_score")]
    assert len(rotate[rotate["action"].ne("SELL")]) == 10
    assert "OLD" in set(rotate[rotate["action"].eq("SELL")]["symbol"])
    assert (tmp_path / "live_signal_2026-05-05_all_strategies.csv").exists()
