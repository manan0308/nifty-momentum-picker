#!/usr/bin/env python3
"""Persistence and conviction experiments for the mined top-700 strategy.

This script starts from backtests/observed_calendar_top700/current/candidate_snapshot_scores.parquet,
then tests whether lower-turnover continuation rules can preserve the mined
technical alpha while avoiding the 2025 over-churn problem.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = PROJECT_ROOT / "backtests/observed_calendar_top700/current"
SNAPSHOT_PATH = BASE_DIR / "candidate_snapshot_scores.parquet"
PERIOD_RETURNS_PATH = BASE_DIR / "period_basket_returns.csv"
START_CAPITAL = 500_000.0
SLOTS = 10


@dataclass(frozen=True)
class Strategy:
    name: str
    description: str
    chooser: Callable[[pd.DataFrame, list[str], dict[str, Any]], list[str]]


def groww_delivery_cost(value: float, side: str) -> float:
    """Approximate Groww delivery charges from the provided pricing page."""
    if value <= 1e-9:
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


def md_table(frame: pd.DataFrame, digits: int = 2) -> str:
    if frame.empty:
        return "_No rows._"
    lines = [
        "| " + " | ".join(frame.columns) + " |",
        "| " + " | ".join(["---"] * len(frame.columns)) + " |",
    ]
    for _, row in frame.iterrows():
        vals = []
        for value in row.tolist():
            if pd.isna(value):
                vals.append("")
            elif isinstance(value, (float, np.floating)):
                vals.append(f"{float(value):.{digits}f}")
            else:
                vals.append(str(value).replace("|", "\\|"))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def load_scored() -> pd.DataFrame:
    df = pd.read_parquet(SNAPSHOT_PATH)
    df["entry_date"] = pd.to_datetime(df["entry_date"])
    df["exit_date"] = pd.to_datetime(df["exit_date"])

    df["liq_rank"] = df["xrank_dollar_volume_20d_cr"].fillna(0.0) / 100.0
    df["ret126_rank"] = df["xrank_ret_126d_pct"].fillna(0.0) / 100.0
    df["ret63_rank"] = df["xrank_ret_63d_pct"].fillna(0.0) / 100.0
    mid_ret126 = (1.0 - ((df["xrank_ret_126d_pct"].fillna(0.0) - 80.0).abs() / 80.0)).clip(0.0, 1.0)

    # "Actual-like" was built from the 2025 forensic pattern: the original
    # strategy preferred liquid, strong-but-not-always-top-decile momentum names.
    df["actual_like_score"] = (
        df["trend_gate"].astype(float) * 2.5
        + df["controlled_score"].fillna(0.0) * 0.45
        + df["liq_rank"] * 1.5
        + mid_ret126 * 1.5
        + df["ret63_rank"] * 0.5
        + df["volume_pctile_252d"].le(75).astype(float) * 0.6
        + df["weekly_rsi14"].between(45, 75).astype(float) * 0.4
    )

    df["anti_chase_score"] = (
        df["controlled_score"].fillna(0.0)
        + df["volume_pctile_252d"].le(70).astype(float)
        + df["xrank_ret_126d_pct"].between(40, 90).astype(float)
        + df["price_vs_20dema_pct"].between(0, 12).astype(float) * 0.6
        - df["xrank_ret_126d_pct"].gt(95).astype(float)
    )
    return df


def ranked(
    group: pd.DataFrame,
    score_col: str,
    mask: pd.Series | None = None,
) -> pd.DataFrame:
    if mask is None:
        mask = group["trend_gate"].fillna(False)
    # Selection must never depend on whether the future return is available.
    # Missing future prices are handled by the strict daily backtester/audits,
    # not silently removed before ranking.
    out = group[mask].copy()
    return out.sort_values([score_col, "score_percentile", "symbol"], ascending=[False, False, True])


def fresh(score_col: str, mask_fn: Callable[[pd.DataFrame], pd.Series] | None = None) -> Callable[[pd.DataFrame, list[str], dict[str, Any]], list[str]]:
    def choose(group: pd.DataFrame, holdings: list[str], state: dict[str, Any] | None = None) -> list[str]:
        mask = mask_fn(group) if mask_fn else None
        return ranked(group, score_col, mask)["symbol"].head(SLOTS).tolist()

    return choose


def rotate_worst(
    score_col: str,
    rotate_n: int,
    mask_fn: Callable[[pd.DataFrame], pd.Series] | None = None,
) -> Callable[[pd.DataFrame, list[str], dict[str, Any]], list[str]]:
    def choose(group: pd.DataFrame, holdings: list[str], state: dict[str, Any] | None = None) -> list[str]:
        mask = mask_fn(group) if mask_fn else None
        candidates = ranked(group, score_col, mask)
        symbols = candidates["symbol"].tolist()
        rank = {symbol: idx for idx, symbol in enumerate(symbols)}
        valid = [symbol for symbol in holdings if symbol in rank]
        kept = sorted(valid, key=lambda symbol: rank[symbol])[: max(0, SLOTS - rotate_n)]
        chosen = kept[:]
        for symbol in symbols:
            if len(chosen) >= SLOTS:
                break
            if symbol not in chosen:
                chosen.append(symbol)
        return chosen

    return choose


def sticky_rank(score_col: str, keep_rank: int) -> Callable[[pd.DataFrame, list[str], dict[str, Any]], list[str]]:
    def choose(group: pd.DataFrame, holdings: list[str], state: dict[str, Any] | None = None) -> list[str]:
        candidates = ranked(group, score_col)
        symbols = candidates["symbol"].tolist()
        rank = {symbol: idx + 1 for idx, symbol in enumerate(symbols)}
        chosen = sorted([symbol for symbol in holdings if rank.get(symbol, 10**9) <= keep_rank], key=lambda symbol: rank[symbol])
        for symbol in symbols:
            if len(chosen) >= SLOTS:
                break
            if symbol not in chosen:
                chosen.append(symbol)
        return chosen

    return choose


def core_satellite(
    core_score: str,
    satellite_score: str,
    core_slots: int,
    rotate_core_n: int,
) -> Callable[[pd.DataFrame, list[str], dict[str, Any]], list[str]]:
    def choose(group: pd.DataFrame, holdings: list[str], state: dict[str, Any] | None = None) -> list[str]:
        core = ranked(group, core_score)
        satellite = ranked(group, satellite_score)
        core_symbols = core["symbol"].tolist()
        core_rank = {symbol: idx for idx, symbol in enumerate(core_symbols)}

        valid_core = [symbol for symbol in holdings if symbol in core_rank]
        chosen = sorted(valid_core, key=lambda symbol: core_rank[symbol])[: max(0, core_slots - rotate_core_n)]
        for symbol in core_symbols:
            if len(chosen) >= core_slots:
                break
            if symbol not in chosen:
                chosen.append(symbol)
        for symbol in satellite["symbol"].tolist():
            if len(chosen) >= SLOTS:
                break
            if symbol not in chosen:
                chosen.append(symbol)
        return chosen

    return choose


def winner_trailing_hold(
    score_col: str = "controlled_score",
    rotate_n: int = 3,
    winner_threshold_pct: float = 10.0,
    max_winners: int | None = None,
    min_price_vs_20dema_pct: float = 0.0,
) -> Callable[[pd.DataFrame, list[str], dict[str, Any]], list[str]]:
    """Keep explosive winners by trend trail instead of fresh-entry score.

    Entry scoring penalizes overextension. That helps avoid late buys, but it
    can sell an existing markup too early. This policy first keeps prior-window
    winners that are still in trend and above their 20DEMA, then applies the
    normal rotate-worst fill logic to the remaining slots.
    """

    def choose(group: pd.DataFrame, holdings: list[str], state: dict[str, Any] | None = None) -> list[str]:
        state = state or {}
        last_returns: dict[str, float] = state.get("last_returns", {})

        candidates = ranked(group, score_col)
        symbols = candidates["symbol"].tolist()
        rank = {symbol: idx for idx, symbol in enumerate(symbols)}
        by_symbol = group.set_index("symbol")

        winner_keeps = []
        for symbol in holdings:
            if symbol not in by_symbol.index:
                continue
            row = by_symbol.loc[symbol]
            if not bool(row.get("trend_gate", False)):
                continue
            if float(row.get("price_vs_20dema_pct", np.nan)) < min_price_vs_20dema_pct:
                continue
            if float(row.get("price_vs_200dema_pct", np.nan)) < 0.0:
                continue
            if float(last_returns.get(symbol, -999.0)) >= winner_threshold_pct:
                winner_keeps.append(symbol)

        winner_keeps = sorted(winner_keeps, key=lambda symbol: last_returns.get(symbol, 0.0), reverse=True)
        if max_winners is not None:
            winner_keeps = winner_keeps[:max_winners]

        desired_kept = max(0, SLOTS - rotate_n)
        chosen = winner_keeps[:]
        normal_keeps = sorted(
            [symbol for symbol in holdings if symbol not in chosen and symbol in rank],
            key=lambda symbol: rank[symbol],
        )
        for symbol in normal_keeps:
            if len(chosen) >= desired_kept:
                break
            chosen.append(symbol)
        for symbol in symbols:
            if len(chosen) >= SLOTS:
                break
            if symbol not in chosen:
                chosen.append(symbol)
        return chosen

    return choose


def adaptive_breadth(group: pd.DataFrame, holdings: list[str], state: dict[str, Any] | None = None) -> list[str]:
    weak_breadth = group["trend_gate"].mean() * 100.0 < 48.0
    weak_medium_momentum = group["ret_63d_pct"].median() < 0.0
    if weak_breadth or weak_medium_momentum:
        return fresh("actual_like_score")(group, holdings, state or {})
    return rotate_worst("controlled_score", rotate_n=3)(group, holdings, state or {})


def fill_to_ten(group: pd.DataFrame, chosen: list[str]) -> list[str]:
    if len(chosen) >= SLOTS:
        return chosen[:SLOTS]
    fallback = ranked(group, "controlled_score")["symbol"].tolist()
    out = list(dict.fromkeys(chosen))
    for symbol in fallback:
        if len(out) >= SLOTS:
            break
        if symbol not in out:
            out.append(symbol)
    return out


def simulate(scored: pd.DataFrame, strategy: Strategy) -> pd.DataFrame:
    holdings: list[str] = []
    holding_values: dict[str, float] = {}
    state: dict[str, Any] = {"last_returns": {}}
    rows = []

    group_cols = ["period_id", "period_label", "entry_date", "exit_date"]
    for (period_id, label, entry_date, exit_date), group in scored.groupby(group_cols, sort=True):
        chosen = fill_to_ten(group, strategy.chooser(group, holdings, state))
        pre_nav = sum(holding_values.values()) if holding_values else START_CAPITAL

        target_before_cost = {symbol: pre_nav / SLOTS for symbol in chosen}
        all_symbols = set(holding_values) | set(target_before_cost)
        buys = {symbol: max(target_before_cost.get(symbol, 0.0) - holding_values.get(symbol, 0.0), 0.0) for symbol in all_symbols}
        sells = {symbol: max(holding_values.get(symbol, 0.0) - target_before_cost.get(symbol, 0.0), 0.0) for symbol in all_symbols}
        buy_value = sum(buys.values())
        sell_value = sum(sells.values())
        cost = sum(groww_delivery_cost(value, "buy") for value in buys.values())
        cost += sum(groww_delivery_cost(value, "sell") for value in sells.values())

        invest_nav = pre_nav - cost
        target_after_cost = {symbol: invest_nav / SLOTS for symbol in chosen}
        ret_map = dict(zip(group["symbol"], group["forward_return_pct"]))
        holding_values = {
            symbol: target_after_cost[symbol] * (1.0 + ret_map.get(symbol, np.nan) / 100.0)
            for symbol in chosen
        }
        holding_values = {symbol: value for symbol, value in holding_values.items() if np.isfinite(value)}
        gross_return = float(np.nanmean([ret_map.get(symbol, np.nan) for symbol in chosen]))
        end_nav = sum(holding_values.values())

        rows.append(
            {
                "strategy": strategy.name,
                "period_id": period_id,
                "period_label": label,
                "entry_date": entry_date,
                "exit_date": exit_date,
                "symbols": ",".join(chosen),
                "kept_count": len(set(holdings) & set(chosen)) if holdings else 0,
                "gross_return_pct": gross_return,
                "pre_nav": pre_nav,
                "buy_value": buy_value,
                "sell_value": sell_value,
                "turnover_pct_nav": (buy_value + sell_value) / pre_nav * 100.0 if pre_nav else np.nan,
                "cost": cost,
                "cost_bps_nav": cost / pre_nav * 10000.0 if pre_nav else np.nan,
                "net_return_pct": (end_nav / pre_nav - 1.0) * 100.0 if pre_nav else np.nan,
                "end_nav": end_nav,
            }
        )
        holdings = chosen
        state["last_returns"] = {symbol: float(ret_map.get(symbol, np.nan)) for symbol in chosen}

    return pd.DataFrame(rows)


def summarize_one(frame: pd.DataFrame, slice_name: str) -> dict[str, float | int | str]:
    if frame.empty:
        return {
            "slice": slice_name,
            "periods": 0,
            "gross_total_pct": np.nan,
            "net_total_pct": np.nan,
            "hit_rate_pct": np.nan,
            "median_period_pct": np.nan,
            "avg_turnover_pct": np.nan,
            "avg_cost_bps": np.nan,
            "total_cost": 0.0,
            "worst_period_pct": np.nan,
        }
    gross = (1.0 + frame["gross_return_pct"] / 100.0).prod() - 1.0
    net = (1.0 + frame["net_return_pct"] / 100.0).prod() - 1.0
    return {
        "slice": slice_name,
        "periods": int(len(frame)),
        "gross_total_pct": gross * 100.0,
        "net_total_pct": net * 100.0,
        "hit_rate_pct": (frame["gross_return_pct"] > 0).mean() * 100.0,
        "median_period_pct": frame["gross_return_pct"].median(),
        "avg_turnover_pct": frame["turnover_pct_nav"].mean(),
        "avg_cost_bps": frame["cost_bps_nav"].mean(),
        "total_cost": frame["cost"].sum(),
        "worst_period_pct": frame["gross_return_pct"].min(),
    }


def summarize_strategy(result: pd.DataFrame) -> pd.DataFrame:
    rows = [summarize_one(result, "full_2020_2026")]
    rows.append(summarize_one(result[result["entry_date"].ge(pd.Timestamp("2024-01-01"))], "post_2024"))
    for year in [2024, 2025, 2026]:
        rows.append(summarize_one(result[result["entry_date"].dt.year.eq(year)], str(year)))
    out = pd.DataFrame(rows)
    out.insert(0, "strategy", result["strategy"].iloc[0])
    return out


def actual_reference() -> pd.DataFrame:
    period = pd.read_csv(PERIOD_RETURNS_PATH, parse_dates=["entry_date", "exit_date"])
    rows = []
    for name, col in [
        ("actual_selected_weighted", "actual_selected_weighted_return_pct"),
        ("score_top10_original", "score_top10_return_pct"),
        ("all_top700", "all_top700_return_pct"),
    ]:
        tmp = period[["entry_date", col]].rename(columns={col: "gross_return_pct"}).dropna()
        tmp["strategy"] = name
        tmp["net_return_pct"] = tmp["gross_return_pct"]
        tmp["turnover_pct_nav"] = np.nan
        tmp["cost_bps_nav"] = np.nan
        tmp["cost"] = 0.0
        rows.append(summarize_strategy(tmp))
    return pd.concat(rows, ignore_index=True)


def write_report(summary: pd.DataFrame, strategy_outputs: dict[str, pd.DataFrame], strategies: list[Strategy]) -> None:
    desc = pd.DataFrame({"strategy": [s.name for s in strategies], "description": [s.description for s in strategies]})
    post = summary[summary["slice"].eq("post_2024")].sort_values("net_total_pct", ascending=False)
    y2025 = summary[summary["slice"].eq("2025")].sort_values("net_total_pct", ascending=False)
    full = summary[summary["slice"].eq("full_2020_2026")].sort_values("net_total_pct", ascending=False)

    cols = [
        "strategy",
        "periods",
        "gross_total_pct",
        "net_total_pct",
        "hit_rate_pct",
        "median_period_pct",
        "avg_turnover_pct",
        "avg_cost_bps",
        "worst_period_pct",
    ]
    lines = [
        "# Persistence Experiment Report",
        "",
        "> Research ledger only. This report compounds precomputed period returns and is for idea generation. Use `strict_bias_audit_report.md` / `strict_bias_audit_summary.csv` for no-lookahead promotion decisions and real daily Sharpe.",
        "",
        "Universe: same top-700 point-in-time candidate snapshots used in the prior validation.",
        "Costs: Groww-style delivery charges from the user-provided schedule. Net returns exclude a final liquidation sale.",
        "",
        "## Experiments",
        md_table(desc, digits=2),
        "",
        "## Full 2020-2026",
        md_table(full[cols], digits=2),
        "",
        "## Post 2024",
        md_table(post[cols], digits=2),
        "",
        "## 2025 Stress Year",
        md_table(y2025[cols], digits=2),
        "",
        "## Best Candidate Period Picks",
    ]

    for name in ["adaptive_breadth", "rotate3_score", "winner_trail_10", "winner_trail_20", "core6_score_sat4_anti", "actual_like_fresh"]:
        result = strategy_outputs[name]
        view = result[result["entry_date"].dt.year.ge(2025)][["period_label", "gross_return_pct", "net_return_pct", "turnover_pct_nav", "symbols"]]
        lines.extend(["", f"### {name}", md_table(view, digits=2)])

    (BASE_DIR / "persistence_experiment_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    scored = load_scored()
    anti_chase_mask = lambda group: group["trend_gate"].fillna(False) & group["volume_pctile_252d"].le(70).fillna(False)

    strategies = [
        Strategy("baseline_score_top10", "Fresh top 10 by the original controlled score every rebalance.", fresh("controlled_score")),
        Strategy("rotate3_score", "Conviction hold: keep the best 7 old names by current score, replace only 3 slots.", rotate_worst("controlled_score", 3)),
        Strategy("sticky_rank40_score", "Keep old names while they remain inside the current score top 40, then fill.", sticky_rank("controlled_score", 40)),
        Strategy("anti_chase_fresh", "Fresh top 10 using anti-chase score and volume percentile <= 70.", fresh("anti_chase_score", anti_chase_mask)),
        Strategy("actual_like_fresh", "Fresh top 10 using the actual-like score: liquidity plus moderate momentum.", fresh("actual_like_score")),
        Strategy("core6_score_sat4_anti", "Six-slot score core with two-slot core rotation plus four anti-chase satellite slots.", core_satellite("controlled_score", "anti_chase_score", 6, 2)),
        Strategy("adaptive_breadth", "Use actual-like fresh in weak breadth/medium-momentum regimes, otherwise rotate3_score.", adaptive_breadth),
        Strategy("winner_trail_5", "Rotate3 score plus hold prior winners up 5%+ while trend and 20DEMA trail remain intact.", winner_trailing_hold(winner_threshold_pct=5.0)),
        Strategy("winner_trail_10", "Rotate3 score plus hold prior winners up 10%+ while trend and 20DEMA trail remain intact.", winner_trailing_hold(winner_threshold_pct=10.0)),
        Strategy("winner_trail_20", "Rotate3 score plus hold prior winners up 20%+ while trend and 20DEMA trail remain intact.", winner_trailing_hold(winner_threshold_pct=20.0)),
        Strategy("winner_trail_30", "Rotate3 score plus hold prior winners up 30%+ while trend and 20DEMA trail remain intact.", winner_trailing_hold(winner_threshold_pct=30.0)),
        Strategy("winner_trail_40", "Rotate3 score plus hold prior winners up 40%+ while trend and 20DEMA trail remain intact.", winner_trailing_hold(winner_threshold_pct=40.0)),
        Strategy("winner_trail_10_cap2", "Winner trail, but keep at most two prior 10%+ winners.", winner_trailing_hold(winner_threshold_pct=10.0, max_winners=2)),
        Strategy("winner_trail_20_cap2", "Winner trail, but keep at most two prior 20%+ winners.", winner_trailing_hold(winner_threshold_pct=20.0, max_winners=2)),
        Strategy("winner_trail_30_cap1", "Winner trail, but keep only the strongest prior 30%+ winner.", winner_trailing_hold(winner_threshold_pct=30.0, max_winners=1)),
        Strategy("winner_trail_40_cap1", "Winner trail, but keep only the strongest prior 40%+ winner.", winner_trailing_hold(winner_threshold_pct=40.0, max_winners=1)),
    ]

    outputs: dict[str, pd.DataFrame] = {}
    summaries = []
    for strategy in strategies:
        result = simulate(scored, strategy)
        outputs[strategy.name] = result
        result.to_csv(BASE_DIR / f"persistence_{strategy.name}_periods.csv", index=False)
        summaries.append(summarize_strategy(result))

    summary = pd.concat(summaries + [actual_reference()], ignore_index=True)
    summary.to_csv(BASE_DIR / "persistence_experiment_summary.csv", index=False)
    write_report(summary, outputs, strategies)

    important = summary[summary["slice"].isin(["full_2020_2026", "post_2024", "2025"])].copy()
    print(important.sort_values(["slice", "net_total_pct"], ascending=[True, False]).to_string(index=False))
    print(f"\nWrote {BASE_DIR / 'persistence_experiment_summary.csv'}")
    print(f"Wrote {BASE_DIR / 'persistence_experiment_report.md'}")


if __name__ == "__main__":
    main()
