#!/usr/bin/env python3
"""Pattern mining over enriched trade-log buy/sell technical snapshots."""

from __future__ import annotations

import argparse
import itertools
import math
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text

warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")


BOOL_FEATURES = {
    "above_50dema",
    "above_200dema",
    "above_50wema",
    "above_200wema",
    "golden_cross_daily",
    "golden_cross_weekly",
    "ema50_above_ema100_daily",
    "support_50dema_proxy",
    "support_200dema_proxy",
    "support_50wema_proxy",
    "macd_above_zero_daily",
    "macd_above_zero_weekly",
    "macd_line_above_signal",
    "macd_hist_rising_daily",
    "macd_hist_monthly_uptick",
    "rsi_rising_daily",
    "rsi_above_60_daily",
    "vol_spike",
    "vol_contraction_5w",
    "ath_breakout",
    "range_breakout_3y",
    "range_breakout_5y",
    "range_breakout_10y",
}

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default=str(PROJECT_ROOT / "data/processed/trade_log_enriched.csv"),
    )
    parser.add_argument(
        "--timeline",
        default=os.environ.get("MOMENTUM_TIMELINE_XLSX", str(PROJECT_ROOT / "data/input/TGIMO_0005_Timeline.xlsx")),
    )
    parser.add_argument(
        "--out-dir",
        default=str(PROJECT_ROOT / "reports/pattern_mining"),
    )
    return parser.parse_args()


def pct(value: float) -> str:
    if pd.isna(value):
        return ""
    return f"{value:.1f}%"


def moneyless(value: float) -> str:
    if pd.isna(value):
        return ""
    return f"{value:.2f}"


def md_table(frame: pd.DataFrame, floatfmt: str = ".2f") -> str:
    if frame.empty:
        return "_No rows._"
    clean = frame.copy()
    headers = list(clean.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in clean.iterrows():
        values = []
        for value in row.tolist():
            if pd.isna(value):
                values.append("")
            elif isinstance(value, (float, np.floating)):
                values.append(format(float(value), floatfmt))
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def load_data(input_path: Path, timeline_path: Path | None) -> pd.DataFrame:
    df = pd.read_csv(input_path)
    df = df.replace([np.inf, -np.inf], np.nan)
    df["Buy Date"] = pd.to_datetime(df["Buy Date"])
    df["Sell Date"] = pd.to_datetime(df["Sell Date"], errors="coerce")
    df["buy_year"] = df["Buy Date"].dt.year
    df["is_closed"] = df["Sell Date"].notna()
    df["is_winner"] = df["return_pct_realized"].gt(0)
    df["is_big_winner_25"] = df["return_pct_realized"].ge(25)
    df["is_big_winner_50"] = df["return_pct_realized"].ge(50)
    df["is_loser_10"] = df["return_pct_realized"].le(-10)
    df["is_multibagger"] = df["return_pct_realized"].ge(100)

    if timeline_path and timeline_path.exists():
        alloc = pd.read_excel(timeline_path, sheet_name="Historical Constituents")
        alloc["Date Range"] = alloc["Date Range"].ffill()
        alloc[["start", "end"]] = alloc["Date Range"].str.split(" to ", expand=True)
        alloc["start"] = pd.to_datetime(alloc["start"])
        alloc["end"] = pd.to_datetime(alloc["end"])
        rows = []
        for idx, row in df.iterrows():
            match = alloc[
                alloc["Constituents"].eq(row["Stock Name"])
                & alloc["start"].le(row["Buy Date"])
                & alloc["end"].ge(row["Buy Date"])
            ]
            rows.append(float(match["Weightage"].iloc[0]) if not match.empty else np.nan)
        df["entry_weight"] = rows
    else:
        df["entry_weight"] = np.nan
    return df


def base_feature_names(df: pd.DataFrame) -> list[str]:
    names = []
    for col in df.columns:
        if col.endswith("_buy"):
            names.append(col[: -len("_buy")])
    return sorted(names)


def closed_stats(mask: pd.Series, df: pd.DataFrame) -> dict[str, float]:
    subset = df[mask & df["is_closed"]]
    all_subset = df[mask]
    if subset.empty:
        return {
            "rows": int(mask.sum()),
            "closed_rows": 0,
            "support_pct": mask.mean() * 100,
            "hit_rate_pct": np.nan,
            "mean_realized_pct": np.nan,
            "median_realized_pct": np.nan,
            "mean_if_held_pct": all_subset["return_pct_if_held"].mean(),
            "median_if_held_pct": all_subset["return_pct_if_held"].median(),
        }
    return {
        "rows": int(mask.sum()),
        "closed_rows": int(len(subset)),
        "support_pct": mask.mean() * 100,
        "hit_rate_pct": subset["return_pct_realized"].gt(0).mean() * 100,
        "mean_realized_pct": subset["return_pct_realized"].mean(),
        "median_realized_pct": subset["return_pct_realized"].median(),
        "mean_if_held_pct": all_subset["return_pct_if_held"].mean(),
        "median_if_held_pct": all_subset["return_pct_if_held"].median(),
    }


def build_predicates(df: pd.DataFrame) -> pd.DataFrame:
    predicates: dict[str, pd.Series] = {}
    for feature in base_feature_names(df):
        col = f"{feature}_buy"
        if feature in BOOL_FEATURES:
            predicates[f"{feature}=1"] = df[col].eq(1)

    thresholds = {
        "price_vs_50dema_pct": [-5, 0, 3, 5, 10, 15],
        "price_vs_100dema_pct": [0, 5, 10, 20],
        "price_vs_200dema_pct": [0, 10, 20, 30, 50],
        "price_vs_50wema_pct": [0, 5, 10, 20, 30],
        "price_vs_200wema_pct": [0, 20, 50, 100],
        "slope_50wema_pct": [0, 5, 10, 20],
        "macd_hist_daily": [0],
        "macd_hist_weekly": [0],
        "rsi14_daily": [50, 55, 60, 65, 70],
        "rsi14_weekly": [50, 55, 60, 65, 70],
        "vol_ratio_20d": [0.8, 1.0, 1.2, 1.5, 2.0],
        "pct_from_52w_high": [-30, -20, -15, -10, -5, 0],
        "pct_from_52w_low": [20, 50, 100, 150, 250],
    }
    for feature, cuts in thresholds.items():
        col = f"{feature}_buy"
        if col not in df.columns:
            continue
        for cut in cuts:
            predicates[f"{feature}>={cut}"] = df[col].ge(cut)

    if "rsi14_daily_buy" in df.columns:
        predicates["rsi14_daily_50_to_70"] = df["rsi14_daily_buy"].between(50, 70, inclusive="both")
        predicates["rsi14_daily_55_to_75"] = df["rsi14_daily_buy"].between(55, 75, inclusive="both")
    if "rsi14_weekly_buy" in df.columns:
        predicates["rsi14_weekly_55_to_75"] = df["rsi14_weekly_buy"].between(55, 75, inclusive="both")
    if "pct_from_52w_high_buy" in df.columns and "rsi14_daily_buy" in df.columns:
        predicates["near_high_not_overheated"] = df["pct_from_52w_high_buy"].ge(-15) & df[
            "rsi14_daily_buy"
        ].between(50, 75, inclusive="both")

    pred_df = pd.DataFrame(predicates).fillna(False).astype(bool)
    # Drop degenerate predicates.
    keep = [c for c in pred_df.columns if 0.05 <= pred_df[c].mean() <= 0.98]
    return pred_df[keep]


def predicate_stats(df: pd.DataFrame, pred_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    closed = df["is_closed"]
    winners = df["is_winner"] & closed
    big25 = df["is_big_winner_25"] & closed
    losers10 = df["is_loser_10"] & closed
    base_hit = df.loc[closed, "return_pct_realized"].gt(0).mean() * 100
    for pred in pred_df.columns:
        mask = pred_df[pred]
        stats = closed_stats(mask, df)
        stats.update(
            {
                "predicate": pred,
                "winner_support_pct": mask[winners].mean() * 100 if winners.any() else np.nan,
                "big25_support_pct": mask[big25].mean() * 100 if big25.any() else np.nan,
                "loser10_support_pct": mask[losers10].mean() * 100 if losers10.any() else np.nan,
                "hit_rate_lift_pp": stats["hit_rate_pct"] - base_hit
                if not pd.isna(stats["hit_rate_pct"])
                else np.nan,
            }
        )
        rows.append(stats)
    out = pd.DataFrame(rows)
    cols = ["predicate"] + [c for c in out.columns if c != "predicate"]
    return out[cols].sort_values(
        ["support_pct", "median_realized_pct"], ascending=[False, False]
    )


def frequent_combos(df: pd.DataFrame, pred_df: pd.DataFrame) -> pd.DataFrame:
    # Focus on predicates broad enough to reveal a style, but not near-tautologies.
    supports = pred_df.mean()
    candidates = (
        supports[(supports >= 0.25) & (supports <= 0.9)]
        .sort_values(ascending=False)
        .head(28)
        .index.tolist()
    )
    rows = []
    arr = pred_df[candidates].to_numpy(dtype=bool)
    index_by_name = {name: i for i, name in enumerate(candidates)}
    for size in [2, 3, 4]:
        for combo in itertools.combinations(candidates, size):
            combo_idx = [index_by_name[c] for c in combo]
            mask_array = np.logical_and.reduce(arr[:, combo_idx], axis=1)
            support = mask_array.mean()
            if support < 0.20:
                continue
            mask = pd.Series(mask_array, index=df.index)
            stats = closed_stats(mask, df)
            stats["combo"] = " AND ".join(combo)
            stats["n_conditions"] = size
            rows.append(stats)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(
        ["support_pct", "median_realized_pct", "hit_rate_pct"],
        ascending=[False, False, False],
    )


def candidate_rulebook(df: pd.DataFrame) -> pd.DataFrame:
    rules = {
        "weekly_rsi_sweet_spot_55_75": (
            df["rsi14_weekly_buy"].between(55, 75, inclusive="both")
        ),
        "broad_momentum_rising": (
            df["pct_from_52w_low_buy"].ge(20)
            & df["macd_above_zero_daily_buy"].eq(1)
            & df["macd_hist_monthly_uptick_buy"].eq(1)
        ),
        "controlled_leader_monthly_uptick": (
            df["pct_from_52w_high_buy"].ge(-20)
            & df["price_vs_50dema_pct_buy"].ge(3)
            & df["macd_hist_monthly_uptick_buy"].eq(1)
        ),
        "core_daily_weekly_uptrend": (
            df["above_50dema_buy"].eq(1)
            & df["above_200dema_buy"].eq(1)
            & df["above_50wema_buy"].eq(1)
            & df["above_200wema_buy"].eq(1)
            & df["ema50_above_ema100_daily_buy"].eq(1)
        ),
        "core_uptrend_plus_daily_macd": (
            df["above_50dema_buy"].eq(1)
            & df["above_200dema_buy"].eq(1)
            & df["above_50wema_buy"].eq(1)
            & df["above_200wema_buy"].eq(1)
            & df["macd_above_zero_daily_buy"].eq(1)
            & df["macd_line_above_signal_buy"].eq(1)
        ),
        "core_uptrend_plus_weekly_macd": (
            df["above_50dema_buy"].eq(1)
            & df["above_200dema_buy"].eq(1)
            & df["above_50wema_buy"].eq(1)
            & df["above_200wema_buy"].eq(1)
            & df["macd_above_zero_weekly_buy"].eq(1)
        ),
        "near_52w_high_momentum": (
            df["pct_from_52w_high_buy"].ge(-15)
            & df["above_50dema_buy"].eq(1)
            & df["above_50wema_buy"].eq(1)
            & df["macd_line_above_signal_buy"].eq(1)
        ),
        "weekly_trend_leader": (
            df["above_50wema_buy"].eq(1)
            & df["above_200wema_buy"].eq(1)
            & df["slope_50wema_pct_buy"].ge(5)
            & df["rsi14_weekly_buy"].ge(55)
        ),
        "daily_rsi_sweet_spot_uptrend": (
            df["above_50dema_buy"].eq(1)
            & df["above_200dema_buy"].eq(1)
            & df["rsi14_daily_buy"].between(50, 70, inclusive="both")
            & df["macd_line_above_signal_buy"].eq(1)
        ),
        "non_overheated_core": (
            df["above_50wema_buy"].eq(1)
            & df["above_200dema_buy"].eq(1)
            & df["rsi14_weekly_buy"].between(55, 75, inclusive="both")
            & df["price_vs_50dema_pct_buy"].between(-5, 15, inclusive="both")
        ),
        "overextended_risk_bucket": (
            df["pct_from_52w_low_buy"].ge(100)
            & df["price_vs_50dema_pct_buy"].ge(10)
            & df["rsi14_weekly_buy"].ge(65)
        ),
        "high_volume_breakout": (
            df["vol_ratio_20d_buy"].ge(1.5)
            & df["pct_from_52w_high_buy"].ge(-10)
            & df["above_50dema_buy"].eq(1)
        ),
        "all_breakout_flags_any": (
            df["ath_breakout_buy"].eq(1)
            | df["range_breakout_3y_buy"].eq(1)
            | df["range_breakout_5y_buy"].eq(1)
            | df["range_breakout_10y_buy"].eq(1)
        ),
    }
    rows = []
    for name, mask in rules.items():
        stats = closed_stats(mask.fillna(False), df)
        stats["rule"] = name
        rows.append(stats)
    out = pd.DataFrame(rows)
    return out[["rule"] + [c for c in out.columns if c != "rule"]].sort_values(
        "support_pct", ascending=False
    )


def buy_numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feature in base_feature_names(df):
        if feature in BOOL_FEATURES:
            continue
        col = f"{feature}_buy"
        if col not in df.columns:
            continue
        closed = df[df["is_closed"]]
        winners = df[df["is_winner"] & df["is_closed"]]
        losers = df[df["is_loser_10"] & df["is_closed"]]
        rows.append(
            {
                "feature": feature,
                "non_null": int(df[col].notna().sum()),
                "p25": df[col].quantile(0.25),
                "median": df[col].median(),
                "p75": df[col].quantile(0.75),
                "mean": df[col].mean(),
                "winner_median": winners[col].median(),
                "loser10_median": losers[col].median(),
                "winner_minus_loser_median": winners[col].median() - losers[col].median(),
                "corr_realized": closed[[col, "return_pct_realized"]].corr().iloc[0, 1],
            }
        )
    return pd.DataFrame(rows).sort_values("winner_minus_loser_median", ascending=False)


def sell_transition_summary(df: pd.DataFrame) -> pd.DataFrame:
    closed = df[df["is_closed"]].copy()
    rows = []
    for feature in sorted(BOOL_FEATURES):
        buy_col = f"{feature}_buy"
        sell_col = f"{feature}_sell"
        if buy_col not in closed.columns or sell_col not in closed.columns:
            continue
        buy = closed[buy_col].eq(1)
        sell = closed[sell_col].eq(1)
        rows.append(
            {
                "feature": feature,
                "buy_true_pct": buy.mean() * 100,
                "sell_true_pct": sell.mean() * 100,
                "true_to_false_pct": (buy & ~sell).mean() * 100,
                "false_to_true_pct": (~buy & sell).mean() * 100,
                "median_return_true_to_false": closed.loc[buy & ~sell, "return_pct_realized"].median(),
                "median_return_stayed_true": closed.loc[buy & sell, "return_pct_realized"].median(),
            }
        )
    return pd.DataFrame(rows).sort_values("true_to_false_pct", ascending=False)


def sell_numeric_delta_summary(df: pd.DataFrame) -> pd.DataFrame:
    closed = df[df["is_closed"]].copy()
    rows = []
    for feature in base_feature_names(df):
        if feature in BOOL_FEATURES:
            continue
        b = f"{feature}_buy"
        s = f"{feature}_sell"
        if b not in closed.columns or s not in closed.columns:
            continue
        delta = closed[s] - closed[b]
        rows.append(
            {
                "feature": feature,
                "median_delta_sell_minus_buy": delta.median(),
                "winner_median_delta": delta[closed["is_winner"]].median(),
                "loser10_median_delta": delta[closed["is_loser_10"]].median(),
                "corr_delta_realized": pd.concat([delta, closed["return_pct_realized"]], axis=1).corr().iloc[0, 1],
            }
        )
    return pd.DataFrame(rows).sort_values("winner_median_delta", ascending=False)


def entry_clusters(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    features = [
        "price_vs_50dema_pct_buy",
        "price_vs_100dema_pct_buy",
        "price_vs_200dema_pct_buy",
        "price_vs_50wema_pct_buy",
        "price_vs_200wema_pct_buy",
        "slope_50wema_pct_buy",
        "macd_hist_daily_buy",
        "macd_hist_weekly_buy",
        "rsi14_daily_buy",
        "rsi14_weekly_buy",
        "vol_ratio_20d_buy",
        "pct_from_52w_high_buy",
        "pct_from_52w_low_buy",
        "above_50dema_buy",
        "above_200dema_buy",
        "above_50wema_buy",
        "above_200wema_buy",
        "macd_above_zero_daily_buy",
        "macd_above_zero_weekly_buy",
        "macd_line_above_signal_buy",
    ]
    features = [f for f in features if f in df.columns]
    x = df[features].copy()
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    z = pipe.fit_transform(x)
    kmeans = KMeans(n_clusters=4, random_state=7, n_init=50)
    labels = kmeans.fit_predict(z)
    clustered = df.copy()
    clustered["entry_cluster"] = labels
    clustered[["Stock Name", "Ticker", "Buy Date", "return_pct_realized", "return_pct_if_held", "entry_cluster"]].to_csv(
        out_dir / "entry_cluster_members.csv", index=False
    )

    rows = []
    global_means = clustered[features].mean(numeric_only=True)
    for label, group in clustered.groupby("entry_cluster"):
        closed = group[group["is_closed"]]
        means = group[features].mean(numeric_only=True)
        diff = (means - global_means).sort_values(key=lambda s: s.abs(), ascending=False)
        rows.append(
            {
                "entry_cluster": int(label),
                "rows": int(len(group)),
                "closed_rows": int(len(closed)),
                "hit_rate_pct": closed["return_pct_realized"].gt(0).mean() * 100,
                "median_realized_pct": closed["return_pct_realized"].median(),
                "mean_realized_pct": closed["return_pct_realized"].mean(),
                "median_if_held_pct": group["return_pct_if_held"].median(),
                "top_distinguishing_features": "; ".join(
                    f"{idx} {val:+.2f}" for idx, val in diff.head(6).items()
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("median_realized_pct", ascending=False)


def tree_reports(df: pd.DataFrame) -> dict[str, str]:
    features = [
        c
        for c in df.columns
        if c.endswith("_buy")
        and (
            c[: -len("_buy")] in BOOL_FEATURES
            or c
            in {
                "price_vs_50dema_pct_buy",
                "price_vs_100dema_pct_buy",
                "price_vs_200dema_pct_buy",
                "price_vs_50wema_pct_buy",
                "price_vs_200wema_pct_buy",
                "slope_50wema_pct_buy",
                "macd_hist_daily_buy",
                "macd_hist_weekly_buy",
                "rsi14_daily_buy",
                "rsi14_weekly_buy",
                "vol_ratio_20d_buy",
                "pct_from_52w_high_buy",
                "pct_from_52w_low_buy",
            }
        )
    ]
    closed = df[df["is_closed"]].copy()
    x = closed[features]
    imputer = SimpleImputer(strategy="median")
    x_imp = imputer.fit_transform(x)
    names = features
    reports: dict[str, str] = {}

    for target, label in [
        ("is_big_winner_25", "Decision tree: >=25% realized winner among selected buys"),
        ("is_loser_10", "Decision tree: <=-10% loser among selected buys"),
    ]:
        clf = DecisionTreeClassifier(max_depth=3, min_samples_leaf=12, random_state=7)
        clf.fit(x_imp, closed[target].astype(int))
        reports[label] = export_text(clf, feature_names=names, decimals=2)

    reg = DecisionTreeRegressor(max_depth=3, min_samples_leaf=12, random_state=7)
    reg.fit(x_imp, closed["return_pct_realized"].astype(float))
    reports["Regression tree: realized return among selected buys"] = export_text(
        reg, feature_names=names, decimals=2
    )
    return reports


def write_markdown(
    out_path: Path,
    df: pd.DataFrame,
    pred_stats: pd.DataFrame,
    combos: pd.DataFrame,
    rules: pd.DataFrame,
    numeric: pd.DataFrame,
    sell_transitions: pd.DataFrame,
    sell_deltas: pd.DataFrame,
    clusters: pd.DataFrame,
    tree_text: dict[str, str],
) -> None:
    closed = df[df["is_closed"]]
    report: list[str] = []
    report.append("# Trade Pattern Mining Report")
    report.append("")
    report.append("## Scope")
    report.append(
        "This is a selected-trade pattern mine. It can infer the signature of what was bought and what worked, "
        "but it cannot prove the exact screen without a same-date non-selected universe/control set."
    )
    report.append("")
    report.append("## Dataset")
    report.append(f"- Rows: {len(df)}")
    report.append(f"- Closed trades: {len(closed)}")
    report.append(f"- Open trades: {len(df) - len(closed)}")
    report.append(f"- Hit rate: {closed['return_pct_realized'].gt(0).mean() * 100:.1f}%")
    report.append(f"- Median realized return: {closed['return_pct_realized'].median():.2f}%")
    report.append(f"- Mean realized return: {closed['return_pct_realized'].mean():.2f}%")
    report.append(f"- Median if-held return: {df['return_pct_if_held'].median():.2f}%")
    report.append("")

    report.append("## Strongest Entry Signature")
    top_support = pred_stats[pred_stats["support_pct"].ge(65)].head(20)
    report.append(md_table(top_support[
        [
            "predicate",
            "support_pct",
            "hit_rate_pct",
            "median_realized_pct",
            "big25_support_pct",
            "loser10_support_pct",
        ]
    ]))
    report.append("")

    report.append("## Winner-vs-Loser Feature Contrast")
    contrast = pred_stats.copy()
    contrast["big25_minus_loser10_support_pp"] = (
        contrast["big25_support_pct"] - contrast["loser10_support_pct"]
    )
    report.append(md_table(
        contrast.sort_values("big25_minus_loser10_support_pp", ascending=False)
        .head(20)[
            [
                "predicate",
                "support_pct",
                "big25_support_pct",
                "loser10_support_pct",
                "big25_minus_loser10_support_pp",
                "median_realized_pct",
            ]
        ]
    ))
    report.append("")

    report.append("## Best Broad Buy Filters")
    broad = pred_stats[(pred_stats["closed_rows"].ge(30)) & (pred_stats["support_pct"].ge(15))]
    best = broad.sort_values(
        ["median_realized_pct", "mean_realized_pct", "hit_rate_pct"], ascending=False
    ).head(20)
    report.append(
        md_table(
            best[
                [
                    "predicate",
                    "rows",
                    "support_pct",
                    "hit_rate_pct",
                    "median_realized_pct",
                    "mean_realized_pct",
                    "median_if_held_pct",
                ]
            ]
        )
    )
    report.append("")

    report.append("## Buy Anti-Patterns")
    anti = broad.sort_values(
        ["median_realized_pct", "hit_rate_pct", "mean_realized_pct"], ascending=True
    ).head(20)
    report.append(
        md_table(
            anti[
                [
                    "predicate",
                    "rows",
                    "support_pct",
                    "hit_rate_pct",
                    "median_realized_pct",
                    "mean_realized_pct",
                    "median_if_held_pct",
                ]
            ]
        )
    )
    report.append("")

    report.append("## Frequent Condition Bundles")
    report.append(
        md_table(
        combos.head(25)[
            [
                "combo",
                "n_conditions",
                "support_pct",
                "hit_rate_pct",
                "median_realized_pct",
                "mean_realized_pct",
            ]
        ])
        if not combos.empty
        else "No combos passed support thresholds."
    )
    report.append("")

    report.append("## Highest-Scoring Broad Bundles")
    high_combo = combos[(combos["closed_rows"].ge(30)) & (combos["support_pct"].ge(20))]
    high_combo = high_combo.sort_values(
        ["hit_rate_pct", "median_realized_pct", "mean_realized_pct"], ascending=False
    ).head(25)
    report.append(
        md_table(
            high_combo[
                [
                    "combo",
                    "n_conditions",
                    "rows",
                    "support_pct",
                    "hit_rate_pct",
                    "median_realized_pct",
                    "mean_realized_pct",
                    "median_if_held_pct",
                ]
            ]
        )
        if not high_combo.empty
        else "No broad high-scoring bundles passed thresholds."
    )
    report.append("")

    report.append("## Candidate Reverse-Engineered Rule Families")
    report.append(md_table(
        rules[
            [
                "rule",
                "rows",
                "support_pct",
                "hit_rate_pct",
                "median_realized_pct",
                "mean_realized_pct",
                "median_if_held_pct",
            ]
        ]))
    report.append("")

    report.append("## Inferred Algo Hypothesis")
    report.append(
        "The buy-side signature looks like a relative-strength trend-leader model: filter for stocks already in "
        "daily and weekly uptrends, near 52-week highs, with positive weekly structure. The strongest incremental "
        "edge in this selected-trade sample is not raw volume spike; it is weekly RSI in a 55-75 band, monthly MACD "
        "histogram uptick, and avoiding the most overheated entries. Breakout flags and daily golden crosses appear "
        "as boosters, not the core rule."
    )
    report.append("")

    report.append("## Numeric Buy Snapshot")
    report.append(md_table(
        numeric[
            [
                "feature",
                "p25",
                "median",
                "p75",
                "winner_median",
                "loser10_median",
                "corr_realized",
            ]
        ]
        .sort_values("feature")
    ))
    report.append("")

    report.append("## Sell-Date Deterioration")
    report.append(md_table(
        sell_transitions.head(20)[
            [
                "feature",
                "buy_true_pct",
                "sell_true_pct",
                "true_to_false_pct",
                "median_return_true_to_false",
                "median_return_stayed_true",
            ]
        ]))
    report.append("")
    report.append("## Numeric Sell Minus Buy Deltas")
    report.append(md_table(
        sell_deltas[
            [
                "feature",
                "median_delta_sell_minus_buy",
                "winner_median_delta",
                "loser10_median_delta",
                "corr_delta_realized",
            ]
        ]
        .sort_values("feature")
    ))
    report.append("")

    report.append("## Entry Clusters")
    report.append(md_table(clusters))
    report.append("")

    report.append("## Tree Splits")
    for label, tree in tree_text.items():
        report.append(f"### {label}")
        report.append("```text")
        report.append(tree)
        report.append("```")
        report.append("")

    out_path.write_text("\n".join(report))


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_data(Path(args.input), Path(args.timeline) if args.timeline else None)
    pred_df = build_predicates(df)

    pred_stats = predicate_stats(df, pred_df)
    combos = frequent_combos(df, pred_df)
    rules = candidate_rulebook(df)
    numeric = buy_numeric_summary(df)
    sell_transitions = sell_transition_summary(df)
    sell_deltas = sell_numeric_delta_summary(df)
    clusters = entry_clusters(df, out_dir)
    trees = tree_reports(df)

    df.to_csv(out_dir / "trade_log_with_pattern_flags.csv", index=False)
    pred_df.to_csv(out_dir / "buy_predicate_matrix.csv", index=False)
    pred_stats.to_csv(out_dir / "buy_predicate_stats.csv", index=False)
    combos.to_csv(out_dir / "frequent_condition_bundles.csv", index=False)
    rules.to_csv(out_dir / "candidate_rule_families.csv", index=False)
    numeric.to_csv(out_dir / "numeric_buy_feature_summary.csv", index=False)
    sell_transitions.to_csv(out_dir / "sell_boolean_transition_summary.csv", index=False)
    sell_deltas.to_csv(out_dir / "sell_numeric_delta_summary.csv", index=False)
    clusters.to_csv(out_dir / "entry_cluster_summary.csv", index=False)

    write_markdown(
        out_dir / "trade_pattern_mining_report.md",
        df,
        pred_stats,
        combos,
        rules,
        numeric,
        sell_transitions,
        sell_deltas,
        clusters,
        trees,
    )

    print(f"Wrote report to {out_dir / 'trade_pattern_mining_report.md'}")
    print(rules.to_string(index=False))


if __name__ == "__main__":
    main()
