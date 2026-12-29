#!/usr/bin/env python3
"""Mine expanded buy-date features for stronger trade-entry signals."""

from __future__ import annotations

import argparse
import itertools
import math
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text

warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")


TARGET_RETURN = "return_pct_realized"
IF_HELD_RETURN = "return_pct_if_held"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default=str(PROJECT_ROOT / "data/processed/trade_log_extended_features.csv"),
    )
    parser.add_argument(
        "--out-dir",
        default=str(PROJECT_ROOT / "reports/pattern_mining_extended"),
    )
    parser.add_argument("--min-closed", type=int, default=18)
    parser.add_argument("--min-support", type=float, default=0.10)
    parser.add_argument("--max-support", type=float, default=0.88)
    return parser.parse_args()


def clean_feature_name(col: str) -> str:
    if col.endswith("_ext_buy"):
        return col[: -len("_ext_buy")]
    if col.endswith("_buy"):
        return col[: -len("_buy")]
    return col


def format_pct(value: float, digits: int = 1) -> str:
    if pd.isna(value):
        return ""
    return f"{value:.{digits}f}%"


def format_num(value: float, digits: int = 2) -> str:
    if pd.isna(value):
        return ""
    return f"{value:.{digits}f}"


def md_table(frame: pd.DataFrame, float_digits: int = 2, max_rows: int | None = None) -> str:
    if max_rows is not None:
        frame = frame.head(max_rows)
    if frame.empty:
        return "_No rows._"
    headers = list(frame.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in frame.iterrows():
        rendered = []
        for value in row.tolist():
            if pd.isna(value):
                rendered.append("")
            elif isinstance(value, (float, np.floating)):
                rendered.append(format(float(value), f".{float_digits}f"))
            else:
                text = str(value).replace("|", "\\|")
                rendered.append(text)
        lines.append("| " + " | ".join(rendered) + " |")
    return "\n".join(lines)


def feature_category(name: str) -> str:
    base = clean_feature_name(name)
    if base.startswith("xrank_") or base.startswith("rs_"):
        return "relative_strength"
    if any(token in base for token in ["dollar_volume", "volume", "vol_ratio", "obv", "cmf", "up_volume"]):
        return "volume_liquidity"
    if any(token in base for token in ["atr", "realized_vol", "downside_vol", "bb_width", "kc_width"]):
        return "volatility"
    if any(token in base for token in ["breakout", "breakdown", "high", "low", "drawdown", "bounce", "bars_since"]):
        return "range_breakout"
    if any(token in base for token in ["ema", "price_vs", "above_", "slope_", "stack", "golden_cross", "support_"]):
        return "trend_ma"
    if any(
        token in base
        for token in [
            "rsi",
            "macd",
            "roc",
            "ret_",
            "weekly_ret",
            "monthly_ret",
            "stoch",
            "williams",
            "cci",
            "di_spread",
            "adx",
        ]
    ):
        return "momentum"
    if any(token in base for token in ["gap", "wick", "day_range", "close_position"]):
        return "candle_range"
    return "other"


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.replace([np.inf, -np.inf], np.nan)
    for col in ["Buy Date", "Sell Date", "buy_date_snapped", "sell_indicator_date"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    df["is_closed"] = df["Sell Date"].notna()
    df["winner"] = df[TARGET_RETURN].gt(0)
    df["big_winner_25"] = df[TARGET_RETURN].ge(25)
    df["big_winner_50"] = df[TARGET_RETURN].ge(50)
    df["loser_10"] = df[TARGET_RETURN].le(-10)
    df["bad_loser_20"] = df[TARGET_RETURN].le(-20)
    df["top_quartile"] = df[TARGET_RETURN].ge(df.loc[df["is_closed"], TARGET_RETURN].quantile(0.75))
    df["bottom_quartile"] = df[TARGET_RETURN].le(df.loc[df["is_closed"], TARGET_RETURN].quantile(0.25))
    return df


def get_buy_matrix(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in df.columns if c.endswith("_buy")]
    numeric = {}
    for col in cols:
        series = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        non_null = int(series.notna().sum())
        if non_null < max(30, math.ceil(len(df) * 0.45)):
            continue
        if series.dropna().nunique() <= 1:
            continue
        numeric[col] = series
    return pd.DataFrame(numeric, index=df.index)


def is_binary(series: pd.Series) -> bool:
    vals = set(series.dropna().unique().tolist())
    return len(vals) > 0 and vals.issubset({0, 1, 0.0, 1.0, True, False})


def domain_thresholds(feature: str) -> list[float]:
    base = clean_feature_name(feature)
    thresholds: dict[str, list[float]] = {
        "ret_21d_pct": [-10, 0, 5, 10, 15, 20],
        "ret_42d_pct": [-10, 0, 10, 20, 30],
        "ret_63d_pct": [-15, 0, 10, 20, 30, 50],
        "ret_126d_pct": [-20, 0, 20, 40, 60, 100],
        "ret_252d_pct": [-30, 0, 30, 60, 100, 150],
        "rs_21d_vs_smallcap_pct": [-10, 0, 5, 10, 15],
        "rs_63d_vs_smallcap_pct": [-15, 0, 10, 20, 30, 50],
        "rs_126d_vs_smallcap_pct": [-20, 0, 20, 40, 60],
        "rs_252d_vs_smallcap_pct": [-30, 0, 30, 60, 100],
        "weekly_ret_13w_pct": [-10, 0, 10, 20, 30, 50],
        "weekly_ret_26w_pct": [-20, 0, 20, 40, 60, 100],
        "weekly_ret_52w_pct": [-30, 0, 30, 60, 100, 150],
        "monthly_ret_3m_pct": [-10, 0, 10, 20, 30, 50],
        "monthly_ret_6m_pct": [-20, 0, 20, 40, 60, 100],
        "monthly_ret_12m_pct": [-30, 0, 30, 60, 100, 150],
        "adx14": [15, 20, 25, 30, 35, 40],
        "di_spread14": [-5, 0, 5, 10, 15, 20],
        "atr14_pct": [2, 3, 4, 5, 7, 10],
        "atr14_pctile_126d": [20, 40, 60, 80],
        "bb_percent_b": [0.2, 0.5, 0.8, 1.0, 1.2],
        "bb_width_pct": [5, 8, 12, 16, 20, 30],
        "bb_width_vs_126d_median": [0.7, 0.9, 1.1, 1.3],
        "cmf20": [-0.1, 0, 0.1, 0.2],
        "up_volume_share_20d": [0.45, 0.5, 0.55, 0.6],
        "volume_pctile_252d": [40, 60, 80, 90],
        "volume_ratio_5d_20d": [0.7, 0.9, 1.1, 1.3, 1.6],
        "volume_ratio_20d_60d": [0.8, 1.0, 1.2, 1.5],
        "dollar_volume_20d_cr": [1, 5, 10, 25, 50, 100],
        "close_vs_prior_252d_high_pct": [-30, -20, -10, -5, 0],
        "close_vs_prior_252d_low_pct": [20, 50, 100, 200],
        "bars_since_252d_high": [5, 20, 50, 100],
        "drawdown_from_63d_high_pct": [-20, -10, -5],
        "drawdown_from_126d_high_pct": [-30, -15, -5],
        "bounce_from_63d_low_pct": [10, 20, 40, 60],
        "risk_adj_ret_63d": [0, 2, 4, 6, 8],
        "risk_adj_ret_126d": [0, 2, 4, 6, 8],
        "weekly_rsi14": [50, 55, 60, 65, 70, 75],
        "weekly_slope_20wema_13w_pct": [0, 5, 10, 15, 20],
        "price_vs_20dema_pct": [-5, 0, 5, 10, 15],
        "price_vs_50dema_pct": [-10, -5, 0, 5, 10, 15],
        "price_vs_200dema_pct": [0, 10, 20, 40, 80],
    }
    if base.startswith("xrank_"):
        return [20, 40, 60, 70, 80, 90]
    return thresholds.get(base, [])


def add_predicate(predicates: dict[str, pd.Series], name: str, mask: pd.Series) -> None:
    predicates[name] = mask.fillna(False).astype(bool)


def build_predicates(X: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    predicates: dict[str, pd.Series] = {}
    quantiles = [0.10, 0.15, 0.20, 0.25, 0.33, 0.40, 0.50, 0.60, 0.67, 0.75, 0.80, 0.85, 0.90]

    for col in X.columns:
        series = X[col]
        base = clean_feature_name(col)
        if is_binary(series):
            add_predicate(predicates, f"{base}=1", series.eq(1))
            add_predicate(predicates, f"{base}=0", series.eq(0))
            continue

        cuts = []
        qvals = series.quantile(quantiles).dropna().tolist()
        cuts.extend(qvals)
        cuts.extend(domain_thresholds(col))
        seen = set()
        for cut in sorted(cuts):
            rounded = round(float(cut), 6)
            if rounded in seen:
                continue
            seen.add(rounded)
            ge = series.ge(cut)
            le = series.le(cut)
            if ge.any():
                add_predicate(predicates, f"{base}>={rounded:g}", ge)
            if le.any():
                add_predicate(predicates, f"{base}<={rounded:g}", le)

        if base in {"rsi14_daily", "weekly_rsi14", "rsi14_weekly"}:
            add_predicate(predicates, f"{base}_55_to_75", series.between(55, 75, inclusive="both"))
            add_predicate(predicates, f"{base}_50_to_70", series.between(50, 70, inclusive="both"))
        if base in {"bb_percent_b"}:
            add_predicate(predicates, f"{base}_0p5_to_1p1", series.between(0.5, 1.1, inclusive="both"))
        if base in {"price_vs_50dema_pct"}:
            add_predicate(predicates, f"{base}_minus5_to_15", series.between(-5, 15, inclusive="both"))
        if base in {"ret_63d_pct", "weekly_ret_13w_pct"}:
            add_predicate(predicates, f"{base}_10_to_50", series.between(10, 50, inclusive="both"))

    # Cross-feature shapes that are hard to express with one threshold.
    def has(col: str) -> bool:
        return col in X.columns

    if has("weekly_rsi14_ext_buy") and has("price_vs_50dema_pct_ext_buy"):
        add_predicate(
            predicates,
            "weekly_rsi55_75_and_near_50dema",
            X["weekly_rsi14_ext_buy"].between(55, 75, inclusive="both")
            & X["price_vs_50dema_pct_ext_buy"].between(-5, 15, inclusive="both"),
        )
    if has("xrank_ret_126d_pct_ext_buy") and has("xrank_rs_126d_vs_smallcap_pct_ext_buy"):
        add_predicate(
            predicates,
            "top40_abs_and_relative_6m",
            X["xrank_ret_126d_pct_ext_buy"].ge(60) & X["xrank_rs_126d_vs_smallcap_pct_ext_buy"].ge(60),
        )
    if has("adx14_ext_buy") and has("di_spread14_ext_buy"):
        add_predicate(
            predicates,
            "adx25_plus_di_positive",
            X["adx14_ext_buy"].ge(25) & X["di_spread14_ext_buy"].ge(0),
        )
    if has("bb_percent_b_ext_buy") and has("bb_width_vs_126d_median_ext_buy"):
        add_predicate(
            predicates,
            "bb_upper_half_not_wide",
            X["bb_percent_b_ext_buy"].between(0.55, 1.10, inclusive="both")
            & X["bb_width_vs_126d_median_ext_buy"].le(1.30),
        )
    if has("rs_63d_vs_smallcap_pct_ext_buy") and has("atr14_pct_ext_buy"):
        add_predicate(
            predicates,
            "rs_positive_not_ultra_volatile",
            X["rs_63d_vs_smallcap_pct_ext_buy"].ge(0) & X["atr14_pct_ext_buy"].le(7),
        )

    pred_df = pd.DataFrame(predicates, index=df.index)
    pred_df = pred_df.loc[:, ~pred_df.columns.duplicated()].fillna(False).astype(bool)
    support = pred_df.mean()
    keep = support[(support >= 0.03) & (support <= 0.97)].index.tolist()
    return pred_df[keep]


def closed_stats(mask: pd.Series, df: pd.DataFrame) -> dict[str, float]:
    mask = mask.fillna(False).astype(bool)
    closed_mask = mask & df["is_closed"]
    closed_subset = df.loc[closed_mask]
    all_subset = df.loc[mask]
    if closed_subset.empty:
        hit_rate = mean_realized = median_realized = stdev_realized = np.nan
    else:
        returns = closed_subset[TARGET_RETURN]
        hit_rate = returns.gt(0).mean() * 100
        mean_realized = returns.mean()
        median_realized = returns.median()
        stdev_realized = returns.std(ddof=1)
    return {
        "rows": int(mask.sum()),
        "closed_rows": int(closed_mask.sum()),
        "support_pct": mask.mean() * 100,
        "hit_rate_pct": hit_rate,
        "mean_realized_pct": mean_realized,
        "median_realized_pct": median_realized,
        "stdev_realized_pct": stdev_realized,
        "mean_if_held_pct": all_subset[IF_HELD_RETURN].mean(),
        "median_if_held_pct": all_subset[IF_HELD_RETURN].median(),
        "avg_hold_days": all_subset["Holding Period (days)"].mean() if "Holding Period (days)" in df.columns else np.nan,
    }


def predicate_stats(
    df: pd.DataFrame,
    pred_df: pd.DataFrame,
    min_closed: int,
    min_support: float,
    max_support: float,
) -> pd.DataFrame:
    rows = []
    closed = df["is_closed"]
    base_hit = df.loc[closed, TARGET_RETURN].gt(0).mean() * 100
    base_mean = df.loc[closed, TARGET_RETURN].mean()
    base_median = df.loc[closed, TARGET_RETURN].median()
    targets = {
        "winner_support_pct": df["winner"] & closed,
        "big25_support_pct": df["big_winner_25"] & closed,
        "big50_support_pct": df["big_winner_50"] & closed,
        "loser10_support_pct": df["loser_10"] & closed,
        "bad_loser20_support_pct": df["bad_loser_20"] & closed,
        "top_quartile_support_pct": df["top_quartile"] & closed,
        "bottom_quartile_support_pct": df["bottom_quartile"] & closed,
    }
    for pred in pred_df.columns:
        mask = pred_df[pred]
        stats = closed_stats(mask, df)
        if stats["closed_rows"] < min_closed:
            continue
        if not (min_support * 100 <= stats["support_pct"] <= max_support * 100):
            continue
        for key, target_mask in targets.items():
            denom = int(target_mask.sum())
            stats[key] = mask[target_mask].mean() * 100 if denom else np.nan
        stats["predicate"] = pred
        stats["category"] = feature_category(pred)
        stats["hit_lift_pp"] = stats["hit_rate_pct"] - base_hit
        stats["mean_lift_pp"] = stats["mean_realized_pct"] - base_mean
        stats["median_lift_pp"] = stats["median_realized_pct"] - base_median
        stats["big25_minus_loser10_pp"] = stats["big25_support_pct"] - stats["loser10_support_pct"]
        stats["top_minus_bottom_quartile_pp"] = (
            stats["top_quartile_support_pct"] - stats["bottom_quartile_support_pct"]
        )
        stats["score"] = (
            0.28 * stats["hit_lift_pp"]
            + 0.22 * stats["median_lift_pp"]
            + 0.14 * stats["mean_lift_pp"]
            + 0.20 * stats["big25_minus_loser10_pp"]
            + 0.16 * stats["top_minus_bottom_quartile_pp"]
        )
        rows.append(stats)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["score", "closed_rows"], ascending=[False, False]).reset_index(drop=True)


def combo_stats(
    df: pd.DataFrame,
    pred_df: pd.DataFrame,
    stats_df: pd.DataFrame,
    min_closed: int,
) -> pd.DataFrame:
    # Use diverse, high-signal candidates to avoid brute-force overfitting.
    pool = stats_df[
        (stats_df["support_pct"].between(16, 78))
        & (stats_df["closed_rows"].ge(min_closed))
        & (
            (stats_df["hit_lift_pp"].ge(2))
            | (stats_df["median_lift_pp"].ge(3))
            | (stats_df["big25_minus_loser10_pp"].ge(6))
        )
    ].copy()
    if pool.empty:
        return pd.DataFrame()

    chosen: list[str] = []
    cat_counts: Counter[str] = Counter()
    for _, row in pool.sort_values("score", ascending=False).iterrows():
        cat = row["category"]
        if cat_counts[cat] >= 10:
            continue
        chosen.append(row["predicate"])
        cat_counts[cat] += 1
        if len(chosen) >= 52:
            break

    arr = pred_df[chosen].to_numpy(dtype=bool)
    name_to_idx = {name: idx for idx, name in enumerate(chosen)}
    base_hit = df.loc[df["is_closed"], TARGET_RETURN].gt(0).mean() * 100
    base_median = df.loc[df["is_closed"], TARGET_RETURN].median()
    rows = []
    seen_masks = set()
    for size in [2, 3, 4]:
        for combo in itertools.combinations(chosen, size):
            idxs = [name_to_idx[name] for name in combo]
            mask_array = np.logical_and.reduce(arr[:, idxs], axis=1)
            support = mask_array.mean()
            closed_rows = int((mask_array & df["is_closed"].to_numpy()).sum())
            if closed_rows < min_closed or support < 0.08 or support > 0.72:
                continue
            key = np.packbits(mask_array).tobytes()
            if key in seen_masks:
                continue
            seen_masks.add(key)
            mask = pd.Series(mask_array, index=df.index)
            stats = closed_stats(mask, df)
            if pd.isna(stats["median_realized_pct"]):
                continue
            stats["conditions"] = " AND ".join(combo)
            stats["condition_count"] = size
            stats["hit_lift_pp"] = stats["hit_rate_pct"] - base_hit
            stats["median_lift_pp"] = stats["median_realized_pct"] - base_median
            stats["big25_support_pct"] = mask[df["big_winner_25"] & df["is_closed"]].mean() * 100
            stats["loser10_support_pct"] = mask[df["loser_10"] & df["is_closed"]].mean() * 100
            stats["big25_minus_loser10_pp"] = stats["big25_support_pct"] - stats["loser10_support_pct"]
            stats["score"] = (
                0.32 * stats["hit_lift_pp"]
                + 0.28 * stats["median_lift_pp"]
                + 0.16 * stats["mean_realized_pct"]
                + 0.20 * stats["big25_minus_loser10_pp"]
                + 0.04 * stats["support_pct"]
            )
            rows.append(stats)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["score", "closed_rows"], ascending=[False, False]).reset_index(drop=True)


def feature_importance(df: pd.DataFrame, X: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    closed = df["is_closed"]
    Xc = X.loc[closed].copy()
    yc_ret = df.loc[closed, TARGET_RETURN].astype(float)
    y_big = df.loc[closed, "big_winner_25"].astype(int)
    y_loser = df.loc[closed, "loser_10"].astype(int)
    keep_cols = Xc.columns[Xc.notna().mean().ge(0.60)].tolist()
    Xc = Xc[keep_cols]
    rows = []

    if Xc.shape[1] == 0:
        return pd.DataFrame()

    imputer = SimpleImputer(strategy="median")
    X_imp = imputer.fit_transform(Xc)

    models = {
        "big_winner25_tree": ExtraTreesClassifier(n_estimators=700, max_depth=4, min_samples_leaf=8, random_state=42),
        "loser10_tree_inverse": ExtraTreesClassifier(
            n_estimators=700, max_depth=4, min_samples_leaf=8, random_state=44
        ),
        "realized_return_tree": ExtraTreesRegressor(
            n_estimators=700, max_depth=4, min_samples_leaf=8, random_state=43
        ),
    }
    fit_targets = {
        "big_winner25_tree": y_big,
        "loser10_tree_inverse": 1 - y_loser,
        "realized_return_tree": yc_ret,
    }
    for model_name, model in models.items():
        model.fit(X_imp, fit_targets[model_name])
        for col, imp in zip(keep_cols, model.feature_importances_):
            rows.append(
                {
                    "feature": clean_feature_name(col),
                    "raw_feature": col,
                    "category": feature_category(col),
                    "model": model_name,
                    "importance": imp,
                }
            )

    mi_class = mutual_info_classif(X_imp, y_big, random_state=45, discrete_features=False)
    mi_reg = mutual_info_regression(X_imp, yc_ret, random_state=46)
    for col, imp in zip(keep_cols, mi_class):
        rows.append(
            {
                "feature": clean_feature_name(col),
                "raw_feature": col,
                "category": feature_category(col),
                "model": "big_winner25_mutual_info",
                "importance": imp,
            }
        )
    for col, imp in zip(keep_cols, mi_reg):
        rows.append(
            {
                "feature": clean_feature_name(col),
                "raw_feature": col,
                "category": feature_category(col),
                "model": "realized_return_mutual_info",
                "importance": imp,
            }
        )

    importance = pd.DataFrame(rows)
    agg = (
        importance.groupby(["feature", "raw_feature", "category"], as_index=False)
        .agg(
            importance_mean=("importance", "mean"),
            importance_max=("importance", "max"),
            models_present=("model", "nunique"),
        )
        .sort_values(["importance_mean", "importance_max"], ascending=False)
    )

    tree_lines = []
    feature_names = [clean_feature_name(c) for c in keep_cols]
    clf = make_pipeline(
        SimpleImputer(strategy="median"),
        DecisionTreeClassifier(max_depth=3, min_samples_leaf=12, random_state=47),
    )
    clf.fit(Xc, y_big)
    tree_lines.append("Big winner >=25% classifier")
    tree_lines.append(
        export_text(clf.named_steps["decisiontreeclassifier"], feature_names=feature_names, decimals=2)
    )
    reg = make_pipeline(
        SimpleImputer(strategy="median"),
        DecisionTreeRegressor(max_depth=3, min_samples_leaf=12, random_state=48),
    )
    reg.fit(Xc, yc_ret)
    tree_lines.append("\nRealized return regressor")
    tree_lines.append(export_text(reg.named_steps["decisiontreeregressor"], feature_names=feature_names, decimals=2))
    (out_dir / "extended_decision_trees.txt").write_text("\n".join(tree_lines), encoding="utf-8")
    return agg.reset_index(drop=True)


def feature_coverage(X: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in X.columns:
        rows.append(
            {
                "feature": clean_feature_name(col),
                "raw_feature": col,
                "category": feature_category(col),
                "non_null_pct": X[col].notna().mean() * 100,
                "nan_pct": X[col].isna().mean() * 100,
                "nunique": int(X[col].dropna().nunique()),
            }
        )
    return pd.DataFrame(rows).sort_values(["nan_pct", "feature"], ascending=[False, True])


def time_stability_stats(
    df: pd.DataFrame,
    pred_df: pd.DataFrame,
    combo_df: pd.DataFrame,
    split_date: str = "2024-01-01",
) -> pd.DataFrame:
    if combo_df.empty:
        return pd.DataFrame()
    closed = df["is_closed"].to_numpy(dtype=bool)
    pre = (df["Buy Date"] < pd.Timestamp(split_date)).to_numpy(dtype=bool)
    post = (df["Buy Date"] >= pd.Timestamp(split_date)).to_numpy(dtype=bool)
    rows = []
    for _, row in combo_df.iterrows():
        conditions = row["conditions"].split(" AND ")
        if any(condition not in pred_df.columns for condition in conditions):
            continue
        mask = np.logical_and.reduce([pred_df[condition].to_numpy(dtype=bool) for condition in conditions])
        pre_mask = mask & closed & pre
        post_mask = mask & closed & post
        if pre_mask.sum() < 12 or post_mask.sum() < 8:
            continue
        pre_ret = df.loc[pre_mask, TARGET_RETURN]
        post_ret = df.loc[post_mask, TARGET_RETURN]
        min_hit = min(pre_ret.gt(0).mean() * 100, post_ret.gt(0).mean() * 100)
        min_median = min(pre_ret.median(), post_ret.median())
        rows.append(
            {
                "conditions": row["conditions"],
                "condition_count": row["condition_count"],
                "closed_rows": row["closed_rows"],
                "full_hit_rate_pct": row["hit_rate_pct"],
                "full_median_realized_pct": row["median_realized_pct"],
                "pre2024_closed": int(pre_mask.sum()),
                "pre2024_hit_rate_pct": pre_ret.gt(0).mean() * 100,
                "pre2024_median_realized_pct": pre_ret.median(),
                "pre2024_mean_realized_pct": pre_ret.mean(),
                "post2024_closed": int(post_mask.sum()),
                "post2024_hit_rate_pct": post_ret.gt(0).mean() * 100,
                "post2024_median_realized_pct": post_ret.median(),
                "post2024_mean_realized_pct": post_ret.mean(),
                "min_split_hit_rate_pct": min_hit,
                "min_split_median_realized_pct": min_median,
                "stability_score": min_median + 0.30 * min_hit + 0.10 * (pre_mask.sum() + post_mask.sum()),
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["stability_score", "closed_rows"], ascending=[False, False]).reset_index(drop=True)


def summarize_families(stats_df: pd.DataFrame, combo_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for category, group in stats_df.groupby("category"):
        top = group.sort_values("score", ascending=False).head(12)
        rows.append(
            {
                "family": category,
                "predicate_count": int(len(group)),
                "best_predicate": top.iloc[0]["predicate"],
                "best_hit_rate_pct": top.iloc[0]["hit_rate_pct"],
                "best_median_realized_pct": top.iloc[0]["median_realized_pct"],
                "avg_top12_hit_rate_pct": top["hit_rate_pct"].mean(),
                "avg_top12_median_realized_pct": top["median_realized_pct"].mean(),
                "avg_top12_big25_minus_loser10_pp": top["big25_minus_loser10_pp"].mean(),
            }
        )
    family_df = pd.DataFrame(rows).sort_values(
        ["avg_top12_big25_minus_loser10_pp", "avg_top12_median_realized_pct"],
        ascending=False,
    )
    if not combo_df.empty:
        combo_cats = []
        for _, row in combo_df.head(100).iterrows():
            cats = sorted({feature_category(part) for part in row["conditions"].split(" AND ")})
            combo_cats.append("+".join(cats))
        combo_counts = Counter(combo_cats)
        extra = pd.DataFrame(
            [
                {
                    "family": f"combo:{name}",
                    "predicate_count": count,
                    "best_predicate": "",
                    "best_hit_rate_pct": np.nan,
                    "best_median_realized_pct": np.nan,
                    "avg_top12_hit_rate_pct": np.nan,
                    "avg_top12_median_realized_pct": np.nan,
                    "avg_top12_big25_minus_loser10_pp": np.nan,
                }
                for name, count in combo_counts.most_common(12)
            ]
        )
        family_df = pd.concat([family_df, extra], ignore_index=True)
    return family_df


def representative_rules(combo_df: pd.DataFrame) -> pd.DataFrame:
    if combo_df.empty:
        return combo_df
    # Pick strong bundles while avoiding near-duplicate condition text.
    selected = []
    seen_tokens: list[set[str]] = []
    for _, row in combo_df.iterrows():
        tokens = set(row["conditions"].replace(">=", "_ge_").replace("<=", "_le_").split(" AND "))
        if any(len(tokens & prev) / max(1, min(len(tokens), len(prev))) > 0.70 for prev in seen_tokens):
            continue
        selected.append(row)
        seen_tokens.append(tokens)
        if len(selected) >= 18:
            break
    return pd.DataFrame(selected)


def top_records(frame: pd.DataFrame, cols: list[str], n: int = 12) -> pd.DataFrame:
    return frame[cols].head(n).copy()


def make_report(
    df: pd.DataFrame,
    X: pd.DataFrame,
    stats_df: pd.DataFrame,
    combo_df: pd.DataFrame,
    rule_df: pd.DataFrame,
    importance_df: pd.DataFrame,
    family_df: pd.DataFrame,
    stability_df: pd.DataFrame,
) -> str:
    closed = df["is_closed"]
    base_hit = df.loc[closed, TARGET_RETURN].gt(0).mean() * 100
    base_mean = df.loc[closed, TARGET_RETURN].mean()
    base_median = df.loc[closed, TARGET_RETURN].median()
    big25 = df.loc[closed, "big_winner_25"].mean() * 100
    loser10 = df.loc[closed, "loser_10"].mean() * 100

    best_cols = [
        "predicate",
        "category",
        "closed_rows",
        "support_pct",
        "hit_rate_pct",
        "median_realized_pct",
        "mean_realized_pct",
        "big25_support_pct",
        "loser10_support_pct",
        "big25_minus_loser10_pp",
        "score",
    ]
    combo_cols = [
        "conditions",
        "condition_count",
        "closed_rows",
        "support_pct",
        "hit_rate_pct",
        "median_realized_pct",
        "mean_realized_pct",
        "big25_support_pct",
        "loser10_support_pct",
        "big25_minus_loser10_pp",
        "score",
    ]
    robust_combo_cols = [
        "conditions",
        "condition_count",
        "closed_rows",
        "support_pct",
        "hit_rate_pct",
        "median_realized_pct",
        "mean_realized_pct",
        "big25_minus_loser10_pp",
        "score",
    ]
    stability_cols = [
        "conditions",
        "condition_count",
        "closed_rows",
        "full_hit_rate_pct",
        "full_median_realized_pct",
        "pre2024_closed",
        "pre2024_hit_rate_pct",
        "pre2024_median_realized_pct",
        "post2024_closed",
        "post2024_hit_rate_pct",
        "post2024_median_realized_pct",
        "stability_score",
    ]
    importance_cols = ["feature", "category", "importance_mean", "importance_max", "models_present"]
    family_cols = [
        "family",
        "predicate_count",
        "best_predicate",
        "best_hit_rate_pct",
        "best_median_realized_pct",
        "avg_top12_big25_minus_loser10_pp",
    ]

    sections = []
    sections.append("# Extended trade-pattern mining\n")
    sections.append(
        "This run mines the original enriched trade log plus the expanded feature table. "
        "All conditions are buy-date snapshots only; closed-trade realized returns are used for realized stats."
    )
    sections.append(
        f"\n\n## Baseline\n\n"
        f"- Rows: {len(df)} total, {int(closed.sum())} closed, {int((~closed).sum())} open\n"
        f"- Feature columns mined: {X.shape[1]} buy-date numeric/boolean columns\n"
        f"- Baseline closed-trade hit rate: {base_hit:.1f}%\n"
        f"- Baseline closed-trade mean / median realized return: {base_mean:.1f}% / {base_median:.1f}%\n"
        f"- Baseline big winners >=25%: {big25:.1f}% of closed trades\n"
        f"- Baseline losers <=-10%: {loser10:.1f}% of closed trades"
    )

    sections.append("\n\n## Best Single Conditions\n\n")
    sections.append(md_table(top_records(stats_df, best_cols, 18), 2))

    sections.append("\n\n## Best Multi-Condition Bundles\n\n")
    sections.append(md_table(top_records(combo_df, combo_cols, 18), 2))

    robust = combo_df[combo_df["closed_rows"].ge(50)].sort_values(["score", "closed_rows"], ascending=False)
    sections.append("\n\n## Broadest Strong Bundles\n\n")
    sections.append(
        "These trade off raw edge for coverage, using at least 50 closed trades.\n\n"
        + md_table(top_records(robust, robust_combo_cols, 12), 2)
    )

    sections.append("\n\n## Time-Stability Check\n\n")
    sections.append(
        "Split is buy dates before 2024-01-01 versus 2024-01-01 onward. "
        "This is still small-sample, but it catches the worst in-sample mirages.\n\n"
        + md_table(top_records(stability_df, stability_cols, 14), 2)
    )

    sections.append("\n\n## De-Duplicated Candidate Rule Families\n\n")
    sections.append(md_table(top_records(rule_df, combo_cols, 12), 2))

    sections.append("\n\n## Feature Families\n\n")
    sections.append(md_table(top_records(family_df, family_cols, 12), 2))

    sections.append("\n\n## Model-Based Feature Importance\n\n")
    sections.append(md_table(top_records(importance_df, importance_cols, 25), 4))

    if not rule_df.empty:
        best = rule_df.iloc[0]
        sections.append(
            "\n\n## Practical Upgrade Read\n\n"
            f"The strongest mined bundle is `{best['conditions']}`. "
            f"Inside the observed strategy trades it covers {best['closed_rows']:.0f} closed rows, "
            f"hits {best['hit_rate_pct']:.1f}%, and has a {best['median_realized_pct']:.1f}% median realized return "
            f"versus the full-sample median of {base_median:.1f}%. "
            "Treat this as a candidate scoring layer, not a finished production rule, because the sample already contains "
            "selected trades rather than the full contemporaneous stock universe."
        )
    sections.append(
        "\n\n## Validation Warning\n\n"
        "These signals are mined on the OG selected-trade sample, so they explain what the strategy tended to buy. "
        "They do not yet prove standalone alpha. The next audit should score the same features across the full same-date "
        "candidate universe and run a walk-forward rebalance simulation."
    )
    return "".join(sections)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_data(Path(args.input))
    X = get_buy_matrix(df)
    pred_df = build_predicates(X, df)
    stats_df = predicate_stats(df, pred_df, args.min_closed, args.min_support, args.max_support)
    combo_df = combo_stats(df, pred_df, stats_df, args.min_closed)
    rule_df = representative_rules(combo_df)
    importance_df = feature_importance(df, X, out_dir)
    coverage_df = feature_coverage(X)
    family_df = summarize_families(stats_df, combo_df)
    stability_df = time_stability_stats(df, pred_df, combo_df)

    stats_df.to_csv(out_dir / "extended_predicate_stats.csv", index=False)
    pred_df.to_csv(out_dir / "extended_predicate_matrix.csv", index=False)
    combo_df.to_csv(out_dir / "extended_condition_bundles.csv", index=False)
    rule_df.to_csv(out_dir / "extended_candidate_rules.csv", index=False)
    importance_df.to_csv(out_dir / "extended_feature_importance.csv", index=False)
    coverage_df.to_csv(out_dir / "extended_feature_nan_coverage.csv", index=False)
    family_df.to_csv(out_dir / "extended_rule_families.csv", index=False)
    stability_df.to_csv(out_dir / "extended_time_stability.csv", index=False)

    report = make_report(df, X, stats_df, combo_df, rule_df, importance_df, family_df, stability_df)
    (out_dir / "extended_pattern_report.md").write_text(report, encoding="utf-8")

    print(f"Rows: {len(df)} total, {int(df['is_closed'].sum())} closed")
    print(f"Features mined: {X.shape[1]}")
    print(f"Predicates retained: {pred_df.shape[1]}")
    print(f"Single-condition stats: {len(stats_df)}")
    print(f"Bundles: {len(combo_df)}")
    print(f"Output: {out_dir}")
    if not rule_df.empty:
        print("\nTop candidate rules:")
        print(
            rule_df[
                [
                    "conditions",
                    "closed_rows",
                    "hit_rate_pct",
                    "median_realized_pct",
                    "mean_realized_pct",
                    "big25_minus_loser10_pp",
                ]
            ]
            .head(8)
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()
