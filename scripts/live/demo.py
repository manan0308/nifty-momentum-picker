"""Run the real momentum picker on two simulated dates and write an offline HTML demo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .generate_live_signals import build_live_signal, build_live_snapshot

DATES = pd.bdate_range(end="2025-12-26", periods=320)
UNIVERSE_SIZE = 36


def simulate_prices(price_dir: Path) -> dict[str, list[float]]:
    """Write fictional trading histories in the same schema as a local price cache."""
    rng = np.random.default_rng(383)
    history = {}
    for i in range(UNIVERSE_SIZE):
        symbol = f"SIM{i + 1:02d}"
        drift = rng.uniform(-0.0007, 0.0022)
        close = (80 + 10 * i) * np.exp(rng.normal(drift, 0.016, len(DATES)).cumsum())
        open_ = np.r_[close[0], close[:-1]] * rng.uniform(0.99, 1.01, len(DATES))
        prices = pd.DataFrame({
            "date": DATES,
            "open": open_,
            "high": np.maximum(open_, close) * rng.uniform(1, 1.02, len(DATES)),
            "low": np.minimum(open_, close) * rng.uniform(0.98, 1, len(DATES)),
            "close": close,
            "volume": rng.integers(100_000, 8_000_000, len(DATES)),
        })
        prices.to_parquet(price_dir / f"{symbol}.parquet", index=False)
        history[symbol] = close.round(2).tolist()
    return history


def demo_data() -> list[dict]:
    """Generate signals in an isolated directory, without opening any personal logs."""
    snapshots = []
    with TemporaryDirectory(prefix="momentum-demo-") as tmp:
        price_dir, out_dir = Path(tmp) / "prices", Path(tmp) / "signals"
        price_dir.mkdir()
        history = simulate_prices(price_dir)
        previous = None
        for end in (len(DATES) - 20, len(DATES)):
            date = DATES[end - 1].date().isoformat()
            args = argparse.Namespace(
                live_date=date, price_dir=price_dir, out_dir=out_dir,
                top_n_universe=UNIVERSE_SIZE, min_price_rows=260,
            )
            scored = build_live_snapshot(args)
            if len(scored) != UNIVERSE_SIZE:
                raise RuntimeError("The demo requires all simulated histories to be readable")
            if previous is not None:
                # A trailing winner can only use the return known at this rebalance.
                change = 100 * (scored.set_index("symbol").close / previous - 1)
                change.rename("forward_return_pct").reset_index().assign(period_id=1).to_parquet(
                    out_dir / "candidate_snapshot_scores.parquet", index=False
                )
            picks = build_live_signal(scored, out_dir, date, names={})
            strategies = {}
            for name, group in picks.groupby("strategy"):
                active = group[group.action != "SELL"]
                strategies[name] = {
                    "picks": active.symbol.tolist(),
                    "removed": group.loc[group.action == "SELL", "symbol"].tolist(),
                }
                # Feed each strategy its own prior basket on the second date.
                pd.DataFrame([{"period_id": 1, "symbols": ",".join(active.symbol)}]).to_csv(
                    out_dir / f"persistence_{name}_periods.csv", index=False
                )
            snapshots.append({
                "date": date,
                "strategies": strategies,
                "eligible": int(scored.trend_gate.sum()),
                "stocks": {
                    row.symbol: {
                        "score": round(row.controlled_score, 2),
                        "r63": round(row.ret_63d_pct, 2),
                        "r126": round(row.ret_126d_pct, 2),
                        "prices": history[row.symbol][end - 64:end],
                    }
                    for row in scored.itertuples()
                },
            })
            previous = scored.set_index("symbol").close
    return snapshots


def write_demo(target: Path) -> None:
    template = Path(__file__).with_name("demo.html").read_text(encoding="utf-8")
    payload = json.dumps(demo_data(), allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(template.replace("__SNAPSHOTS__", payload), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("dist/index.html"))
    target = parser.parse_args().output
    write_demo(target)
    print(f"Open {target.resolve().as_uri()} in a browser.")
