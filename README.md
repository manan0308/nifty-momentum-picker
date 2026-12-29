# Nifty 500 Momentum Picker

Compare weekly stock selections from seven momentum rules and four consensus
variants. See which names entered, remained or left, inspect 63- and 126-day
return percentiles, and export both baskets to CSV. The picker works without a
broker, credentials or a server-side data provider.

## Run the weekly picker

From the repository root, start a static file server.

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory picker
```

Open [the picker](http://127.0.0.1:8000/). Select any of the **53 weekly
screens from 8 August 2025 through 7 August 2026**, choose a strategy and a
comparison, or click an overlap bar to change weeks. The archive ends on
7 August 2026. On that date, 476 of 500 constituents had sufficient data
and 257 passed the trend filter. These are historical selections.

For a public deployment, serve only the five files under [picker/](picker/)
at a directory URL with a trailing slash. The separate account dashboard
described below can display holdings and belongs behind authentication.

## Screen a current or custom universe

Select **Import prices** and choose a daily CSV up to 40 MB. The browser
processes the file locally. Choose **Use archive** to discard the import.

- The required header is `date,symbol,open,high,low,close,volume`.
- Use YYYY-MM-DD dates, uppercase tickers, adjusted daily prices and plain
  decimal numbers. Supply one row per symbol per day.
- A symbol needs at least 260 observations by the screen date, including a
  bar for that date. Include about two years of history for a full year of
  weekly results.
- The imported universe is yours. The browser does not infer membership,
  resolve ticker changes, fetch updates or adjust for corporate actions.
  If the last week is incomplete the latest available day is used.
- **Export CSV** saves the union of both baskets, including each stock's
  position, weekly status, return percentiles and base score.

## Reproduce the archive

The [pinned data release](https://github.com/manan0308/india-nifty-momentum-backtest/releases/tag/data-20260812)
contains historical daily bars, reconstructed membership intervals and
corporate-action flags. The archive includes derived selections and ranks
only. To rebuild from your local copy, point `GENERATION` to the directory
containing the three source files. The builder verifies their hashes first.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-picker.txt
GENERATION=../india-nifty-momentum-backtest/data/db/generations/20260812T115652.406683Z-cc4c723088b1
python -m scripts.live.picker --release "$GENERATION" --output dist/archive.js
cmp picker/archive.js dist/archive.js
```

For a custom static build, copy the UI to an isolated directory and generate
a replacement archive there. Keep the output private if it reflects private
inputs.

```sh
mkdir -p dist
cp picker/index.html picker/engine.js picker/app.js picker/style.css dist/
python -m scripts.live.picker --csv /path/to/daily.csv --output dist/archive.js
python -m http.server 8000 --bind 127.0.0.1 --directory dist
```

To compare every browser basket with the Python implementation on your own
daily bars, install Node and the full dependencies, then run the parity test.

```sh
PICKER_OHLCV_CSV=/path/to/daily.csv python -m pytest tests/test_picker.py -q
```

### How selections are calculated

The [builder](scripts/live/picker.py) computes indicators from adjusted daily
bars starting in January 2023 and samples the last observed session of each
Friday-ending week. On each date it applies the historical membership
intervals by ticker, including the entry date and excluding the exit date.
The 260-bar minimum, missing prices and active corporate-action exclusions
reduce coverage. Symbol changes and reconstructed membership can introduce
errors. See the [source limitations](https://github.com/manan0308/india-nifty-momentum-backtest/blob/main/KNOWN_LIMITATIONS.md).

The base score combines trend, volatility, turnover and momentum. Each rule
begins with an empty basket and receives its own previous weekly selections.
Winner-trailing rules use only the previous screen-to-screen price change.
Consensus variants combine five rules. Minimum-vote options can have identical
results when the remaining slots are filled by vote count. A score or
percentile is neither a forecast nor a realised basket return.

The browser [CSV engine](picker/engine.js) implements the same rules on the
uploaded universe. The [original research code](scripts/backtests/) and private
account monitor are also included for users who have their own sources.

## Safety Model

This project is research and monitoring infrastructure. It is not a trading
terminal.

- No order placement endpoints are implemented.
- No browser page receives broker tokens, API keys, or TOTP secrets.
- The live dashboard only reads recommendations, quote snapshots, broker P&L
  where configured, model ledgers, and the local SQLite journal.
- Groww credentials are used server-side for read-only LTP, holdings, and
  positions calls.
- Dhan credentials are used only by cache-refresh tooling for OHLCV data.
- Keep all secrets in environment variables, `/etc/momentum-live.env`, or ignored
  files under `data/secrets/`. Never commit real credentials.

See `docs/VPS_DEPLOYMENT.md` before exposing the dashboard outside localhost.

## Historical research baseline

The original research selected `rotate3_score`, named **Conviction Rotation 7/3**.
The figures below are historical model results from that research. The first
table uses a proxy universe of 700 stocks ranked by turnover. The
[point-in-time Nifty 500 tests](#robustness-checks) use a different universe
and produced lower returns. The underlying market data and original rebalance
calendar are external inputs. The weekly screens do not reproduce these figures.

Use only `execution_mode == next_close` from locally generated strict audit
outputs under `backtests/observed_calendar_top700/current/`.

Observed-calendar simulation for the top 700 stocks by turnover, net of modeled delivery costs

| Slice | Total Return | CAGR | Sharpe | Max DD | Avg Rebalance Turnover |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full 2020-2026 | 695.15% | 45.78% | 1.75 | -25.72% | 73.95% |
| Post-2024 | 59.79% | 22.37% | 0.96 | -25.72% | 80.20% |
| 2025 stress | 2.71% | 2.72% | 0.23 | -25.72% | 78.08% |

Accounting standard:

- Signal on the rebalance date.
- Execute at the next trading-day close.
- Mark NAV daily from close prices.
- Missing execution prices become cash sleeves.
- Initial entry costs are included from the Rs 500,000 starting capital.
- Final liquidation costs are charged in strict/PIT daily ledgers.
- No future-return availability is allowed to affect ranking or selection.

## Folder Map

| Path | Purpose |
| --- | --- |
| `scripts/data/` | Trade-log enrichment and expanded feature builders. |
| `scripts/mining/` | Reverse-engineering and pattern-mining research. |
| `scripts/backtests/` | Universe construction, strict audits, PIT robustness, weighting and consensus experiments. |
| `scripts/evo/` | Evo benchmark and gate commands for autonomous strategy optimization. |
| `scripts/live/` | Read-only local Groww/Dhan-cache live dashboard API. |
| `deployment/` | VPS systemd, timer, Nginx, and env templates for hosting the live dashboard. |
| `data/input/` | Optional local source workbook location. Ignored when it contains private inputs. |
| `data/processed/` | Ignored enriched trade logs and extended feature outputs. |
| `data/cache/` | Ignored local OHLCV/API cache. |
| `data/secrets/` | Ignored local token files. Never commit this. |
| `backtests/**/current/` | Ignored generated backtest and live-signal artifacts. |
| `strategies/` | Human-readable rule definitions and strategy status. |
| `reports/` | Ignored pattern-mining reports and explanatory research. |
| `archive/` | Deprecated exploratory artifacts retained for provenance. |

## Full research setup

Use Python 3.11 for the pinned research dependencies. The full setup includes
the weekly picker dependencies. See [Data sources](docs/DATA_SOURCES.md) for
the extra inputs for broker monitoring or historical research.

Create an optional virtual environment, then install dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Or install into your active Python environment:

```bash
python3 -m pip install -r requirements.txt
```

Run a smoke check that compiles core scripts without requiring private data:

```bash
make smoke
```

Run the regression test suite:

```bash
make test
```

## Configure Secrets Safely

For local runs, prefer shell environment variables:

```bash
export GROWW_ACCESS_TOKEN="..."
export GROWW_API_KEY="..."
export GROWW_TOTP_SECRET="..."
export DHAN_ACCESS_TOKEN="..."
export MOMENTUM_PRICE_DIR="/absolute/path/to/dhan_ohlcv/daily"
```

Or use ignored local files:

```bash
mkdir -p data/secrets
printf '%s' "$GROWW_ACCESS_TOKEN" > data/secrets/groww_access_token.txt
printf '%s' "$GROWW_API_KEY" > data/secrets/groww_api_key.txt
printf '%s' "$GROWW_TOTP_SECRET" > data/secrets/groww_totp_secret.txt
```

Do not put secrets in frontend JavaScript, committed Markdown, notebooks, CSVs,
or shell history snippets. `data/secrets/`, `data/cache/`, `data/live/`, `.env`,
and `.env.*` are ignored by git.

## Generate signals from your own data

To score one date from a local daily price cache, supply a directory of
`SYMBOL.parquet` files with `date`, `open`, `high`, `low`, `close` and `volume`
columns. Use at least 260 trading days for each symbol and include the chosen
date. Ensure enough symbols pass the trend filter to form a basket.
The live scorer ranks the available universe by turnover. For Nifty 500
research, provide the appropriate historical membership and prices separately.

```bash
python -m scripts.live.generate_live_signals --price-dir /path/to/daily --live-date 2025-12-26
```

For the full observed-calendar pipeline, supply the timeline workbook and
processed trade log described in [Data sources](docs/DATA_SOURCES.md), then run
the following targets.

```bash
make strict
make weighting
make consensus
```

Robustness checks:

```bash
make pit-actual
make pit-2014
```

Generate the current live basket from an existing price cache without refreshing
the cache:

```bash
python3 -m scripts.live.refresh_signals --skip-cache-refresh
```

Generate for an explicit signal date:

```bash
python3 -m scripts.live.refresh_signals --skip-cache-refresh --live-date 2026-04-30
```

If `--skip-cache-refresh` is omitted, the refresh command updates the Dhan OHLCV
cache first and requires `DHAN_ACCESS_TOKEN`. The generated live files are
written under `backtests/observed_calendar_top700/current/`, and refresh history
is written to the local SQLite journal under `data/live/`.

Score the current strategy suite with the Evo durability benchmark:

```bash
make evo-score
```

See `docs/EVO.md` for the Evo plugin/CLI setup and suggested `evo init` command.

## Run The Live Dashboard

Start the read-only local monitor:

```bash
python3 -m scripts.live.server --port 8787
```

Open `http://127.0.0.1:8787/`.

Useful health endpoints:

```bash
curl http://127.0.0.1:8787/api/health
curl http://127.0.0.1:8787/api/state
curl http://127.0.0.1:8787/api/journal
```

The server keeps Groww credentials server-side. It reads either
`GROWW_ACCESS_TOKEN` / `data/secrets/groww_access_token.txt`, or
`GROWW_API_KEY` plus `GROWW_TOTP_SECRET` from env / ignored secret files. It uses
Groww read-only LTP/portfolio endpoints when available and falls back to the
local Dhan OHLCV cache when live quotes are unavailable.

The server prints `Read-only mode: no order endpoints are implemented.` at
startup. That is an intentional product boundary, not a missing feature.

## Deploy To A VPS

Deployment files live in `deployment/`:

- `deployment/env.example`
- `deployment/momentum-live.service`
- `deployment/momentum-signal-refresh.service`
- `deployment/momentum-signal-refresh.timer`
- `deployment/nginx_momentum_live.conf`

The recommended VPS shape is systemd on `127.0.0.1:8787`, Nginx HTTPS reverse
proxy, Basic Auth or VPN/Tailscale protection, and secrets in
`/etc/momentum-live.env`. See `docs/VPS_DEPLOYMENT.md` for the full runbook.

The `pit-2014` command uses a monthly rebalance calendar because pre-2020 observed rebalance dates are not available in this repo. Do not compare it directly to the observed-calendar headline.

## Robustness Checks

PIT Nifty500, same observed 2020-2026 calendar, `rotate3_score`:

| Slice | Total Return | CAGR | Sharpe | Max DD | Avg Rebalance Turnover |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2020-2026 | 296.03% | 28.43% | 1.35 | -26.66% | 67.78% |
| 2024-2026 | 46.13% | 17.75% | 0.86 | -26.66% | 70.29% |

PIT Nifty500 monthly 2014-2026, `rotate3_score`:

| Slice | Total Return | CAGR | Sharpe | Max DD | Avg Rebalance Turnover |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2014-2026 | 1191.94% | 23.29% | 1.12 | -38.52% | 68.56% |
| 2020-2026 | 132.70% | 14.32% | 0.73 | -38.52% | 68.46% |
| 2024-2026 | -9.23% | -4.10% | -0.08 | -38.44% | 70.20% |

## Known Limits

- The observed top-700 turnover universe is a proxy and performs much better than PIT Nifty500 robustness.
- The 2014-2026 run is monthly, not the original observed rebalance calendar.
- Research variants are post-hoc until they pass a predeclared forward window.
- Transaction costs are modeled, but taxes, impact, execution slippage, and rejected orders are not.
- External price and membership sources still live outside this repo; see `config/paths.example.toml`.
