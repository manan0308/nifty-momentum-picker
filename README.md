# Momentum Live

Momentum Live is a read-only research and monitoring stack for momentum
strategy research. It contains the strategy research code, no-lookahead
backtest engines, live signal generation, a server-side Groww/Dhan quote layer,
and a private dashboard for current recommendations and P&L monitoring.

The public repo intentionally does not include real broker credentials,
proprietary trade logs, generated price caches, SQLite journals, or full
backtest ledgers. Generate or mount those locally.

## Try the picker offline

Run these commands from the repository root with Python 3.11. The demo
uses the same signal generator as the live workflow. It needs no broker
account, API key, spreadsheet or downloaded market data.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo.txt
python -m scripts.live.demo
```

Open `dist/index.html` in your browser and switch between the two dates.
With **Conviction rotation 7/3**, seven of the original ten names stay in the
second basket. Try **Fresh top 10** to see how the turnover changes.

The demo creates 320 days of synthetic daily prices and volumes for 36
fictional symbols in a temporary directory. It computes indicators, scores
both dates and runs seven stock selection rules plus four consensus variants.
Each rule starts the second date with its own earlier holdings. The results
illustrate how the rules work. They convey no investment recommendation or
evidence of real-world returns.

**For a public website**, serve only the generated `dist/index.html` as a
static file. It runs entirely in the browser. Keep the separate live dashboard
and its API private because they can display account balances and holdings.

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
calendar are external inputs and the demo does not reproduce these figures.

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
everything in the offline demo. See [Data sources](docs/DATA_SOURCES.md) for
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
