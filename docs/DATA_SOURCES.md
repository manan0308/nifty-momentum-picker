# Data Sources

This repo is intentionally not fully self-contained. Some input workbooks,
price caches, and broker credentials stay outside git.

Generated local processed data, ignored by git:

- `data/processed/trade_log_enriched.csv`
- `data/processed/trade_log_enriched.sqlite`
- `data/processed/trade_log_extended_features.csv`
- `data/processed/extended_feature_coverage.csv`

Ignored local data:

- `data/cache/trade_enrichment/`: Dhan/yfinance/NSE enrichment cache.
- `data/cache/dhan_ohlcv/daily/`: optional copied Dhan OHLCV daily cache for
  live signal generation and quote fallback.
- `data/live/`: local SQLite journal written by live refresh and dashboard runs.
- `data/secrets/`: local broker token files. Never commit this directory.
- `.env` / `.env.*`: local shell-style environment files. Never commit real
  values.

External dependencies used by scripts, supplied by environment variables or CLI
flags:

- Timeline workbook: set `MOMENTUM_TIMELINE_XLSX` or pass `--timeline`.
- Dhan OHLCV cache: set `MOMENTUM_PRICE_DIR` or pass `--price-dir`.
- Sector universe CSV: set `MOMENTUM_UNIVERSE_CSV`.
- PIT Nifty500 membership: set `MOMENTUM_PIT500_MEMBERSHIP_CSV`.
- PIT Nifty500 price directory: set `MOMENTUM_PIT500_PRICE_DIR`.
- Optional external momentum repo root: set `MOMENTUM_EXTERNAL_ROOT`.

Environment variables used by live tooling:

- `MOMENTUM_PRICE_DIR`: Dhan OHLCV cache directory. Defaults vary by script, so set it
  explicitly on a VPS.
- `MOMENTUM_TIMELINE_XLSX`: source workbook for the original constituent timeline.
- `MOMENTUM_UNIVERSE_CSV`: sector/universe metadata used by overlay research.
- `MOMENTUM_PIT500_MEMBERSHIP_CSV`: PIT Nifty500 daily membership CSV.
- `MOMENTUM_PIT500_PRICE_DIR`: PIT Nifty500 daily price parquet directory.
- `MOMENTUM_EXTERNAL_ROOT`: optional root used to derive PIT500 paths when the two
  explicit PIT variables are not set.
- `DHAN_ACCESS_TOKEN`: used by `scripts/data/update_dhan_daily_cache.py` when
  `scripts.live.refresh_signals` refreshes the cache.
- `GROWW_ACCESS_TOKEN`: optional Groww Trading API access token for read-only
  quote and portfolio calls.
- `GROWW_API_KEY` and `GROWW_TOTP_SECRET`: optional server-side credentials used
  to generate a Groww access token.

Ignored local Groww secret files supported by the read-only live backend:

- `data/secrets/groww_access_token.txt`
- `data/secrets/groww_token.txt`
- `data/secrets/groww_api_key.txt`
- `data/secrets/groww_totp_secret.txt`

The repo is cleaned, but not fully portable until those external sources are
copied or replaced with configurable paths. Keep copied caches and generated
SQLite files local unless you intentionally publish sanitized artifacts.
