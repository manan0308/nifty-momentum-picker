# Nifty 500 Momentum Picker

**[Open the momentum picker](https://www.mananagarwal.in/ai-tinkering/momentum/)** · [AI Projects](https://www.mananagarwal.in/ai-tinkering/)

Which stocks did a momentum rule select this week, and how did the list change?
Compare seven rules and four consensus variants side by side. The picker opens
with **74 historical weeks from 8 August 2025 to 1 January 2027**. You can use it
on a phone or computer without signing in or connecting a broker.

## Compare returns after costs

Choose **Strategy returns** and **6 months** or **12 months**. All 11 rules
are ranked by cumulative return after trading costs. The first row shows the
Nifty 500 price index. The gap is measured in percentage points. Select any
strategy for its daily path, fees, starting and ending amounts, and the peak
and trough of its largest drawdown. **Export results** saves the active
window, including the benchmark, to a CSV.

- Each independent test starts with ₹5,00,000 at the close on 1 July or
  1 January 2026. Entry buys the last completed basket available before
  that date. Each subsequent weekly signal trades at the next NSE close.
  All positions are sold at the 1 January 2027 close. The signal generated
  that evening has no effect on either return.
- Each of ten slots gets 10% of capital after costs, with fractional shares
  and cash for empty slots. The [cost model](scripts/backtests/run_pit2014_strict_strategies.py)
  applies brokerage, exchange and regulatory fees, STT, stamp duty, GST
  and applicable depository charges to changes in positions, including
  entry and exit. Costs vary with portfolio size and turnover. Slippage,
  market impact, personal taxes and cash interest are excluded.
- The benchmark uses the same dates with no fees. Neither side includes
  dividends. Drawdown measures the worst decline from a prior daily closing
  peak or initial cash, whichever is greater. Equal returns share a rank.
  The rules were chosen using historical data. A reconstruction of their
  weekly selections should not be interpreted as a live track record.

## Compare two baskets

1. Choose a **Week ending** date or step through adjacent weeks with the arrows.
2. Choose **Strategy** and **Compare with**. Start with *Conviction rotation 7/3* and *Fresh top 10* to see how retaining existing holdings changes the list.
3. Check the new and retained names. On a phone, tap **Overlap** for the second basket. Pick a bar to change weeks. **Export CSV** saves both lists in one file with positions, weekly status, return ranks and scores.

A 63-day rank of 90 puts the stock in roughly the top tenth by return among
the stocks scored that week. The base score also weighs trend, volatility
and turnover. Each strategy applies its own selection rules, so the highest
score need not appear first. These are research screens. They do not predict
returns, fetch live quotes or place orders.

## Use your own prices

For a more recent date or a different universe, choose **Import prices** and
select a daily CSV up to 40 MB. Processing stays in the browser tab. **Use
archive** restores the original results.

```csv
date,symbol,open,high,low,close,volume
```

Supply one row per symbol per trading day, with `YYYY-MM-DD` dates, uppercase
tickers, adjusted prices and plain decimal numbers. Each eligible symbol needs
at least 260 observations, including a bar on the screening date. Roughly two
years of daily history give a year of weekly screens. The picker considers up
to 53 weeks and uses the last available day in each Friday-ending week, even
when the final week is incomplete. It uses the symbols you supply and makes
no index or corporate-action adjustments to imports.

## What the archive covers

The [builder](scripts/live/refresh_picker.py) starts with daily prices from
January 2023 and adds **100 final NSE trading sessions** after 7 August 2026.
The [last close](https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_20270101_F_0000.csv.zip)
is **1 January 2027**. Of 500 members, 487 had enough eligible history and
153 passed the trend filter. Ten had fewer than 260 observations. Three
REITs trade in the RR series, outside the EQ, BE and BZ series used here.

Each week uses [reconstructed membership](https://github.com/manan0308/india-nifty-momentum-backtest/blob/main/dataset/nifty500_2026.json)
on the screening date. Applying today's list to old weeks would include future
entrants and miss companies that later left. The 31 December roster matched
the NSE list for 1 January by symbol and ISIN. I restored two missing weekend Budget sessions on
[1 February 2025](https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_20250201_F_0000.csv.zip)
and [1 February 2026](https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_20260201_F_0000.csv.zip).
The corrected price and membership history changed at least one ordered
basket in 41 of the original 53 weeks. The weekly dates stayed the same.

The update checks symbols and identifiers against [NSE daily reports](https://www.nseindia.com/all-reports).
It links two same-security ticker changes and adjusts prices and volumes for
[splits and bonuses](https://www.nseindia.com/companies-listing/corporate-filings-actions)
across six stocks, including the combined 20× adjustment for Bosch. It skips
HEG and HEGAM after the demerger because pre- and post-event prices are
hard to compare.
The extension uses price returns and excludes cash distributions. Historical
membership is a reconstruction. See the [source limitations](https://github.com/manan0308/india-nifty-momentum-backtest/blob/main/KNOWN_LIMITATIONS.md).

The first week starts with an empty basket. Later weeks use the preceding
basket for that rule. Consensus variants combine five strategies. Two vote
thresholds can produce the same result when open slots are filled by vote
count. See the [browser calculations](picker/engine.js) for details.

## Run the weekly picker

From the repository root, start a static file server and open
[the local picker](http://127.0.0.1:8000/).

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory picker
```

No package installation is needed to view the app. For hosting, publish only
the seven files inside [picker/](picker/) under a URL ending in `/`. Keep the
[optional account monitor](docs/RESEARCH.md) private. Its data and credentials
are separate from the picker. See the [deployment guide](docs/VPS_DEPLOYMENT.md).

## Rebuild and test

Use the [Nifty history repository](https://github.com/manan0308/india-nifty-momentum-backtest)
with the December 2026 membership ledger and extract its
[pinned data release](https://github.com/manan0308/india-nifty-momentum-backtest/releases/tag/data-20260812).
Set `GENERATION` to the extracted folder. Use a new path for the extended
membership file. The command preserves any previous export.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-picker.txt
HISTORY=../india-nifty-momentum-backtest
GENERATION="$HISTORY/data/db/generations/20260812T115652.406683Z-cc4c723088b1"
python "$HISTORY/scripts/constituents.py" --input "$GENERATION/nifty500_membership.parquet" --parquet data/cache/extended.parquet
python -m scripts.live.refresh_picker --release "$GENERATION" --membership data/cache/extended.parquet --download --output dist/archive.js
cmp picker/archive.js dist/archive.js
python -m scripts.live.performance --cache data/cache/performance --download --output dist/performance.js
cmp picker/performance.js dist/performance.js
```

The refresh verifies the base files, interval digest and each final CSV against
the [session manifest](scripts/live/nse_sessions.sha256). If you already have
the daily ZIPs as `YYYY-MM-DD.zip`, pass `--cache PATH` instead of `--download`.
Missing dates, a revised file or a membership mismatch stop the build before
it replaces the archive. The manifest pins the edition to 1 January. Publishing
a later week requires reviewing the new dates, members and corporate actions.
The [returns builder](scripts/live/performance.py) verifies the exact
picker archive and 248 pairs of [exchange file hashes](scripts/live/returns.sha256).
Each date needs the NSE final stock bhavcopy as `YYYY-MM-DD.zip` and the
closing index report as `YYYY-MM-DD.csv`. To use an existing cache, leave off
`--download`. A changed archive requires a fresh review of the calendar,
adjustments, fees and comparison periods. The browser receives only derived
results. Loading a private CSV never changes these historical rankings.

For a private build from your own data, use the same environment. Keep the
generated folder private because it contains your derived selections.

```sh
mkdir -p dist
cp picker/engine.js picker/app.js picker/style.css dist/
sed -e '/src=".\/performance.js"/d' -e '/src=".\/returns.js"/d' -e '/id="returnsLink"/d' picker/index.html >dist/index.html
python -m scripts.live.picker --csv /path/to/daily.csv --output dist/archive.js
python -m http.server 8000 --bind 127.0.0.1 --directory dist
```

The full test suite uses Python 3.11. Node and a local daily CSV enable the
optional browser versus Python calculation check.

```sh
python -m pip install -r requirements.txt
python -m pytest -q
PICKER_OHLCV_CSV=/path/to/daily.csv python -m pytest tests/test_picker.py -q
```

For historical model results and the different universes behind them, see
[research and private monitoring](docs/RESEARCH.md), the
[results guide](docs/RESULTS_GUIDE.md) and [data sources](docs/DATA_SOURCES.md).
