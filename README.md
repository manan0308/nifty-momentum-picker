# Nifty 500 Momentum Picker

**[Open the momentum picker](https://www.mananagarwal.in/ai-tinkering/momentum/)** · [All apps](https://www.mananagarwal.in/apps/)

Which stocks did a momentum rule select this week, and how did the list change?
Compare seven rules and four consensus variants side by side. The picker opens
with **53 historical weeks from 8 August 2025 to 7 August 2026**. You can use it
on a phone or computer without signing in or connecting a broker.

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

The [builder](scripts/live/picker.py) uses adjusted daily bars beginning in
January 2023 and matches tickers to reconstructed Nifty 500 membership on
each screening date. On 7 August 2026, **476 of 500** stocks had sufficient
eligible data and **257** passed the trend filter. Missing prices, corporate
actions, renames and short histories can reduce coverage. See the
[source limitations](https://github.com/manan0308/india-nifty-momentum-backtest/blob/main/KNOWN_LIMITATIONS.md).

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
the five files inside [picker/](picker/) under a URL ending in `/`. Keep the
[optional account monitor](docs/RESEARCH.md) private. Its data and credentials
are separate from the picker. See the [deployment guide](docs/VPS_DEPLOYMENT.md).

## Rebuild and test

Download and extract the [pinned data release](https://github.com/manan0308/india-nifty-momentum-backtest/releases/tag/data-20260812)
if you want to recreate the archive. Set `GENERATION` to the extracted
generation directory. The builder verifies the three source files by hash
and writes derived selections and ranks.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-picker.txt
GENERATION=../india-nifty-momentum-backtest/data/db/generations/20260812T115652.406683Z-cc4c723088b1
python -m scripts.live.picker --release "$GENERATION" --output dist/archive.js
cmp picker/archive.js dist/archive.js
```

For a private build from your own data, use the same environment. Keep the
generated folder private because it contains your derived selections.

```sh
mkdir -p dist
cp picker/index.html picker/engine.js picker/app.js picker/style.css dist/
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
