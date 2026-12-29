# VPS deployment

For the [public screener](../README.md#run-the-weekly-picker), serve the five static files inside `picker/` under one directory. Use a trailing slash in the public URL so relative asset links resolve correctly. The OHLCV importer runs locally in a browser worker. Keep the account dashboard and broker API separate.

## Private monitoring server

This app is read-only: it serves strategy recommendations, Groww live LTP,
portfolio P&L, model ledger P&L, and a SQLite journal. It does not implement
order execution, alerting, broker-fill reconciliation, or any route that places
orders.

Use a VPS only if you can protect the page. It contains private recommendation
and portfolio information.

## Recommended Shape

- App runs on `127.0.0.1:8787`.
- Nginx reverse-proxies HTTPS to the local app.
- `momentum-live.service` keeps the dashboard alive.
- `momentum-signal-refresh.timer` runs after Indian market close on weekdays.
- Real broker credentials live only in `/etc/momentum-live.env`.
- SQLite journal lives at `data/live/live_portfolio.sqlite`.
- The browser talks only to the local backend. It never receives Groww, Dhan, or
  TOTP secrets.

## Prerequisites

- Ubuntu/Debian VPS with Python 3.11 or newer.
- Git access to the repo.
- Nginx and a domain or private network route.
- A copied Dhan OHLCV cache, or `DHAN_ACCESS_TOKEN` configured so the scheduled
  refresh can update the cache.
- Optional Groww Trading API credentials for live LTP and broker P&L. Without
  Groww credentials, the dashboard can still serve model state and cache-backed
  prices where available.

## First Deploy

Set `YOUR_REPO_URL` to the public repository URL before running these commands.

```bash
sudo useradd --system --create-home --shell /usr/sbin/nologin momentum
sudo mkdir -p /opt/momentum-live
sudo chown momentum:momentum /opt/momentum-live
sudo -u momentum git clone "$YOUR_REPO_URL" /opt/momentum-live
cd /opt/momentum-live
sudo -u momentum python3.11 -m venv .venv
sudo -u momentum .venv/bin/pip install -r requirements.txt
sudo install -o root -g root -m 600 deployment/env.example /etc/momentum-live.env
```

Edit `/etc/momentum-live.env` and set only the values you need:

```bash
# Groww read-only live quotes, holdings, and positions.
GROWW_API_KEY=...
GROWW_TOTP_SECRET=...
# Optional if you generate the Groww access token outside the app.
GROWW_ACCESS_TOKEN=...

# Dhan OHLCV cache refresh.
DHAN_ACCESS_TOKEN=...
MOMENTUM_PRICE_DIR=/opt/momentum-live/data/cache/dhan_ohlcv/daily
```

Never put these values in committed files, Nginx config, browser JavaScript, or
systemd unit files. The provided services read `/etc/momentum-live.env`.

The GitHub repo does not include private generated artifacts. Either generate
signals on the VPS:

```bash
cd /opt/momentum-live
.venv/bin/python -m scripts.live.refresh_signals --workers 6
```

Or copy the required local research artifacts and Dhan cache from the Mac to the
VPS:

```bash
rsync -av "backtests/observed_calendar_top700/current/" user@vps:/opt/momentum-live/backtests/observed_calendar_top700/current/
rsync -av "data/cache/dhan_ohlcv/daily/" user@vps:/opt/momentum-live/data/cache/dhan_ohlcv/daily/
```

Then install services:

```bash
sudo cp deployment/momentum-live.service /etc/systemd/system/
sudo cp deployment/momentum-signal-refresh.service /etc/systemd/system/
sudo cp deployment/momentum-signal-refresh.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now momentum-live.service
sudo systemctl enable --now momentum-signal-refresh.timer
```

Check service health:

```bash
sudo systemctl status momentum-live.service
curl http://127.0.0.1:8787/api/health
```

## Access the private dashboard

To use the dashboard without a public endpoint, keep it on the default
loopback address and run the following command on your computer. Replace
`user@vps` with your SSH destination.

```bash
ssh -N -L 8787:127.0.0.1:8787 user@vps
```

Open `http://127.0.0.1:8787/` locally while the tunnel is running.

For a separate HTTPS endpoint, the Nginx template requires an existing TLS
certificate and Basic Auth. Provision your certificate first. On a new
installation create the password file below. Omit `-c` if the file already
exists so other users are preserved. Replace the hostname and both certificate
paths in the installed configuration before enabling it.

```bash
sudo apt-get install apache2-utils
sudo htpasswd -c /etc/nginx/.htpasswd-momentum monitor
sudo cp deployment/nginx_momentum_live.conf /etc/nginx/sites-available/momentum-live
sudoedit /etc/nginx/sites-available/momentum-live
sudo ln -s /etc/nginx/sites-available/momentum-live /etc/nginx/sites-enabled/momentum-live
sudo nginx -t && sudo systemctl reload nginx
```

Verify that unauthenticated requests to the site and `/api/state` both return
HTTP 401 before connecting any broker account.

## Manual Refresh

```bash
cd /opt/momentum-live
.venv/bin/python -m scripts.live.refresh_signals --skip-cache-refresh --live-date 2026-05-05
```

Refresh the Dhan cache first, then generate live signals:

```bash
cd /opt/momentum-live
.venv/bin/python -m scripts.live.refresh_signals --workers 6
```

The timer is intentionally weekday-daily instead of trying to infer the strategy
calendar. If there is no new market data, the refresh is idempotent and the app
continues to serve the latest generated basket.

## Operations

Useful commands:

```bash
sudo journalctl -u momentum-live.service -f
sudo journalctl -u momentum-signal-refresh.service -n 200
sudo systemctl restart momentum-live.service
sudo systemctl start momentum-signal-refresh.service
```

The dashboard should report read-only mode at startup. If future code adds order
execution, deployment should remain disabled until the README and this runbook
are updated with an explicit new safety review.
