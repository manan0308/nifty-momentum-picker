PY ?= python3 -B
TRADE_LOG_INPUT ?= data/input/trade_log.xlsx

.PHONY: picker smoke test enrich features mining universe persistence strict weighting consensus pit-actual pit-2014 evo-score evo-score-refresh evo-gate live refresh-live all

smoke:
	$(PY) -m py_compile scripts/data/enrich_trades.py scripts/data/compute_extended_trade_features.py scripts/mining/mine_trade_patterns.py scripts/mining/mine_extended_patterns.py scripts/backtests/validate_universe_rules.py scripts/backtests/run_persistence_experiments.py scripts/backtests/run_strict_bias_audit.py scripts/backtests/run_weighting_experiments.py scripts/backtests/run_consensus_strategy_experiment.py scripts/backtests/run_pit500_actual_calendar_strict.py scripts/backtests/run_pit2014_strict_strategies.py scripts/evo/benchmark_strategy_research.py scripts/evo/gate_strategy_research.py scripts/live/server.py scripts/live/groww_client.py scripts/live/live_portfolio.py scripts/live/journal.py scripts/live/generate_live_signals.py scripts/live/refresh_signals.py
	$(PY) -c 'from scripts.live.groww_client import chunked; assert chunked(["a","b","c"], 2) == [["a","b"],["c"]]; print("smoke ok")'

picker:
	$(PY) -m http.server 8000 --bind 127.0.0.1 --directory picker

test:
	$(PY) -m pytest -q

evo-score:
	$(PY) scripts/evo/benchmark_strategy_research.py --target scripts/backtests/run_sector_asset_overlay_experiment.py --worktree .

evo-score-refresh:
	$(PY) scripts/evo/benchmark_strategy_research.py --target scripts/backtests/run_sector_asset_overlay_experiment.py --worktree . --refresh

evo-gate:
	$(PY) scripts/evo/gate_strategy_research.py --target scripts/backtests/run_sector_asset_overlay_experiment.py --worktree .

live:
	$(PY) -m scripts.live.server --port 8787

refresh-live:
	$(PY) -m scripts.live.refresh_signals --skip-cache-refresh

enrich:
	$(PY) scripts/data/enrich_trades.py --token-file data/secrets/token.txt --input "$(TRADE_LOG_INPUT)" --sqlite

features:
	$(PY) scripts/data/compute_extended_trade_features.py

mining:
	$(PY) scripts/mining/mine_trade_patterns.py
	$(PY) scripts/mining/mine_extended_patterns.py

universe:
	$(PY) scripts/backtests/validate_universe_rules.py

persistence: universe
	$(PY) scripts/backtests/run_persistence_experiments.py

strict: persistence
	$(PY) scripts/backtests/run_strict_bias_audit.py

weighting: strict
	$(PY) scripts/backtests/run_weighting_experiments.py

consensus: strict
	$(PY) scripts/backtests/run_consensus_strategy_experiment.py

pit-actual:
	$(PY) scripts/backtests/run_pit500_actual_calendar_strict.py

pit-2014:
	$(PY) scripts/backtests/run_pit2014_strict_strategies.py

all: strict weighting consensus pit-actual pit-2014
