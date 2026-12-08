#!/usr/bin/env bash
# Server half of finverse_lgfull (TU Ilmenau hub, run inside tmux): EXAONE on every panel but Equity Close plus
# 901 equity series, LG's evaluator on the server's panels, and a tar of the equity forecasts for the laptop.
# Resumable. Logs: logs/finverse_lgfull_server_exaone.log, logs/lg_eval_finverse_lgfull_server_eval_exaone.log
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
echo "$(date +%T) forecasting"
./run_all.sh finverse_lgfull_server exaone
tail -n 1 logs/finverse_lgfull_server_exaone.log
echo "$(date +%T) scoring the server's panels"
./lg_eval_all.sh finverse_lgfull_server_eval exaone
echo "$(date +%T) packing the equity forecasts"
tar cf ../../server_equity.tar -C results/finverse_lgfull/exaone "Equity OHLCV Close__Business-daily"
ls -la ../../server_equity.tar lg_preds/finverse_lgfull_server_eval/exaone/result/result.json
echo "$(date +%T) SERVER_DONE"
