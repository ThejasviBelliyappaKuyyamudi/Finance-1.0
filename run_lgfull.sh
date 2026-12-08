#!/usr/bin/env bash
# Full FinVerse run with LG's origin rule (finverse_lgfull): Super-Linear as the control, then EXAONE,
# then LG's evaluator, then the leaderboard rank on every reproducible cell.
#
#   ./run_lgfull.sh                      # everything
#   EXAONE_BATCH=4096 RUN_CHUNK=16384 ./run_lgfull.sh   # larger GPU (batch only changes outputs by <3e-6)
#
# Resumable: finished series are skipped on a restart. Rows already forecast in finverse_full are reused.
# Logs: logs/finverse_lgfull_<model>.log, logs/lg_eval_finverse_lgfull_<model>.log, logs/rank_lgfull.txt
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
echo "$(date +%T) forecasting"
./run_all.sh finverse_lgfull superlinear exaone
tail -n 1 logs/finverse_lgfull_superlinear.log logs/finverse_lgfull_exaone.log
echo "$(date +%T) scoring"
./lg_eval_all.sh finverse_lgfull superlinear exaone
../finverse_supp/.venv/bin/python rank_lgfull.py finverse_lgfull | tee logs/rank_lgfull.txt
