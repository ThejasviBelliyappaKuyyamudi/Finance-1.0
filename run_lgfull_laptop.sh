#!/usr/bin/env bash
# Laptop half of finverse_lgfull: Super-Linear on every panel (the control), EXAONE on the 5,242 equity series the
# server does not take, and LG's evaluator on Super-Linear. Resumable; run under thermal_guard_restart.sh.
# When the server is done, finish with lgfull_finish.sh.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
echo "$(date +%T) forecasting"
./run_all.sh finverse_lgfull superlinear
./run_all.sh finverse_lgfull_laptop exaone
tail -n 1 logs/finverse_lgfull_superlinear.log logs/finverse_lgfull_laptop_exaone.log
echo "$(date +%T) scoring Super-Linear"
./lg_eval_all.sh finverse_lgfull superlinear
echo "$(date +%T) LAPTOP_DONE"
