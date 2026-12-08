#!/usr/bin/env bash
# Usage: run_all.sh <arm> <model>...   Logs go to top5/logs/<arm>_<model>.log
set -euo pipefail
cd "$(dirname "$0")"
arm=$1; shift
mkdir -p logs
for model in "$@"; do
  if [ "$model" = exaone ]; then
    PYTHONPATH=../EXAONE-Forecast/src ../EXAONE-Forecast/.venv/bin/python run.py --model exaone --arm "$arm"
  elif [ "$model" = tirex11 ]; then
    (source env.sh; .venv/bin/python run.py --model tirex11 --arm "$arm")
  elif [ "$model" = toto2_4m ]; then
    .venv_toto/bin/python run.py --model toto2_4m --arm "$arm"
  elif [[ "$model" == ttm_r3* ]]; then
    .venv_ttm/bin/python run.py --model "$model" --arm "$arm"
  elif [ "$model" = superlinear ]; then
    .venv_superlinear/bin/python run.py --model superlinear --arm "$arm"
  else
    .venv/bin/python run.py --model "$model" --arm "$arm"
  fi > "logs/${arm}_${model}.log" 2>&1
done
