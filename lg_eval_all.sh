#!/bin/bash
# Convert an arm's forecasts to LG format and score them with LG's evaluator.
# Usage: lg_eval_all.sh [arm] [model...]   (default: finverse_monthly and its five models)
cd "$(dirname "$0")"
PY=../finverse_supp/.venv/bin/python
arm=${1:-finverse_monthly}
shift || true
models=${*:-exaone chronos2 ttm_r3 superlinear toto2_4m}
for m in $models; do
  echo "$(date +%T) convert $m"
  $PY to_lg_preds.py "$arm" $m
  echo "$(date +%T) evaluate $m"
  $PY -c "
from finverse.evaluate import evaluate
evaluate('lg_preds/$arm/$m', test_data_dir='../finverse_hf/test_data', skip_sanity_check=True, n_workers=6, verbose=False, model_name='$m')
" > logs/lg_eval_${arm}_$m.log 2>&1
  echo "$(date +%T) done $m (exit $?)"
done
