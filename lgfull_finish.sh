#!/usr/bin/env bash
# Last step on the laptop, after both halves are done. Expects in top5/:
#   server_equity.tar  and  lg_preds/finverse_lgfull_server_eval/exaone/result/result.json  (both from the server)
# Merges the server's equity forecasts, scores the whole equity panel for EXAONE and Super-Linear, checks that
# scoring a panel on its own gives the same cells as scoring all panels together, and ranks.
set -euo pipefail
cd "$(dirname "$0")"
PY=../finverse_supp/.venv/bin/python
tar xf server_equity.tar -C results/finverse_lgfull/exaone
.venv/bin/python - <<'PY'
from common import done, load_series, origins_for, panels, result_path, series_files, WINDOW
missing = 0
for _, freq, folder in panels("finverse_lgfull_equity"):
    for csv in series_files("finverse_lgfull_equity", folder):
        d, v = load_series(csv)
        o = origins_for("finverse_lgfull_equity", freq, d, len(v), WINDOW[freq], v)
        if o and not done(result_path("finverse_lgfull_equity", "exaone", folder.name, csv.stem), o):
            missing += 1
print("equity series without complete EXAONE forecasts:", missing)
raise SystemExit(missing > 0)
PY
./lg_eval_all.sh finverse_lgfull_equity exaone superlinear
$PY - <<'PY'
import numpy as np
from swap_rank import records
whole = records(__import__("pathlib").Path("lg_preds/finverse_lgfull/superlinear/result/result.json"))
alone = records(__import__("pathlib").Path("lg_preds/finverse_lgfull_equity/superlinear/result/result.json"))
same = [c for c in alone if c in whole and alone[c][0] is not None and whole[c][0] is not None]
gap = max(abs(alone[c][0] - whole[c][0]) for c in same)
print(f"per-panel scoring check: {len(same)} equity cells, largest difference {gap:.2e}")
PY
$PY rank_lgfull.py | tee logs/rank_lgfull.txt
