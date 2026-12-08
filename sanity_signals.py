"""Score simple reference forecasts on the FinVerse equity cell with the same metric code.

    python sanity_signals.py [arm]

oracle:   the realised future path (IC must be 1, hit rate 1)
reversal: every future step equals the price 21 steps before the origin (one-month reversal)
momentum: the last 21-step change continued linearly
EXAONE / Chronos-2 forecasts from the cache are scored alongside on identical origins.
"""

from __future__ import annotations

import sys

import numpy as np

import common
from common import ARMS, WINDOW, load_series, origins_for, panels, result_path

sys.path.insert(0, str(common.FINVERSE))
import evaluate  # noqa: E402

arm = sys.argv[1] if len(sys.argv) > 1 else "finverse_eq_monthly"
detail, frequency, folder = panels(arm)[0]
metrics = common.cell_metrics(arm, detail, frequency)
steps = evaluate.STEPS[frequency]
H = common.HORIZON[frequency]
names = ["hr_pct1m_after1m", "hr_pct1q_after1q", "mase_pct0", "ic_pct1w_after1w", "ic_pct1m_after1m", "ic_pct1q_after1q"]
models = [m for m in ARMS[arm]["models"]]

series = {k: [] for k in ["oracle", "reversal", "momentum", "flat"] + models}
for csv in sorted(folder.glob("*.csv")):
    dates, y = load_series(csv)
    origins = origins_for(arm, frequency, dates, len(y), WINDOW[frequency], y)
    paths = {m: result_path(arm, m, folder.name, csv.stem) for m in models}
    if not origins or not all(p.exists() for p in paths.values()):
        continue
    o = np.asarray(origins)
    fut = np.full((len(o), H), np.nan)
    for i, t in enumerate(o):
        seg = y[t + 1:t + 1 + H]
        fut[i, :len(seg)] = seg
    past = np.where(o >= 21, y[np.maximum(o - 21, 0)], np.nan)
    last = y[o]
    step = np.arange(1, H + 1)[None, :]
    series["oracle"].append((dates, y, list(o), fut))
    series["reversal"].append((dates, y, list(o), np.repeat(past[:, None], H, 1)))
    series["momentum"].append((dates, y, list(o), last[:, None] + (last - past)[:, None] / 21 * step))
    series["flat"].append((dates, y, list(o), np.repeat(last[:, None], H, 1)))
    for m, p in paths.items():
        z = np.load(p)
        series[m].append((dates, y, [int(v) for v in z["origins"]], z["median"].astype(np.float64)))

pub = common.published_cells(detail, frequency)
print(f"{'signal':10}" + "".join(f"{n:>19}" for n in names))
for name, s in series.items():
    per = [evaluate.series_metrics(y, o, yh, steps, metrics) for _, y, o, yh in s]
    row = {n: np.nanmean([m[n] for m in per if m.get(n) is not None]) for n in names if not n.startswith("ic")}
    row.update(evaluate.panel_ic(s, steps, {n: metrics[n] for n in names if n.startswith("ic")}))
    print(f"{name:10}" + "".join(f"{row[n]:19.4f}" if row.get(n) is not None else f"{'-':>19}" for n in names))
print(f"{'LG EXAONE':10}" + "".join(f"{pub[n]:19.4f}" for n in names))
print("series", len(series["oracle"]))
