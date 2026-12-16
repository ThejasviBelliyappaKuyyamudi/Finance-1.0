"""Sensitivity (declared before looking at the result): EXAONE with context 260 (LG report Table 5 daily L) vs 365 (my default,
FinVerse daily) on the SAME subset windows as the baselines. Writes outputs/sensitivity_context260.parquet."""
import numpy as np
import pandas as pd
from common import *  # noqa
from run_baselines import subset_windows
from exaone_forecast.finance import from_pretrained

fc = from_pretrained(device="cuda:0")
rows = []
for ds in DATASETS:
    w = load_panel(ds); pos = {d: i for i, d in enumerate(w.index)}; col = {c: i for i, c in enumerate(w.columns)}
    X = w.to_numpy(np.float32); win = subset_windows(ds)
    ctx = np.stack([X[pos[o] - CONTEXT + 1:pos[o] + 1, col[s]] for s, o in zip(win.series, win.origin)])[:, -260:]
    P = np.concatenate([fc.predict(ctx[i:i + 1024], horizon=max(HORIZONS), batch_size=128)[:, :, [h - 1 for h in HORIZONS]] for i in range(0, len(ctx), 1024)])
    for k, h in enumerate(HORIZONS):
        d = pd.DataFrame(P[:, :, k], columns=[f"q{int(round(q * 100)):02d}" for q in QLEVELS])
        d.insert(0, "h", h); d.insert(0, "origin", win.origin.values); d.insert(0, "series", win.series.values); d.insert(0, "dataset", ds)
        rows.append(d)
    print(ds, len(win), flush=True)
pd.concat(rows).to_parquet(OUT / "sensitivity_context260.parquet")
