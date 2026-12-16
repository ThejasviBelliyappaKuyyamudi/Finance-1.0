"""Stage 3 (baselines): zero-shot Chronos-Bolt (base) and TiRex-1.1 on a SUBSET of the EXAONE windows.
Run: python run_baselines.py tirex|chronos        (resumable: skips datasets whose output exists)
Subset (because both are ~10-20x slower than EXAONE on this GTX 1650): every 2nd monthly origin; sp500_stocks: 50 random
series (seed 0). Contexts/horizons identical to run_inference.py. Outputs: outputs/baseline_<model>_<dataset>.parquet
with quantiles q10..q90 (both models only output these 9 levels) at h in HORIZONS.
"""
import sys
import time

import numpy as np
import pandas as pd
import torch

from common import *  # noqa

QB = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
QB_COLS = [f"q{int(q * 100):02d}" for q in QB]


def subset_windows(ds):
    f = pd.read_parquet(OUT / f"forecasts_{ds}.parquet", columns=["series", "origin"]).drop_duplicates()
    origins = np.sort(f.origin.unique())[::2]
    f = f[f.origin.isin(origins)]
    if ds == "sp500_stocks":
        keep = np.random.default_rng(0).choice(np.sort(f.series.unique()), 50, replace=False)
        f = f[f.series.isin(keep)]
    return f.sort_values(["origin", "series"]).reset_index(drop=True)


def main(model_name):
    if model_name == "tirex":
        from tirex import load_model
        m = load_model("NX-AI/TiRex", device="cuda", backend="torch")
        fc = lambda c: m.forecast(c, prediction_length=max(HORIZONS), batch_size=64)[0].float().cpu().numpy()
    else:
        from chronos import BaseChronosPipeline
        m = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-base", device_map="cuda", dtype=torch.float32)
        fc = lambda c: m.predict_quantiles(torch.tensor(c), prediction_length=max(HORIZONS), quantile_levels=QB)[0].float().cpu().numpy()
    for ds in DATASETS:
        out = OUT / f"baseline_{model_name}_{ds}.parquet"
        if out.exists():
            continue
        t0 = time.time()
        w = load_panel(ds)
        pos = {d: i for i, d in enumerate(w.index)}
        col = {c: i for i, c in enumerate(w.columns)}
        X = w.to_numpy(np.float32)
        win = subset_windows(ds)
        ctx = np.stack([X[pos[o] - CONTEXT + 1:pos[o] + 1, col[s]] for s, o in zip(win.series, win.origin)])
        P = []
        step = 256 if model_name == "tirex" else 32          # Chronos-Bolt holds the whole chunk on GPU (OOM at 256 on 4 GB)
        for i in range(0, len(ctx), step):
            P.append(fc(ctx[i:i + step])[:, [h - 1 for h in HORIZONS], :])        # (n, nH, 9)
        P = np.concatenate(P)
        rows = []
        for k, h in enumerate(HORIZONS):
            d = pd.DataFrame(P[:, k, :], columns=QB_COLS)
            d.insert(0, "h", h); d.insert(0, "origin", win.origin.values); d.insert(0, "series", win.series.values)
            rows.append(d)
        pd.concat(rows, ignore_index=True).to_parquet(out)
        print(f"{model_name} {ds}: {len(win)} windows {time.time() - t0:.0f}s", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1])
