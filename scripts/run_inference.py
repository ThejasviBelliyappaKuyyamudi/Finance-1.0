"""Stage 3: EXAONE Finance zero-shot inference on the processed real data.
Run: python scripts/run_inference.py            (all datasets, ~15-25 min on GTX 1650)
     python scripts/run_inference.py broad_etf  (one dataset)
Outputs: outputs/forecasts_<dataset>.parquet (all 21 quantiles at h in HORIZONS), outputs/showcase_full.parquet
(full 1..260 trajectories for a few series). Context = last 365 rows ending at the origin; target rows are strictly later.
"""
import sys
import time

import numpy as np
import pandas as pd
import torch

from common import *  # noqa
from exaone_forecast.finance import from_pretrained


def windows(w):
    X = w.to_numpy(np.float32)
    orig = origin_rows(w.index)
    items = []
    for o in orig:
        if o < CONTEXT - 1 or o + min(HORIZONS) > len(w) - 1:
            continue
        ctx = X[o - CONTEXT + 1:o + 1]                       # (365, S), ends at origin row o
        ok = np.isfinite(ctx).mean(0) >= MIN_OBS_FRAC
        ok &= np.isfinite(ctx[-1])                           # last value observed
        for j in np.flatnonzero(ok):
            items.append((j, o))
    return X, items


def main(names):
    fc = from_pretrained(device="cuda:0")
    assert [round(q, 2) for q in fc.quantiles] == QLEVELS
    for name in names:
        t0 = time.time()
        w = load_panel(name)
        X, items = windows(w)
        ctxs = np.stack([X[o - CONTEXT + 1:o + 1, j] for j, o in items])
        preds = []
        for i in range(0, len(ctxs), 1024):
            p = fc.predict(ctxs[i:i + 1024], horizon=max(HORIZONS), batch_size=128)   # (n, 21, 260)
            preds.append(p[:, :, [h - 1 for h in HORIZONS]].astype(np.float32))

        P = np.concatenate(preds)                                              # (N, 21, nH)
        rows = []
        cols = list(w.columns)
        series = np.array([cols[j] for j, _ in items])
        odate = w.index[[o for _, o in items]]
        for k, h in enumerate(HORIZONS):
            tgt = np.array([X[o + h, j] if o + h < len(w) else np.nan for j, o in items], dtype=np.float32)
            base = np.array([X[o - h, j] for j, o in items], dtype=np.float32)
            last = np.array([X[o, j] for j, o in items], dtype=np.float32)
            df = pd.DataFrame(P[:, :, k], columns=[f"q{int(round(q * 100)):02d}" for q in QLEVELS])
            df.insert(0, "h", h)
            df.insert(0, "origin", odate)
            df.insert(0, "series", series)
            df["x_origin"], df["x_base"], df["y_true"] = last, base, tgt     # base = x(t-h); y_true NaN if beyond data/missing
            df["target_date"] = [w.index[o + h] if o + h < len(w) else pd.NaT for _, o in items]
            rows.append(df)
        out = pd.concat(rows, ignore_index=True)
        out.insert(0, "dataset", name)
        out.to_parquet(OUT / f"forecasts_{name}.parquet")
        print(f"{name}: {len(items)} windows, {out.series.nunique()} series, {len(out)} rows, {time.time() - t0:.0f}s", flush=True)
        torch.cuda.empty_cache()


def showcase():
    fc = from_pretrained(device="cuda:0")
    rows = []
    for name, s in SHOWCASE:
        w = load_panel(name)
        if s not in w.columns:
            print("showcase missing", name, s)
            continue
        X = w[s].to_numpy(np.float32)
        for o in origin_rows(w.index):
            if o < CONTEXT - 1 or o + max(HORIZONS) > len(w) - 1:
                continue
            ctx = X[o - CONTEXT + 1:o + 1]
            if np.isfinite(ctx).mean() < MIN_OBS_FRAC or not np.isfinite(ctx[-1]):
                continue
            q = fc.predict(ctx, horizon=max(HORIZONS))                           # (21, 260)
            d = pd.DataFrame(q.T, columns=[f"q{int(round(v * 100)):02d}" for v in QLEVELS])
            d.insert(0, "step", np.arange(1, max(HORIZONS) + 1))
            d.insert(0, "date", w.index[o + 1:o + 1 + max(HORIZONS)])
            d["y_true"] = X[o + 1:o + 1 + max(HORIZONS)]
            d.insert(0, "origin", w.index[o])
            d.insert(0, "series", s)
            d.insert(0, "dataset", name)
            rows.append(d)
    pd.concat(rows, ignore_index=True).to_parquet(OUT / "showcase_full.parquet")
    print("showcase rows", sum(len(r) for r in rows))


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["showcase"]:
        showcase()
    else:
        main(args or DATASETS)
