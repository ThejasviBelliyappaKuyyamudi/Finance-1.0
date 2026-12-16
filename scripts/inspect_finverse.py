"""Profile the Finverse-Data test split, cell by cell (read-only; nothing is modified).

A cell = one arrow file (scope/category/detail-frequency). For each cell we report
how many series, history length, NaN share, flat-run share, non-positive share,
max one-step jump, and the value scale. Output: outputs/finverse_profile.csv
"""
import glob, os, sys
import numpy as np, pandas as pd
import pyarrow.ipc as ipc

ROOT = "data/finverse/test_data/arrow"


def load(path):
    try:
        return ipc.open_file(path).read_all()
    except Exception:
        return ipc.open_stream(path).read_all()


def series_stats(x):
    x = np.asarray(x, dtype=float)
    ok = ~np.isnan(x)
    v = x[ok]
    if len(v) < 3:
        return None
    d = np.diff(v)
    flat = float(np.mean(d == 0))
    with np.errstate(all="ignore"):
        r = v[1:] / v[:-1] - 1
        r = r[np.isfinite(r)]
    maxjump = float(np.max(np.abs(r))) if len(r) else np.nan
    # longest flat run among observed values
    run = best = 0
    for dd in d:
        run = run + 1 if dd == 0 else 0
        best = max(best, run)
    # NaN gaps: longest consecutive NaN block
    nanrun = bestnan = 0
    for k in np.isnan(x):
        nanrun = nanrun + 1 if k else 0
        bestnan = max(bestnan, nanrun)
    return dict(n=len(x), nan=1 - ok.mean(), flat=flat, longest_flat=best,
                longest_nan=bestnan, nonpos=float(np.mean(v <= 0)),
                maxjump=maxjump, first=v[0], last=v[-1], med=float(np.median(v)),
                mn=float(v.min()), mx=float(v.max()),
                nuniq=len(np.unique(v)))


def main():
    rows = []
    for p in sorted(glob.glob(f"{ROOT}/**/*.arrow", recursive=True)):
        cell = os.path.relpath(p, ROOT).replace(".arrow", "")
        t = load(p)
        tg = t.column("target").to_pylist()
        st = []
        for x in tg:
            s = series_stats(x)
            if s:
                st.append(s)
        if not st:
            continue
        df = pd.DataFrame(st)
        rows.append(dict(
            cell=cell, n_series=len(df), len_med=df.n.median(), len_min=df.n.min(),
            nan_mean=df.nan.mean(), nan_p95=df.nan.quantile(.95),
            flat_mean=df.flat.mean(), flat_p95=df.flat.quantile(.95),
            longest_flat_max=df.longest_flat.max(),
            longest_nan_max=df.longest_nan.max(),
            nonpos_share=(df.nonpos > 0).mean(),
            maxjump_med=df.maxjump.median(), maxjump_p99=df.maxjump.quantile(.99),
            maxjump_max=df.maxjump.max(),
            med_p05=df.med.quantile(.05), med_p50=df.med.median(), med_p95=df.med.quantile(.95),
            const_series=(df.nuniq <= 2).sum(),
        ))
        print(cell, len(df), flush=True)
    out = pd.DataFrame(rows)
    os.makedirs("outputs", exist_ok=True)
    out.to_csv("outputs/finverse_profile.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
