"""Stage 5: direct tests of claims that the Stage 3 forecasts do not cover. Run: cd scripts; python claim_tests.py  (~10 min, GPU)
B1 latency/memory vs context length L and batch size; B2 latency vs horizon H (up to 2048); C6 context > 512 truncation;
D1 quantile crossing in ALL saved forecasts; C1 contiguous-gap robustness (real series with spans blanked to NaN; vs forward-fill
and vs TiRex); C4 error/coverage by trailing-volatility tercile (no ablation possible). Outputs: outputs/claim_tests_*.csv
All inputs are real Stage 2 data; the only manipulation is the explicit blanking in C1."""
import time

import numpy as np
import pandas as pd
import torch

from common import *  # noqa
from exaone_forecast.finance import from_pretrained

rng = np.random.default_rng(0)
fc = from_pretrained(device="cuda:0")
dev = "cuda"

# real contexts: 256 random full-history windows of length 512 (S&P stocks, ETFs, crypto)
pool = []
for ds in ["sp500_stocks", "broad_etf", "sector_etf", "crypto", "country_etf"]:
    w = load_panel(ds).to_numpy(np.float32)
    for _ in range(80):
        j, o = rng.integers(0, w.shape[1]), rng.integers(512, w.shape[0])
        c = w[o - 512:o, j]
        if np.isfinite(c).all():
            pool.append(c)
POOL = np.stack(pool)


def timeit(f, rep=5):
    f()
    ts = []
    for _ in range(rep):
        torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def mem(f):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); f()
    return torch.cuda.max_memory_allocated() / 2**20


def efficiency():
    rows = []
    n = min(64, len(POOL))
    for L in [64, 128, 192, 256, 320, 384, 448, 512]:
        f = lambda: fc.predict(POOL[:n, -L:], horizon=64, batch_size=64)
        rows.append(dict(test="B1_context", x=L, seconds=timeit(f), peak_mb=mem(f), note=f"batch {n}, H=64"))
    for b in [1, 4, 16, 64, len(POOL)]:
        f = lambda: fc.predict(POOL[:b, -365:], horizon=64, batch_size=b)
        rows.append(dict(test="B1_batch", x=b, seconds=timeit(f), peak_mb=mem(f), note="L=365, H=64, batch=all"))
    for H in [16, 64, 256, 512, 1024, 2048]:
        f = lambda: fc.predict(POOL[:16, -365:], horizon=H, batch_size=16)
        rows.append(dict(test="B2_horizon", x=H, seconds=timeit(f), peak_mb=mem(f), note="16 series, L=365"))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "claim_tests_efficiency.csv", index=False)
    for t, g in d.groupby("test"):
        x, y = np.log(g.x.astype(float)), np.log(g.seconds)
        slope = np.polyfit(x, y, 1)[0]
        lin = np.corrcoef(g.x, g.seconds)[0, 1] ** 2
        print(f"{t}: log-log slope of time vs x = {slope:.2f}; linear R2 = {lin:.3f}")
    print(d.round(3).to_string())
    # C6
    a = fc.predict(POOL[0], horizon=20)
    long = np.concatenate([POOL[1, :88] * 7, POOL[0]])            # 600 values: first 88 differ wildly
    b = fc.predict(long, horizon=20)
    print("C6 max |diff| when 88 extra older values are prepended:", float(np.abs(a - b).max()), "(0 = truncated to last 512)")


def crossing():
    rows = []
    for ds in DATASETS:
        d = pd.read_parquet(OUT / f"forecasts_{ds}.parquet")
        Q = d[[f"q{int(round(q*100)):02d}" for q in QLEVELS]].to_numpy()
        bad = (np.diff(Q, axis=1) < 0)
        rows.append(dict(dataset=ds, n=len(d), rows_with_crossing=int(bad.any(1).sum()), min_gap=float(np.diff(Q, axis=1).min()),
                         nan_rows=int(np.isnan(Q).any(1).sum())))
    s = pd.read_parquet(OUT / "showcase_full.parquet")
    Q = s[[f"q{int(round(q*100)):02d}" for q in QLEVELS]].to_numpy()
    rows.append(dict(dataset="showcase_full", n=len(s), rows_with_crossing=int((np.diff(Q, axis=1) < 0).any(1).sum()),
                     min_gap=float(np.diff(Q, axis=1).min()), nan_rows=int(np.isnan(Q).any(1).sum())))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "claim_tests_crossing.csv", index=False)
    print("D1: output shape (n,21,H) verified in run_inference; crossings:", d.rows_with_crossing.sum(), "of", d.n.sum(), "rows")


def gaps():
    from tirex import load_model
    tx = load_model("NX-AI/TiRex", device="cuda", backend="torch")
    # windows with a fully observed 365 context and a realized target, 400 random from the Stage 3 forecast files
    items = []
    for ds in DATASETS:
        w = load_panel(ds)
        X = w.to_numpy(np.float32); pos = {d: i for i, d in enumerate(w.index)}; col = {c: i for i, c in enumerate(w.columns)}
        f = pd.read_parquet(OUT / f"forecasts_{ds}.parquet", columns=["series", "origin", "h", "y_true", "x_origin"])
        f = f[(f.h == 20)].dropna(subset=["y_true"]).sample(60, random_state=0)
        for r in f.itertuples():
            o, j = pos[r.origin], col[r.series]
            c = X[o - CONTEXT + 1:o + 1, j]
            if np.isfinite(c).all():
                items.append((ds, c, r.y_true))
    ctx = np.stack([c for _, c, _ in items]); y = np.array([t for _, _, t in items]); last = ctx[:, -1]
    print("gap test windows:", len(items))
    H = 20
    res = []
    base = {}
    for L in [0, 5, 20, 60, 120, 240]:
        c = ctx.copy()
        for i in range(len(c)):
            if L:
                s = rng.integers(0, CONTEXT - 1 - L)          # last value always observed
                c[i, s:s + L] = np.nan
        ff = pd.DataFrame(c.T).ffill().bfill().to_numpy().T.astype(np.float32)
        out = {"exaone_nan": fc.predict(c, horizon=H)[:, 10, -1], "exaone_ffill": fc.predict(ff, horizon=H)[:, 10, -1]}
        out["tirex_nan"] = np.concatenate([tx.forecast(c[i:i + 64], prediction_length=H)[0][:, -1, 4].float().cpu().numpy() for i in range(0, len(c), 64)])
        for k, p in out.items():
            if L == 0:
                base[k] = p
            err = np.abs(p / last - y / last)
            res.append(dict(span=L, model=k, mae_return=err.mean(), mean_abs_shift_vs_full=np.abs(p - base[k]).mean(),
                            rel_shift=np.mean(np.abs(p - base[k]) / last), n=len(p)))
    d = pd.DataFrame(res)
    d.to_csv(OUT / "claim_tests_gaps.csv", index=False)
    print(d.pivot(index="span", columns="model", values=["mae_return", "rel_shift"]).round(4).to_string())


def vol_strata():
    from evaluate_baselines import load
    df = load().dropna(subset=["y_true", "x_base"])
    # trailing 60-row return std at the origin, from the processed panel
    vol = {}
    for ds in DATASETS:
        w = load_panel(ds)
        r = np.log(w).diff().rolling(60, min_periods=40).std()
        vol[ds] = r
    df["vol"] = [vol[d].at[o, s] for d, o, s in zip(df.dataset, df.origin, df.series)]
    df = df.dropna(subset=["vol"])
    df["terc"] = df.groupby(["dataset", "h"]).vol.transform(lambda v: pd.qcut(v, 3, labels=["low", "mid", "high"]))
    rows = []
    for (h, t), g in df[df.h.isin([20, 65])].groupby(["h", "terc"], observed=True):
        a = g.y_true / g.x_origin - 1
        for m in ["exaone", "tirex", "chronos"]:
            p = g[f"{m}_q50"] / g.x_origin - 1
            rows.append(dict(h=h, vol_tercile=t, model=m, n=len(g), mae=(p - a).abs().mean(), relmae=(p - a).abs().mean() / a.abs().mean(),
                             cov80=((g.y_true >= g[f"{m}_q10"]) & (g.y_true <= g[f"{m}_q90"])).mean()))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "claim_tests_vol.csv", index=False)
    print(d.pivot_table(index=["h", "vol_tercile"], columns="model", values=["relmae", "cov80"]).round(3).to_string())


if __name__ == "__main__":
    efficiency()
    crossing()
    vol_strata()
    gaps()
