"""SAMPLE synthetic generator (spike, not production). Output goes to outputs/synth/, never data/.

Base series with known structure -> optional labeled defects (context only) -> per-model input adapters.
Truth is always the CLEAN future, so defects can only hurt the context, as in the real data.

The cal_<dataset> scenarios take daily volatility and cross-series correlation from data/processed/
(full history, price-like datasets only). Only those two statistics are used, never real values.

    python scripts/synth_sample.py --n 200 --out outputs/synth/sample
"""
import argparse, os, json
from functools import lru_cache, partial
from pathlib import Path
import numpy as np, pandas as pd

L, H = 260, 260            # business-daily geometry used in the benchmark
CALENDAR = pd.bdate_range("2023-01-02", periods=L + H)


# ---------------------------------------------------------------- base generators
def regime_sv(rng, n, T, ann_vol=0.30, kurt_df=4.0):
    """Two-regime stochastic vol, Student-t shocks, small drift. Price levels (positive)."""
    out, lab = [], []
    for _ in range(n):
        base = ann_vol * rng.lognormal(0, 0.35) / np.sqrt(252)
        p = np.array([[0.985, 0.015], [0.04, 0.96]])           # calm / stressed
        s = np.zeros(T, int)
        for t in range(1, T):
            s[t] = rng.random() > p[s[t - 1], 0]
        vol = base * np.where(s == 1, 2.5, 1.0)
        z = rng.standard_t(kurt_df, T) / np.sqrt(kurt_df / (kurt_df - 2))
        mu = rng.normal(0.05, 0.15) / 252
        r = mu - 0.5 * vol ** 2 + vol * z
        out.append(rng.lognormal(3.0, 0.9) * np.exp(np.cumsum(r)))
        lab.append(dict(kind="regime_sv", daily_vol=float(base), drift=float(mu), stressed_share=float(s.mean())))
    return np.array(out), lab


def trend_seasonal(rng, n, T, noise=0.01):
    """Log-linear trend + 65-day seasonal cycle + small noise: structure a model should recover."""
    t = np.arange(T)
    out, lab = [], []
    for _ in range(n):
        slope = rng.normal(0.0005, 0.0004)
        amp = rng.uniform(0.03, 0.08)
        ph = rng.uniform(0, 2 * np.pi)
        lvl = np.log(rng.lognormal(3.0, 0.7)) + slope * t + amp * np.sin(2 * np.pi * t / 65 + ph)
        lvl += np.cumsum(rng.normal(0, noise, T)) * 0.3
        out.append(np.exp(lvl))
        lab.append(dict(kind="trend_seasonal", slope=float(slope), amp=float(amp), period=65))
    return np.array(out), lab


def random_walk(rng, n, T, daily_vol=0.015):
    """No signal. Best forecast = last value; any 'skill' here is spurious."""
    out, lab = [], []
    for _ in range(n):
        v = daily_vol * rng.lognormal(0, 0.3)
        out.append(rng.lognormal(3.0, 0.9) * np.exp(np.cumsum(rng.normal(0, v, T))))
        lab.append(dict(kind="random_walk", daily_vol=float(v)))
    return np.array(out), lab


# ---------------------------------------------------------------- calibrated to real data
DATA = Path(__file__).resolve().parents[1] / "data" / "processed"
# fred_daily is left out: rates and spreads can be zero or negative, so a price model does not fit them.
CAL_DATASETS = ["sp500_stocks", "sector_etf", "country_etf", "broad_etf", "bond_etf", "commodity_etf",
                "commodity_futures", "indices", "fx", "crypto"]


@lru_cache(maxsize=None)
def calibration(dataset, min_obs=250):
    """(tickers, daily log-return std, correlation matrix) measured on one real dataset."""
    px = pd.read_parquet(DATA / f"{dataset}.parquet")
    rets = {}
    for c in px:
        x = px[c].dropna()
        r = np.log(x[x > 0]).diff().dropna()
        if len(r) >= min_obs and r.std() > 0:
            rets[c] = r
    R = pd.DataFrame(rets)
    C = R.corr(min_periods=min_obs).fillna(0.0).to_numpy(copy=True)
    np.fill_diagonal(C, 1.0)
    w, V = np.linalg.eigh(C)                    # pairwise correlations need not be positive definite
    C = (V * np.clip(w, 1e-6, None)) @ V.T
    d = np.sqrt(np.diag(C))
    return list(R.columns), R.std().to_numpy(), C / np.outer(d, d)


def calibrated(rng, n, T, dataset, kurt_df=4.0, panel=50):
    """regime_sv dynamics in correlated panels. Each panel takes distinct real tickers' volatility and
    correlation, and shares one calm/stressed state and one tail shock. Different panels are independent."""
    tickers, vol, C = calibration(dataset)
    p_up, p_down, stress = 0.015, 0.04, 2.5
    share = p_up / (p_up + p_down)
    rms = np.sqrt(1 - share + share * stress ** 2)      # so the long-run std equals the real one
    out, lab, k = [], [], 0
    while len(out) < n:
        idx = rng.choice(len(tickers), min(panel, len(tickers), n - len(out)), replace=False)
        s = np.zeros(T, int)
        s[0] = rng.random() < share
        for t in range(1, T):
            s[t] = rng.random() > (p_down if s[t - 1] else 1 - p_up)
        z = rng.standard_normal((T, len(idx))) @ np.linalg.cholesky(C[np.ix_(idx, idx)]).T
        z *= np.sqrt((kurt_df - 2) / rng.chisquare(kurt_df, T))[:, None]        # multivariate Student-t
        v = vol[idx] / rms * np.where(s == 1, stress, 1.0)[:, None]
        r = v * z - 0.5 * v ** 2
        for j, i in enumerate(idx):
            out.append(rng.lognormal(3.0, 0.9) * np.exp(np.cumsum(r[:, j])))
            lab.append(dict(kind=f"cal_{dataset}", ticker_profile=tickers[i], panel=k, daily_vol=float(vol[i])))
        k += 1
    return np.array(out), lab


BASES = dict(regime_sv=regime_sv, trend_seasonal=trend_seasonal, random_walk=random_walk)
BASES.update({f"cal_{d}": partial(calibrated, dataset=d) for d in CAL_DATASETS})


# ---------------------------------------------------------------- defects (context only)
def holiday_nans(x, rng, lab, rate=0.037):
    idx = rng.choice(L, int(rate * L), replace=False)
    x[idx] = np.nan
    lab.setdefault("defects", []).append(dict(name="holiday_nans", n=len(idx)))


def split_jumps(x, rng, lab, k=1):
    for _ in range(k):
        d = int(rng.integers(30, L - 30))
        f = float(rng.choice([2, 3, 4, 5, 10, 0.5, 0.25, 0.1]))
        x[d:] = x[d:] * f                                   # persistent, like an unadjusted split
        lab.setdefault("defects", []).append(dict(name="split_jump", day=d, factor=f))


def flat_runs(x, rng, lab, runs=3, maxlen=20):
    for _ in range(runs):
        d = int(rng.integers(0, L - maxlen)); m = int(rng.integers(5, maxlen + 1))
        x[d:d + m] = x[d]
        lab.setdefault("defects", []).append(dict(name="flat_run", day=d, length=m))


DEFECTS = dict(holiday_nans=holiday_nans, split_jumps=split_jumps, flat_runs=flat_runs)


def generate(kind, n, defects=(), seed=0):
    rng = np.random.default_rng(seed)
    full, labels = BASES[kind](rng, n, L + H)
    ctx, truth = full[:, :L].copy(), full[:, L:].copy()
    for i in range(n):
        for d in defects:
            DEFECTS[d](ctx[i], rng, labels[i])
        for dd in labels[i].get("defects", []):          # a split persists into the future: truth moves with it
            if dd["name"] == "split_jump":
                truth[i] *= dd["factor"]
        labels[i]["series_id"] = f"{kind}-{seed}-{i:05d}"
    return ctx, truth, labels


def add_duplicates(ctx, truth, labels, share=0.17, seed=0):
    """Exact duplicate series (17% of equity-close in the real test split)."""
    rng = np.random.default_rng(seed + 99)
    k = int(share * len(ctx))
    src = rng.choice(len(ctx), k, replace=True)
    ctx = np.vstack([ctx, ctx[src]]); truth = np.vstack([truth, truth[src]])
    labels = labels + [dict(labels[s], series_id=labels[s]["series_id"] + "-dup", defects=labels[s].get("defects", []) + [dict(name="duplicate_of", src=int(s))]) for s in src]
    return ctx, truth, labels


# ---------------------------------------------------------------- model adapters (rules from the benchmark)
def _interp(row):
    x = row.copy(); ok = ~np.isnan(x)
    if ok.sum() == 0:
        return np.zeros_like(x)
    x[~ok] = np.interp(np.where(~ok)[0], np.where(ok)[0], x[ok])
    return x


def _ffill(row):
    return pd.Series(row).ffill().bfill().to_numpy()


def adapt(model, ctx):
    ctx = np.asarray(ctx, float)
    if model in ("exaone", "chronos2"):                       # NaNs go in as-is
        return dict(context=ctx.astype(np.float32))
    if model == "ttm_r3":                                     # linear fill + mask; short history padded with first value
        mask = (~np.isnan(ctx)).astype(np.float32)
        return dict(context=np.vstack([_interp(r) for r in ctx]).astype(np.float32), mask=mask)
    if model == "superlinear":                                # point model, interpolated
        return dict(context=np.vstack([_interp(r) for r in ctx]).astype(np.float32))
    if model == "toto":                                       # ffill + mask, left-pad to multiple of 32
        mask = (~np.isnan(ctx)).astype(np.float32)
        f = np.vstack([_ffill(r) for r in ctx])
        pad = (-f.shape[1]) % 32
        f = np.pad(f, ((0, 0), (pad, 0)), mode="edge"); mask = np.pad(mask, ((0, 0), (pad, 0)))
        return dict(context=f.astype(np.float32), mask=mask)
    raise ValueError(model)


MODELS = ["exaone", "chronos2", "ttm_r3", "superlinear", "toto"]


# ---------------------------------------------------------------- export + CLI
def export(out, ctx, truth, labels):
    os.makedirs(out, exist_ok=True)
    ids = [l["series_id"] for l in labels]
    np.savez_compressed(f"{out}/truth.npz", truth=truth, series_id=ids)
    for m in MODELS:
        np.savez_compressed(f"{out}/input_{m}.npz", series_id=ids, **adapt(m, ctx))
    with open(f"{out}/labels.json", "w") as f:
        json.dump(labels, f, indent=1)
    with open(f"{out}/calendar.json", "w") as f:
        json.dump(dict(context=[str(d.date()) for d in CALENDAR[:L]], horizon=[str(d.date()) for d in CALENDAR[L:]]), f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", default="outputs/synth/sample")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    scen = {"clean_regime_sv": ("regime_sv", ()), "clean_trend_seasonal": ("trend_seasonal", ()),
            "clean_random_walk": ("random_walk", ()),
            "defect_holidays": ("regime_sv", ("holiday_nans",)),
            "defect_splits": ("regime_sv", ("split_jumps",)),
            "defect_flat": ("regime_sv", ("flat_runs",)),
            "defect_all": ("regime_sv", ("holiday_nans", "split_jumps", "flat_runs"))}
    scen.update({f"cal_{d}": (f"cal_{d}", ()) for d in CAL_DATASETS})
    for name, (kind, dfx) in scen.items():
        c, t, l = generate(kind, a.n, dfx, a.seed)      # same seed -> same base series across defect scenarios
        if name == "defect_all":
            c, t, l = add_duplicates(c, t, l, seed=a.seed)
        export(f"{a.out}/{name}", c, t, l)
        print(f"{name:24s} series={len(c)} nan_share={np.isnan(c).mean():.3f}")
