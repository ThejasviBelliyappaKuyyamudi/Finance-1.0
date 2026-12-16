"""Stage 5: block-bootstrap 95% CIs. Run: cd scripts; python bootstrap_ci.py  (needs outputs from Stage 3; ~2-5 min, CPU)
Resampling unit = calendar month of the origin (all datasets/series/horizon rows of a month move together, so cross-sectional
correlation is kept); circular blocks of ceil(h/21) consecutive months (windows of h rows overlap for h > 21). B=2000, seed 0.
Outputs: outputs/bootstrap_ci.csv (scope, variant, h, metric, model, est, lo, hi) and outputs/bootstrap_tier3.csv.
  scope 'common' = the identical-window subset used for baselines (EXAONE/TiRex/Chronos);  'full' = all EXAONE windows.
  Per-dataset statistics are averaged over datasets with equal weight (same convention as the Stage 3 tables).
  Metrics: relmae (MAE/MAE of persistence; <1 beats persistence), hr, ic (mean over origins of cross-sectional Spearman, >=10 series),
  cov{lo}_{hi} (central interval coverage), wql. variant forward: change base x(t); paper: base x(t-h) (includes h known rows).
  'persist' = persistence q50 = x(t): in the paper variant it IS the momentum signal.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import *  # noqa
from evaluate import load as load_full, QC as QC21
from evaluate_baselines import load as load_common

B = 2000
rng = np.random.default_rng(0)


def cells(df, models, levels):
    """One record per (dataset, h, month) holding additive sums."""
    df = df.dropna(subset=["y_true", "x_base"]).copy()
    df["mon"] = df.origin.dt.to_period("M")
    recs = []
    for (ds, h, mon), g in df.groupby(["dataset", "h", "mon"]):
        r = dict(dataset=ds, h=h, mon=mon, n=len(g), absy=np.abs(g.y_true).sum())
        y = g.y_true.to_numpy()
        for v, b in [("forward", g.x_origin), ("paper", g.x_base)]:
            a = (g.y_true / b - 1).to_numpy()
            nv = (g.x_origin / b - 1).to_numpy()
            r[f"{v}_an"] = np.abs(nv - a).sum()
            for m in models + ["persist"]:
                if m == "persist" and v == "forward":
                    continue
                p = (g.x_origin if m == "persist" else g[f"{m}_q50"]) / b - 1
                p = p.to_numpy()
                r[f"{v}_ae_{m}"] = np.abs(p - a).sum()
                r[f"{v}_hit_{m}"] = (np.sign(p) == np.sign(a)).sum()
                if len(g) >= 10 and np.unique(p).size > 1:
                    r[f"{v}_icsum_{m}"], r[f"{v}_iccnt_{m}"] = spearmanr(p, a)[0], 1
        for m in models:
            pin = 0.0
            for q in levels[m]:
                f = g[f"{m}_q{int(round(q*100)):02d}"].to_numpy()
                pin += np.maximum(q * (y - f), (q - 1) * (y - f)).sum()
            r[f"pin_{m}"] = pin / len(levels[m])
            for lo, hi in [(0.25, 0.75), (0.10, 0.90), (0.05, 0.95), (0.01, 0.99)]:
                if lo in levels[m] and hi in levels[m]:
                    l, u = (g[f"{m}_q{int(round(k*100)):02d}"].to_numpy() for k in (lo, hi))
                    r[f"cov{int(lo*100)}_{int(hi*100)}_{m}"] = ((y >= l) & (y <= u)).sum()
        recs.append(r)
    return pd.DataFrame(recs).fillna(0.0)


def stats(T, models):
    """T: dict col -> per-dataset totals (array over datasets). Returns {(variant, metric, model): value}."""
    out = {}
    for m in models + ["persist"]:
        for v in ["forward", "paper"]:
            if m == "persist" and v == "forward":
                continue
            out[(v, "relmae", m)] = np.mean(T[f"{v}_ae_{m}"] / T[f"{v}_an"])
            out[(v, "hr", m)] = np.mean(T[f"{v}_hit_{m}"] / T["n"])
            cnt = T[f"{v}_iccnt_{m}"]
            ok = cnt > 0
            out[(v, "ic", m)] = np.mean(T[f"{v}_icsum_{m}"][ok] / cnt[ok]) if ok.any() else np.nan
    for m in models:
        out[("-", "wql", m)] = np.mean(T[f"pin_{m}"] / T["absy"])
        for k in T:
            if k.startswith("cov") and k.endswith("_" + m):
                out[("-", k[: -len(m) - 1], m)] = np.mean(T[k] / T["n"])
    return out


def run(df, models, levels, scope):
    C = cells(df, models, levels)
    rows = []
    for h, Ch in C.groupby("h"):
        dsets = sorted(Ch.dataset.unique())
        mons = sorted(Ch.mon.unique())
        cols = [c for c in Ch.columns if c not in ("dataset", "h", "mon")]
        A = np.zeros((len(dsets), len(mons), len(cols)))
        di = {d: i for i, d in enumerate(dsets)}
        mi = {m: i for i, m in enumerate(mons)}
        for r in Ch.itertuples(index=False):
            A[di[r.dataset], mi[r.mon]] = [getattr(r, c) for c in cols]
        n = len(mons)
        blk = max(1, int(np.ceil(h / 21)))

        def S(counts):
            T = np.einsum("m,dmc->dc", counts, A)
            return stats({c: T[:, j] for j, c in enumerate(cols)}, models)

        est = S(np.ones(n))
        reps = {k: [] for k in est}
        dif = {}
        for _ in range(B):
            starts = rng.integers(0, n, int(np.ceil(n / blk)))
            idx = ((starts[:, None] + np.arange(blk)) % n).ravel()[:n]
            s = S(np.bincount(idx, minlength=n).astype(float))
            for k, v in s.items():
                reps[k].append(v)
        ci = lambda x: np.nanpercentile(x, [2.5, 97.5])
        for k, v in est.items():
            lo, hi = ci(reps[k])
            rows.append(dict(scope=scope, variant=k[0], h=h, metric=k[1], model=k[2], est=v, lo=lo, hi=hi))
        if len(models) > 1:      # paired differences, same resamples
            for k in est:
                if k[2] == "exaone" and k[1] != "wql" or (k[2] == "exaone" and k[1] == "wql"):
                    for o in [m for m in models + ["persist"] if m != "exaone"]:
                        k2 = (k[0], k[1], o)
                        if k2 in est:
                            d = np.array(reps[k]) - np.array(reps[k2])
                            lo, hi = ci(d)
                            rows.append(dict(scope=scope, variant=k[0], h=h, metric=k[1], model=f"exaone-{o}",
                                             est=est[k] - est[k2], lo=lo, hi=hi))
        elif "exaone" in models:
            for k in est:
                if k[2] == "exaone" and k[1] in ("hr", "ic", "relmae") and k[0] == "paper":
                    k2 = (k[0], k[1], "persist")
                    d = np.array(reps[k]) - np.array(reps[k2])
                    lo, hi = ci(d)
                    rows.append(dict(scope=scope, variant=k[0], h=h, metric=k[1], model="exaone-persist", est=est[k] - est[k2], lo=lo, hi=hi))
        print(scope, "h", h, "months", n, "block", blk, flush=True)
    return pd.DataFrame(rows)


def tier3_boot():
    df = load_full().dropna(subset=["y_true", "x_base"])
    rows = []
    for (ds, h), g in df.groupby(["dataset", "h"]):
        if ds == "fred_daily" or g.series.nunique() < 30:
            continue
        py = 365 if ds == "crypto" else 252
        per = {"exaone": {}, "momentum": {}, "equal_weight_all": {}}
        for o, k in g.groupby("origin"):
            if len(k) < 30:
                continue
            ret = (k.y_true / k.x_origin - 1).to_numpy()
            n = max(10, int(np.ceil(0.1 * len(k))))
            mon = o.to_period("M")
            for name, sig in [("exaone", (k.q50 / k.x_base).to_numpy()), ("momentum", (k.x_origin / k.x_base).to_numpy())]:
                per[name][mon] = ret[np.argsort(-sig)[:n]].mean()
            per["equal_weight_all"][mon] = ret.mean()
        mons = sorted(per["exaone"])
        R = {k: np.array([v[m] for m in mons]) for k, v in per.items()}
        n_ = len(mons)
        blk = max(1, int(np.ceil(h / 21)))

        def sh(r, c):
            w = c / c.sum()
            mu = (w * r).sum()
            sd = np.sqrt((w * (r - mu) ** 2).sum() * c.sum() / (c.sum() - 1))
            return mu / sd * np.sqrt(py / h)

        e = {k: sh(R[k], np.ones(n_)) for k in R}
        rep = {k: [] for k in R}
        for _ in range(B):
            starts = rng.integers(0, n_, int(np.ceil(n_ / blk)))
            idx = ((starts[:, None] + np.arange(blk)) % n_).ravel()[:n_]
            c = np.bincount(idx, minlength=n_).astype(float)
            for k in R:
                rep[k].append(sh(R[k], c))
        for a, b in [("exaone", "momentum"), ("exaone", "equal_weight_all")]:
            d = np.array(rep[a]) - np.array(rep[b])
            lo, hi = np.percentile(d, [2.5, 97.5])
            rows.append(dict(dataset=ds, h=h, n_periods=n_, sharpe_exaone=e["exaone"], sharpe_other=e[b], other=b,
                             diff=e[a] - e[b], lo=lo, hi=hi))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "bootstrap_tier3.csv", index=False)
    return out


if __name__ == "__main__":
    lv9 = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    common = load_common()
    r1 = run(common, ["exaone", "tirex", "chronos"], {"exaone": lv9, "tirex": lv9, "chronos": lv9}, "common")
    full = load_full().rename(columns={c: f"exaone_{c}" for c in QC21})
    r2 = run(full, ["exaone"], {"exaone": QLEVELS}, "full")
    pd.concat([r1, r2]).to_csv(OUT / "bootstrap_ci.csv", index=False)
    t3 = tier3_boot()
    print("done; tier3 rows", len(t3))
