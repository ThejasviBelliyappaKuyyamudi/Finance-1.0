"""Stage 3: metrics from outputs/forecasts_*.parquet. Run: python scripts/evaluate.py
FinVerse-style (as far as the paper states it; differences listed in NOTES.md):
  change period p = horizon h;  dact = y/x(t-h)-1;  dpred = q50/x(t-h)-1;  naive = persistence yhat = x(t) (dnaive = x(t)/x(t-h)-1)
  T1: RelMAE = MAE(dpred,dact)/MAE(dnaive,dact) (<1 beats persistence); HR = P(sign dpred == sign dact)
  T2: IC = mean over origins of Spearman(dpred, dact) across the series of a dataset (>=10 series)
  T3: top-10% (min 10 assets) equal-weight long-only by dpred, hold h rows; datasets with >=30 series, no fred
Also calibration (hit rate of each quantile level) and weighted quantile loss.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import *  # noqa

QC = [f"q{int(round(q * 100)):02d}" for q in QLEVELS]
PERYR = {"crypto": 365}


def load():
    return pd.concat([pd.read_parquet(OUT / f"forecasts_{n}.parquet") for n in DATASETS], ignore_index=True)


def tier12(df, variant="paper"):
    """variant 'paper': base=x(t-h) (Eq. 11, p=h; the change contains h known past rows).
    variant 'forward': base=x(t) (pure future return; naive = zero change)."""
    r1, r2 = [], []
    for (ds, h), g in df.groupby(["dataset", "h"]):
        b = g.x_base if variant == "paper" else g.x_origin
        a = g.y_true / b - 1
        p = g.q50 / b - 1
        n = g.x_origin / b - 1
        r1.append(dict(variant=variant, dataset=ds, h=h, n=len(g), relmae=(p - a).abs().mean() / (n - a).abs().mean(),
                       hr=(np.sign(p) == np.sign(a)).mean(), hr_momentum=(np.sign(n) == np.sign(a)).mean(),
                       frac_up=(a > 0).mean()))
        t = pd.DataFrame(dict(o=g.origin.values, p=p.values, n=n.values, a=a.values))
        ic_m, ic_n = [], []
        for _, k in t.groupby("o"):
            if len(k) >= 10:
                ic_m.append(spearmanr(k.p, k.a)[0])
                ic_n.append(spearmanr(k.n, k.a)[0])
        if ic_m:
            m = np.array(ic_m)
            r2.append(dict(variant=variant, dataset=ds, h=h, n_origins=len(m), ic=m.mean(), ic_se=m.std(ddof=1) / np.sqrt(len(m)),
                           ic_momentum=np.nanmean(ic_n)))
    return pd.DataFrame(r1), pd.DataFrame(r2)


def stats(r, h, py):
    r = np.asarray(r)
    gm = np.exp(np.mean(np.log1p(r)) * py / h) - 1
    vol = r.std(ddof=1) * np.sqrt(py / h)
    sharpe = r.mean() / r.std(ddof=1) * np.sqrt(py / h)
    chain = [1.0]
    step = max(1, int(np.ceil(h / 21)))             # origins ~21 rows apart: keep non-overlapping ones for the drawdown path
    for x in r[::step]:
        chain.append(chain[-1] * (1 + x))
    c = np.array(chain)
    return dict(ann_return=gm, ann_vol=vol, sharpe=sharpe, mdd=(c / np.maximum.accumulate(c) - 1).min())


def tier3(df):
    rows = []
    for (ds, h), g in df.groupby(["dataset", "h"]):
        if ds == "fred_daily" or g.series.nunique() < 30:
            continue
        g = g.dropna(subset=["y_true", "x_base"])
        sel = {"exaone": [], "momentum": [], "equal_weight_all": []}
        for _, k in g.groupby("origin"):
            if len(k) < 30:
                continue
            ret = (k.y_true / k.x_origin - 1).to_numpy()
            n = max(10, int(np.ceil(0.1 * len(k))))
            for name, sig in [("exaone", (k.q50 / k.x_base).to_numpy()), ("momentum", (k.x_origin / k.x_base).to_numpy())]:
                sel[name].append(ret[np.argsort(-sig)[:n]].mean())
            sel["equal_weight_all"].append(ret.mean())
        for name, r in sel.items():
            if len(r) > 2:
                rows.append(dict(dataset=ds, h=h, strategy=name, n_periods=len(r), **stats(r, h, PERYR.get(ds, 252))))
    return pd.DataFrame(rows)


def calib(df):
    d = df.dropna(subset=["y_true"])
    rows = []
    for (ds, h), g in d.groupby(["dataset", "h"]):
        y = g.y_true.to_numpy()
        row = dict(dataset=ds, h=h, n=len(g))
        wql = 0.0
        for q, c in zip(QLEVELS, QC):
            f = g[c].to_numpy()
            row[c] = (y <= f).mean()
            wql += np.mean(np.maximum(q * (y - f), (q - 1) * (y - f)))
        row["wql"] = wql / len(QLEVELS) / np.mean(np.abs(y))
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = load()
    print("rows", len(df), "with target", int(df.y_true.notna().sum()))
    df = df.dropna(subset=["y_true", "x_base"])
    t1, t2 = tier12(df)
    f1, f2 = tier12(df, "forward")
    t1, t2 = pd.concat([t1, f1]), pd.concat([t2, f2])
    t3, cal = tier3(df), calib(df)
    t1.to_csv(OUT / "metrics_tier1.csv", index=False)
    t2.to_csv(OUT / "metrics_tier2_ic.csv", index=False)
    t3.to_csv(OUT / "metrics_tier3_portfolio.csv", index=False)
    cal.to_csv(OUT / "metrics_calibration.csv", index=False)
    pd.set_option("display.width", 200)
    print(t1.groupby(["variant", "h"])[["relmae", "hr", "hr_momentum", "frac_up"]].mean().round(3))
    print(t2.groupby(["variant", "h"])[["ic", "ic_momentum"]].mean().round(3))
    print(t1[t1.variant == "forward"].groupby("dataset")[["relmae", "hr", "frac_up"]].mean().round(3))
    print(t2[t2.variant == "forward"].groupby("dataset")[["ic", "ic_se"]].mean().round(3))
