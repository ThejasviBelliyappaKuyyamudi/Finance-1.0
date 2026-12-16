"""Head-to-head on the SAME windows: EXAONE Finance vs Chronos-Bolt-base vs TiRex (+ persistence/momentum refs).
Run: python evaluate_baselines.py   -> outputs/compare_*.csv
Metrics: forward variant (base x(t)) and paper variant (base x(t-h)): HR, RelMAE vs persistence, IC (>=10 series/origin);
calibration on the 9 common levels 0.1..0.9 (hit rates, 80% interval coverage q10-q90), weighted quantile loss (WQL).
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import *  # noqa

MODELS = ["exaone", "tirex", "chronos"]
QB = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
QC = [f"q{int(q * 100):02d}" for q in QB]


def load():
    rows = []
    for ds in DATASETS:
        e = pd.read_parquet(OUT / f"forecasts_{ds}.parquet")
        base = None
        for m in ["tirex", "chronos"]:
            f = OUT / f"baseline_{m}_{ds}.parquet"
            if not f.exists():
                continue
            b = pd.read_parquet(f).rename(columns={c: f"{m}_{c}" for c in QC})
            base = b if base is None else base.merge(b, on=["series", "origin", "h"])
        if base is None:
            continue
        d = e.merge(base, on=["series", "origin", "h"]).dropna(subset=["y_true", "x_base"])
        d = d.rename(columns={c: f"exaone_{c}" for c in QC})
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def main():
    df = load()
    models = [m for m in MODELS if f"{m}_q50" in df.columns]
    print("windows x horizons:", len(df), "models:", models)
    res, ic, cal = [], [], []
    for variant in ["forward", "paper"]:
        for (ds, h), g in df.groupby(["dataset", "h"]):
            b = g.x_origin if variant == "forward" else g.x_base
            a = g.y_true / b - 1
            nv = g.x_origin / b - 1
            for m in models:
                p = g[f"{m}_q50"] / b - 1
                res.append(dict(variant=variant, dataset=ds, h=h, model=m, n=len(g), relmae=(p - a).abs().mean() / (nv - a).abs().mean(),
                                hr=(np.sign(p) == np.sign(a)).mean()))
                t = pd.DataFrame(dict(o=g.origin.values, p=p.values, a=a.values))
                v = [spearmanr(k.p, k.a)[0] for _, k in t.groupby("o") if len(k) >= 10 and k.p.nunique() > 1]
                if v:
                    ic.append(dict(variant=variant, dataset=ds, h=h, model=m, n_origins=len(v), ic=np.mean(v), ic_se=np.std(v, ddof=1) / np.sqrt(len(v))))
    for (ds, h), g in df.groupby(["dataset", "h"]):
        y = g.y_true.to_numpy()
        for m in models:
            r = dict(dataset=ds, h=h, model=m, n=len(g))
            wql = 0.0
            for q, c in zip(QB, QC):
                f = g[f"{m}_{c}"].to_numpy()
                r[c] = (y <= f).mean()
                wql += np.mean(np.maximum(q * (y - f), (q - 1) * (y - f)))
            r["cov80"] = r["q90"] - r["q10"]
            r["wql"] = wql / len(QB) / np.mean(np.abs(y))
            cal.append(r)
    R, I, C = pd.DataFrame(res), pd.DataFrame(ic), pd.DataFrame(cal)
    R.to_csv(OUT / "compare_tier1.csv", index=False); I.to_csv(OUT / "compare_ic.csv", index=False); C.to_csv(OUT / "compare_calibration.csv", index=False)
    pd.set_option("display.width", 200)
    print(R[R.variant == "forward"].groupby("model")[["relmae", "hr"]].mean().round(3))
    print(R[R.variant == "paper"].groupby("model")[["relmae", "hr"]].mean().round(3))
    print(I.groupby(["variant", "model"])[["ic"]].mean().round(3).T)
    print(C.groupby("model")[["q10", "q50", "q90", "cov80", "wql"]].mean().round(3))
    print(C.groupby(["h", "model"])[["cov80", "wql"]].mean().round(3).unstack().round(3))


if __name__ == "__main__":
    main()
