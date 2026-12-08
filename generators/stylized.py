"""Stylized facts of daily returns: real equities vs FinStressTS vs merged.

Per series, then the median across series of each arm:
excess kurtosis, ACF(r, 1), ACF(|r|, 1/5/20), leverage corr(r_t, |r_t+1|),
annualised volatility, and the Hurst exponent of log volatility from the
variogram slope over lags 1..20 days (Gatheral-Jaisson-Rosenbaum). Daily
volatility is Parkinson's high-low estimator for real equities and the
intraday realized variance for merged; FinStressTS has neither.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import FINVERSE, HERE, load_series  # noqa: E402


def acf(x, lag):
    x = x - x.mean()
    return float(np.dot(x[:-lag], x[lag:]) / np.dot(x, x))


def hurst(log_vol):
    lags = np.arange(1, 21)
    m = [np.mean((log_vol[l:] - log_vol[:-l]) ** 2) for l in lags]
    return float(np.polyfit(np.log(lags), np.log(m), 1)[0] / 2)


def facts(prices, vol=None):
    r = np.diff(np.log(prices))
    r = r[np.isfinite(r)]
    if len(r) < 300 or r.std() == 0:
        return None
    z = (r - r.mean()) / r.std()
    out = {
        "excess_kurtosis": float(np.mean(z ** 4) - 3),
        "acf_r_1": acf(r, 1),
        "acf_abs_1": acf(np.abs(r), 1),
        "acf_abs_5": acf(np.abs(r), 5),
        "acf_abs_20": acf(np.abs(r), 20),
        "leverage": float(np.corrcoef(r[:-1], np.abs(r[1:]))[0, 1]),
        "ann_vol": float(r.std() * np.sqrt(252)),
    }
    if vol is not None:
        v = vol[np.isfinite(vol) & (vol > 0)]
        if len(v) > 300:
            out["hurst_log_vol"] = hurst(0.5 * np.log(v))
    return out


def summarise(rows):
    rows = [r for r in rows if r]
    keys = sorted({k for r in rows for k in r})
    return {"n_series": len(rows), **{k: float(np.median([r[k] for r in rows if k in r])) for k in keys}}


def real_equities():
    root = FINVERSE / "data_v2"
    rows = []
    for csv in sorted((root / "Equity OHLCV Close__Business-daily").glob("*.csv")):
        dates, close = load_series(csv)
        hi_path, lo_path = (root / f"Equity OHLCV {k}__Business-daily" / csv.name for k in ("High", "Low"))
        vol = None
        if hi_path.exists() and lo_path.exists():
            hd, hi = load_series(hi_path)
            ld, lo = load_series(lo_path)
            if hd == dates and ld == dates:
                with np.errstate(divide="ignore", invalid="ignore"):
                    vol = np.log(hi / lo) ** 2 / (4 * np.log(2))
        rows.append(facts(close, vol))
    return summarise(rows)


def synthetic(arm, rv_root=None):
    rows = []
    for folder in sorted((HERE / "data" / arm).iterdir()):
        for csv in sorted(folder.glob("*.csv")):
            vol = load_series(rv_root / folder.name / csv.name)[1] if rv_root else None
            rows.append(facts(load_series(csv)[1], vol))
    return summarise(rows)


def main() -> None:
    result = {
        "real_equities": real_equities(),
        "finstress": synthetic("finstress"),
        "merged": synthetic("merged", HERE / "data" / "merged_rv"),
    }
    (HERE / "data" / "stylized_facts.json").write_text(json.dumps(result, indent=1))
    keys = [k for k in result["real_equities"] if k != "n_series"]
    print(f"{'fact':16s}" + "".join(f"{a:>15s}" for a in result))
    for k in ["n_series", *keys]:
        print(f"{k:16s}" + "".join(f"{result[a].get(k, float('nan')):15.3f}" for a in result))


if __name__ == "__main__":
    main()
