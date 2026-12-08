"""Market conditions per calendar quarter 2020-2023, measured on the FinVerse panels."""
import random
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent / "data" / "finverse"
QUARTERS = pd.period_range("2020Q1", "2023Q4", freq="Q")


def load(panel, limit=None):
    files = sorted((ROOT / panel).glob("*.csv"))
    if limit and len(files) > limit:
        files = random.Random(0).sample(files, limit)
    out = []
    for f in files:
        s = pd.read_csv(f, parse_dates=["date"], index_col="date")["value"].dropna()
        s = s[(s.index >= "2019-12-01") & (s.index < "2024-01-01")]
        if len(s) > 100:
            out.append(s)
    return out


def price_stats(series, ppy):
    rows = {}
    for q in QUARTERS:
        rets, vols = [], []
        for s in series:
            x = s[(s.index >= q.start_time) & (s.index <= q.end_time)]
            x = x[x > 0]
            if len(x) < 20:
                continue
            r = np.diff(np.log(x.values))
            rets.append(x.iloc[-1] / x.iloc[0] - 1)
            vols.append(r.std() * np.sqrt(ppy))
        rows[str(q)] = (np.median(rets) * 100, np.median(vols) * 100, len(rets))
    return rows


def level_change(series):
    rows = {}
    for q in QUARTERS:
        ch = []
        for s in series:
            x = s[(s.index >= q.start_time) & (s.index <= q.end_time)]
            if len(x) >= 20:
                ch.append(x.iloc[-1] - x.iloc[0])
        rows[str(q)] = np.median(ch) if ch else np.nan
    return rows


def level_mean(series):
    rows = {}
    for q in QUARTERS:
        lv = [s[(s.index >= q.start_time) & (s.index <= q.end_time)].mean() for s in series]
        rows[str(q)] = np.nanmedian(lv)
    return rows


eq = price_stats(load("Equity OHLCV Close__Business-daily", 1500), 252)
idx = price_stats(load("US Equity Index__Business-daily"), 252)
cr = price_stats(load("Crypto Pair Close (Top 100)__Daily"), 365)
fx = price_stats(load("FX Pair__Business-daily"), 252)
ty = level_change(load("Treasury Yield__Business-daily"))
iv = level_mean(load("Implied Volatility__Business-daily"))

print(f"{'quarter':8} {'idx ret%':>8} {'idx vol%':>8} {'eq ret%':>8} {'eq vol%':>8} "
      f"{'cry ret%':>8} {'cry vol%':>8} {'fx vol%':>7} {'yld chg':>8} {'impl vol':>8}")
for q in QUARTERS:
    q = str(q)
    print(f"{q:8} {idx[q][0]:8.1f} {idx[q][1]:8.1f} {eq[q][0]:8.1f} {eq[q][1]:8.1f} "
          f"{cr[q][0]:8.1f} {cr[q][1]:8.1f} {fx[q][1]:7.1f} {ty[q]:8.2f} {iv[q]:8.1f}")
print("series used: idx", idx["2023Q4"][2], "eq", eq["2023Q4"][2], "crypto", cr["2023Q4"][2])
