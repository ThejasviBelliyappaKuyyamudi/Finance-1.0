"""Shared evaluation geometry (Stage 3). One place for every setup choice, so the report can cite it."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
CONTEXT = 365                    # FinVerse daily min-lookback (model max is 512)
HORIZONS = [5, 20, 65, 130, 260]  # 1w, 1m, 1q, 1h, 1y in rows (LG report Table 5 daily horizons)
MIN_OBS_FRAC = 0.90              # origin eligible if >=90% of the 365 context rows are observed (my choice)
TEST_START = pd.Timestamp("2020-01-01")
QLEVELS = [0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80,
           0.85, 0.90, 0.95, 0.99]
DATASETS = ["sp500_stocks", "sector_etf", "country_etf", "commodity_etf", "bond_etf", "broad_etf", "indices", "fx",
            "commodity_futures", "crypto", "fred_daily"]
SHOWCASE = [("broad_etf", "SPY"), ("broad_etf", "QQQ"), ("sp500_stocks", "AAPL"), ("sp500_stocks", "JPM"),
            ("commodity_etf", "GLD"), ("crypto", "BTCUSDT"), ("crypto", "ETHUSDT"), ("fx", "EURUSD=X"),
            ("fred_daily", "DGS10"), ("indices", "^GSPC"), ("commodity_futures", "GC=F"), ("sector_etf", "XLE")]


def load_panel(name):
    """Wide date x series table on the series' calendar (FRED: weekend rows dropped).
    Series with any non-positive value are removed (ratio-based change targets are undefined for them)."""
    w = pd.read_parquet(PROC / f"{name}.parquet")
    meta = pd.read_csv(PROC / "meta.csv")
    bad = set(meta[(meta.dataset == name) & (~meta.all_positive)].series)
    w = w.drop(columns=[c for c in w.columns if c in bad])
    if name == "fred_daily":      # weekday calendar for all FRED series: weekend rows dropped (a few series, e.g. DFF, also publish weekends)
        w = w.loc[w.index.dayofweek < 5]
    return w


def origin_rows(index):
    """Row positions of monthly origins: first row of each month with date >= 2020-01-01."""
    s = pd.Series(np.arange(len(index)), index=index)
    s = s[s.index >= TEST_START]
    return s.groupby([s.index.year, s.index.month]).first().to_numpy()
