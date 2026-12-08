"""Write LG's released FinVerse test set as ``<cell>/<series_id>.csv`` panels.

Source: Hugging Face dataset ``EXAONE-BI/Finverse-Data``, folder ``test_data``
(``universe.parquet`` plus one Arrow stream per detail category and
frequency). Only the 60,232 series marked ``evaluated`` in the universe are
written; ``input_only`` series are covariates for multivariate models and are
not used, since every model here forecasts each series on its own.

Panels are named after the cells of LG's published result file, so the
company fundamentals are grouped the way LG scores them (Balance Sheet, Cash
Flow, ...). Every series is regular: its dates are rebuilt from
``start_time`` and ``length`` and checked against ``end_time``. Missing
observations stay as NaN.

Run with ``Project/finverse_hf/.venv`` (pyarrow, pandas).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parents[1]
SRC = HERE.parent / "finverse_hf" / "test_data"
OUT = HERE / "data" / "finverse"

FREQ = {"business_daily": "Business-daily", "daily": "Daily", "weekly": "Weekly",
        "monthly": "Monthly", "quarterly": "Quarterly", "annual": "Annual"}
GROUP = {
    "cash_and_cash_equivalents": "Balance Sheet", "long_term_debt": "Balance Sheet",
    "stockholders_equity": "Balance Sheet", "total_assets": "Balance Sheet",
    "total_liabilities": "Balance Sheet",
    "capital_expenditures": "Cash Flow", "operating_cash_flow": "Cash Flow",
}
SPECIAL = {
    ("spot", "business_daily"): "Commodity Spot Bdaily",
    ("spot", "monthly"): "Commodity Spot Monthly",
    ("crypto_pair_close_top_100", "daily"): "Crypto Pair Close (Top 100)",
}
UPPER = {"tips": "TIPS", "tic": "TIC", "gdp": "GDP", "fdi": "FDI", "eps": "EPS", "etf": "ETF",
         "ohlcv": "OHLCV", "fx": "FX", "us": "US", "by": "by"}


def cell_name(detail: str, frequency: str) -> str:
    if (detail, frequency) in SPECIAL:
        return SPECIAL[(detail, frequency)]
    if detail in GROUP:
        return GROUP[detail]
    words = detail.split("_")
    return " ".join(UPPER.get(w, w.capitalize()) for w in words)


def dates_for(start: pd.Timestamp, length: int, frequency: str) -> pd.DatetimeIndex:
    if frequency == "business_daily":
        return pd.bdate_range(start, periods=length)
    if frequency == "daily":
        return pd.date_range(start, periods=length, freq="D")
    if frequency == "weekly":
        return pd.date_range(start, periods=length, freq=pd.DateOffset(weeks=1))
    months = {"monthly": 1, "quarterly": 3, "annual": 12}[frequency]
    end_of_month = start.is_month_end
    out = [start + pd.DateOffset(months=months * k) for k in range(length)]
    if end_of_month:
        out = [d + pd.offsets.MonthEnd(0) for d in out]
    return pd.DatetimeIndex(out)


def main() -> None:
    universe = pq.read_table(SRC / "universe.parquet").to_pandas()
    evaluated = universe[universe.evaluation_status == "evaluated"]
    keep = set(evaluated.series_id)
    cells = {}
    bad = 0
    for path in sorted((SRC / "arrow").rglob("*.arrow")):
        table = pa.ipc.open_stream(path.open("rb")).read_all()
        frame = table.select(["series_id", "freq", "start_time", "end_time", "length", "target"]).to_pandas()
        frame = frame[frame.series_id.isin(keep)]
        if frame.empty:
            continue
        detail = path.stem.rsplit("-", 1)[0]
        for row in frame.itertuples(index=False):
            dates = dates_for(pd.Timestamp(row.start_time), int(row.length), row.freq)
            if dates[-1] != pd.Timestamp(row.end_time):
                bad += 1
                continue
            folder = OUT / f"{cell_name(detail, row.freq)}__{FREQ[row.freq]}"
            folder.mkdir(parents=True, exist_ok=True)
            values = np.asarray(row.target, dtype=float).tolist()
            text = "date,value\n" + "".join(f"{d:%Y-%m-%d},{v!r}\n" for d, v in zip(dates, values))
            (folder / f"{row.series_id}.csv").write_text(text)
            cells[folder.name] = cells.get(folder.name, 0) + 1
    for name, n in sorted(cells.items()):
        print(f"{n:6d}  {name}")
    print(f"{sum(cells.values())} series in {len(cells)} panels; {bad} skipped (date grid mismatch)")
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
