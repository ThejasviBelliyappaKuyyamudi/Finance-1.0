"""Turn FinStressTS return panels into price panels laid out like data_v2.

price_t = 100 * exp(cumsum(y)), on a business-day calendar from 2000-01-03.
The generator's own returns are used unchanged.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

TOP5 = Path(__file__).resolve().parents[1]
RAW = TOP5 / "data" / "finstress_raw"
OUT = TOP5 / "data" / "finstress"


def main() -> None:
    for csv in sorted(RAW.glob("case*.csv")):
        case, level = re.match(r"(case\d_\w+?)_level(\d+)_", csv.name).groups()
        frame = pd.read_csv(csv, usecols=["time", "series_id", "y"])
        wide = frame.pivot(index="time", columns="series_id", values="y").sort_index()
        dates = pd.bdate_range("2000-01-03", periods=len(wide)).strftime("%Y-%m-%d")
        folder = OUT / f"{case}_L{level}__Business-daily"
        folder.mkdir(parents=True, exist_ok=True)
        for sid in wide.columns:
            prices = 100.0 * np.exp(np.cumsum(wide[sid].to_numpy()))
            pd.DataFrame({"date": dates, "value": prices}).to_csv(folder / f"s{int(sid):02d}.csv", index=False)
        logp = np.log(100.0) + wide.cumsum().to_numpy()
        print(f"{folder.name}: {wide.shape[1]} series x {len(wide)}, daily sd {wide.to_numpy().std():.4f}, "
              f"price range {np.exp(logp.min()):.3g}..{np.exp(logp.max()):.3g}")


if __name__ == "__main__":
    main()
