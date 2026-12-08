"""Forecast the report's example window of each arm with one model, keeping quantiles.

    python example_windows.py <model>

The example is a fixed series and origin per arm (the middle evaluation origin),
saved to results/examples/<arm>__<model>.npz for the forecast-vs-actual figures.
"""

from __future__ import annotations

import sys

import numpy as np

from common import ARMS, HERE, HORIZON, WINDOW, load_series, origins_for

EXAMPLES = {
    "finstress": ("case4_regime_L03__Business-daily", "s07"),
    "merged": ("merged_p05__Business-daily", "g2_a07"),
    "real": ("Equity OHLCV Close__Business-daily", "AAPL"),
}


def example(arm: str):
    panel, stem = EXAMPLES[arm]
    dates, y = load_series(ARMS[arm]["root"] / panel / f"{stem}.csv")
    origins = origins_for(arm, "Business-daily", dates, len(y), WINDOW["Business-daily"])
    return panel, stem, dates, y, origins[len(origins) // 2]


def main() -> None:
    name = sys.argv[1]
    if name == "exaone":
        from exaone_adapter import Exaone

        model = Exaone()
    else:
        import models

        model = models.load(name)
    out = HERE / "results" / "examples"
    out.mkdir(parents=True, exist_ok=True)
    w, h = WINDOW["Business-daily"], HORIZON["Business-daily"]
    for arm in EXAMPLES:
        panel, stem, dates, y, o = example(arm)
        median, q, levels = model.predict(y[o - w + 1:o + 1][None].astype(np.float32), h)
        np.savez(out / f"{arm}__{name}.npz", origin=o, median=median[0],
                 quantiles=np.zeros((0, h)) if q is None else q[0], levels=np.asarray(levels or []))
        print(arm, panel, stem, dates[o], flush=True)


if __name__ == "__main__":
    main()
