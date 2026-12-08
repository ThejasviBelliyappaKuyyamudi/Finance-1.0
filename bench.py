"""Throughput of one model on 2,048 FinVerse equity windows (260 in, 260 out).

    python bench.py <model>
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

from common import HERE, load_series

PANEL = HERE / "data" / "finverse" / "Equity OHLCV Close__Business-daily"


def windows(n: int = 2048, window: int = 260) -> np.ndarray:
    out = []
    for csv in sorted(PANEL.glob("*.csv")):
        _, values = load_series(csv)
        if len(values) >= window + 300:
            out.append(values[len(values) - window - 300:len(values) - 300])
        if len(out) == n:
            break
    return np.stack(out).astype(np.float32)


def main() -> None:
    name = sys.argv[1]
    if name == "exaone":
        from exaone_adapter import Exaone as model_cls
        model = model_cls()
    else:
        import models
        model = models.load(name)
    x = windows()
    model.predict(x[:64], 260)
    t = time.time()
    median, _, _ = model.predict(x, 260)
    rate = len(x) / (time.time() - t)
    last = x[:, -1]
    ratio = np.nanmedian(median[:, 20] / last)
    print(f"{name}: {rate:.0f} windows/s; median 1-month forecast / last value = {ratio:.3f}; shape {median.shape}")


if __name__ == "__main__":
    main()
