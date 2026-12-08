"""Forecast 1,024 windows of one real equity with a model and report speed and shape."""

from __future__ import annotations

import sys
import time

import numpy as np

from common import FINVERSE, load_series

name = sys.argv[1]
if name == "exaone":
    from exaone_adapter import Exaone as Model

    model = Model()
else:
    import models

    model = models.load(name)

_, y = load_series(FINVERSE / "data_v2" / "Equity OHLCV Close__Business-daily" / "AAPL.csv")
origins = np.arange(len(y) - 1300, len(y) - 276)
contexts = np.stack([y[o - 259:o + 1] for o in origins])
model.predict(contexts[:8], 260)
t = time.time()
med, q, levels = model.predict(contexts, 260)
dt = time.time() - t
err = np.nanmean(np.abs(med[:, -1] - y[origins + 260]) / y[origins])
print(f"{name}: {len(contexts) / dt:.0f} windows/s, median {med.shape}, quantiles {None if q is None else q.shape}, "
      f"levels {levels and [levels[0], levels[-1], len(levels)]}, 260-step abs pct error {err:.3f}, last ctx {contexts[0, -1]:.2f} -> {med[0, :3]}")
