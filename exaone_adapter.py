"""EXAONE Finance through its released package, run from the untouched EXAONE venv."""

from __future__ import annotations

import os

import numpy as np


class Exaone:
    def __init__(self):
        from exaone_forecast.finance import from_pretrained

        self.fc = from_pretrained(device="cuda:0")
        self.levels = list(self.fc.quantiles)
        # Forecasts change by under 3e-6 between batch sizes; raise it on a larger GPU.
        self.batch = int(os.environ.get("EXAONE_BATCH", 512))

    def predict(self, contexts: np.ndarray, horizon: int):
        q = np.asarray(self.fc.predict(list(contexts), horizon=horizon, batch_size=self.batch), dtype=np.float32)
        if q.ndim == 2:
            q = q[None]
        return q[:, self.levels.index(0.5)], q, self.levels
