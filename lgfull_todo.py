"""Windows each split side must forecast: laptop reuses finverse_full's cache, the server starts empty."""

import sys

import numpy as np

from common import ARMS, WINDOW, load_series, origins_for, panels, result_path, series_files

for arm, reuse in (("finverse_lgfull_laptop", True), ("finverse_lgfull_server", False)):
    total = 0
    for _, frequency, folder in panels(arm):
        for csv in series_files(arm, folder):
            dates, values = load_series(csv)
            origins = origins_for(arm, frequency, dates, len(values), WINDOW[frequency], values)
            cache = result_path("finverse_full", "exaone", folder.name, csv.stem)
            if reuse and cache.exists():
                origins = set(origins) - set(np.load(cache)["origins"].tolist())
            total += len(origins)
    print(arm, total, flush=True)
