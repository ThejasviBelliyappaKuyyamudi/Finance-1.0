"""Write cached median forecasts as prediction files for LG's FinVerse evaluator.

LG's format (supplementary ``finverse_submission_code_final``): one Arrow IPC
stream per cell at ``arrow/<scope>/<category>/<detail>-<freq>.arrow``, the same
path as the test data, with columns ``series_id`` (string), ``pred_start_date``
(timestamp[ns], the first forecast date) and ``target`` (list<float>, one value
per horizon step). For a cached origin ``o`` the first forecast date is
``dates[o + 1]``.

Usage: ``to_lg_preds.py <arm> <model> [<model> ...]``; writes
``lg_preds/<arm>/<model>/``. Run with ``Project/finverse_supp/.venv``.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from common import ARMS, HERE, load_series, panels, result_path, series_files

UNIVERSE = HERE.parent / "finverse_hf" / "test_data" / "universe.parquet"
OUT = HERE / "lg_preds"


def relpaths() -> dict[str, str]:
    u = pd.read_parquet(UNIVERSE)
    u = u[u.evaluation_status == "evaluated"]
    return {sid: f"arrow/{s}/{c}/{d}-{f}.arrow"
            for sid, s, c, d, f in zip(u.series_id, u.scope, u.category, u.detail_category, u.frequency)}


def panel_rows(args) -> list[tuple[str, str, np.ndarray, np.ndarray]]:
    arm, model, folder = args
    rows = []
    for csv in series_files(arm, folder):
        path = result_path(arm, model, folder.name, csv.stem)
        if not path.exists():
            continue
        cache = np.load(path)
        origins, median = cache["origins"], cache["median"]
        if len(origins) == 0:
            continue
        dates, _ = load_series(csv)
        starts = np.asarray([dates[o + 1] for o in origins], dtype="datetime64[ns]")
        rows.append((csv.stem, folder.name, starts, median))
    return rows


def write(arm: str, model: str, paths: dict[str, str]) -> None:
    by_file: dict[str, list] = defaultdict(list)
    jobs = [(arm, model, folder) for _, _, folder in panels(arm)]
    with ProcessPoolExecutor(6) as pool:
        for rows in pool.map(panel_rows, jobs):
            for sid, _, starts, median in rows:
                by_file[paths[sid]].append((sid, starts, median))
    n_rows = 0
    for rel, items in by_file.items():
        sids, starts, targets = [], [], []
        for sid, s, m in items:
            sids += [sid] * len(s)
            starts.append(s)
            targets += [row.astype(np.float32) for row in m]
        table = pa.table({
            "series_id": pa.array(sids, pa.string()),
            "pred_start_date": pa.array(np.concatenate(starts), pa.timestamp("ns")),
            "target": pa.array(targets, pa.list_(pa.float32())),
        })
        dest = OUT / arm / model / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        with pa.OSFile(str(dest), "wb") as sink, pa.ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table)
        n_rows += len(sids)
    print(f"{arm}/{model}: {len(by_file)} files, {n_rows} forecasts", flush=True)


def main() -> None:
    arm, models = sys.argv[1], sys.argv[2:]
    paths = relpaths()
    for model in models:
        write(arm, model, paths)


if __name__ == "__main__":
    main()
