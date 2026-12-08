"""Forecast every origin of an arm with one model and cache it per series.

    python run.py --model chronos2 --arm real

EXAONE runs under its own untouched venv (see run_all.sh); the others under top5/.venv.
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np

from common import (ARMS, HORIZON, WINDOW, done, load_series, origins_for, panels, result_path, save_forecast,
                    series_files)

CHUNK = int(os.environ.get("RUN_CHUNK", 2048))


def load_model(name: str):
    if name == "exaone":
        from exaone_adapter import Exaone

        return Exaone()
    import models

    return models.load(name)


def reused(arm: str, model: str, panel: str, stem: str, origins: list[int]) -> dict[int, np.ndarray]:
    """Median paths already forecast for these origins in the arm named by ARMS[arm]["reuse"]."""
    if "reuse" not in ARMS[arm]:
        return {}
    path = result_path(ARMS[arm]["reuse"], model, panel, stem)
    if not path.exists():
        return {}
    cache = np.load(path)
    wanted = set(origins)
    return {int(o): m for o, m in zip(cache["origins"], cache["median"]) if int(o) in wanted}


def save(path, values, origins, todo, median, quantiles, levels, cached):
    if not cached:
        save_forecast(path, origins, median, values, quantiles, levels)
        return
    rows = dict(cached)
    rows.update(zip(todo, median))
    save_forecast(path, origins, np.stack([rows[o] for o in origins]), values)


def flush(model, pending, horizon):
    contexts = np.concatenate([c for *_, c in pending])
    t = time.time()
    median, quantiles, levels = model.predict(contexts, horizon)
    start = 0
    for path, values, origins, todo, cached, c in pending:
        part = slice(start, start + len(c))
        save(path, values, origins, todo, median[part], None if quantiles is None else quantiles[part], levels, cached)
        start += len(c)
    return len(contexts) / (time.time() - t)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--arm", required=True)
    args = parser.parse_args()

    model = load_model(args.model)
    total = 0
    for detail, frequency, folder in panels(args.arm):
        window, horizon = WINDOW[frequency], HORIZON[frequency]
        pending, size, n_panel = [], 0, 0
        for csv in series_files(args.arm, folder):
            dates, values = load_series(csv)
            origins = origins_for(args.arm, frequency, dates, len(values), window, values)
            path = result_path(args.arm, args.model, folder.name, csv.stem)
            if not origins or done(path, origins):
                continue
            cached = reused(args.arm, args.model, folder.name, csv.stem, origins)
            todo = [o for o in origins if o not in cached]
            if not todo:
                save(path, values, origins, [], np.empty((0, horizon), np.float32), None, None, cached)
                continue
            context = ARMS[args.arm].get("context", {}).get(frequency, window)
            padded = np.concatenate([np.full(context, np.nan), values])
            contexts = np.stack([padded[o + 1:o + context + 1] for o in todo]).astype(np.float32)
            pending.append((path, values, origins, todo, cached, contexts))
            size += len(todo)
            n_panel += len(todo)
            if size >= CHUNK:
                rate = flush(model, pending, horizon)
                pending, size = [], 0
                print(f"{args.model} {args.arm} {folder.name}: {n_panel} windows, {rate:.0f}/s", flush=True)
        if pending:
            flush(model, pending, horizon)
        total += n_panel
        print(f"{args.model} {args.arm} {folder.name}: done, {n_panel} new windows", flush=True)
    print(f"{args.model} {args.arm}: finished, {total} new windows", flush=True)


if __name__ == "__main__":
    main()
