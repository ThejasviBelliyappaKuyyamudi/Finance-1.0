"""Rank our EXAONE run against LG's 43 published baselines on every cell the released scorer can reproduce.

Usage: python rank_lgfull.py [--exaone result.json ...] [--superlinear result.json]
(run with Project/finverse_supp/.venv). The defaults are the laptop/server split: EXAONE's equity panel scored on
the laptop plus the server's panels, and Super-Linear scored on every panel on the laptop.

The released LG scorer is a different version from the leaderboard's. On LG's exact windows:
  * hit rate, IC and return match the leaderboard (Super-Linear and Chronos-2 within 1e-4), so ours are used as is;
  * every MASE variant differs by a per-cell factor that does not depend on the model (Super-Linear and Chronos-2
    agree to a median 0.001), so EXAONE's MASE is scaled by Super-Linear's published/ours factor in that cell;
  * drawdown, Sharpe and volatility differ per model, and some leaderboard metrics are not produced at all;
    those cells are dropped for every model.
All models, published ones included, are ranked on the same kept cells.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from swap_rank import TIERS, published, rank, records

EXACT = ("hr", "ic", "return")
TARGET, CONTROL = "exaone-forecast", "super-linear"


def kept_cells(ours: dict, ours_sl: dict, pub_sl: dict) -> dict:
    """Cell -> EXAONE value for every cell that can be compared with the leaderboard."""
    out = {}
    for cell, (value, _) in ours.items():
        if value is None or not np.isfinite(value):
            continue
        metric = cell[4]
        if metric.startswith(EXACT):
            out[cell] = value
        elif metric.startswith("mase"):
            sl, pub = ours_sl.get(cell, (None,))[0], pub_sl.get(cell, (None,))[0]
            if sl and pub is not None and np.isfinite(sl) and np.isfinite(pub):
                out[cell] = value * pub / sl
    return out


def control(ours_sl: dict, pub_sl: dict, cells) -> None:
    exact = [c for c in cells if c[4].startswith(EXACT) and c in ours_sl and c in pub_sl
             and ours_sl[c][0] is not None and pub_sl[c][0] is not None]
    gap = np.array([abs(ours_sl[c][0] - pub_sl[c][0]) for c in exact])
    print(f"control, Super-Linear on {len(exact)} hit-rate/IC/return cells: "
          f"{100 * np.mean(gap <= 1.5e-4):.1f}% within 1.5e-4, median gap {np.median(gap):.5f}, max {gap.max():.4f}")


def report(label: str, table: dict, model: str) -> dict:
    r = rank(table)
    order = sorted((m for m in table), key=lambda m: r[m]["sum"])
    print(f"  {label:10s} " + "  ".join(f"{t} #{r[model][t][1]:g} (K {r[model][t][0]:.2f})" for t in TIERS if t in r[model])
          + f"  sum {r[model]['sum']:g}  overall {order.index(model) + 1}/{len(order)}")
    return r


def main() -> None:
    preds = Path(__file__).resolve().parent / "lg_preds"
    ap = argparse.ArgumentParser()
    ap.add_argument("--exaone", nargs="+", type=Path,
                    default=[preds / a / "exaone/result/result.json"
                             for a in ("finverse_lgfull_equity", "finverse_lgfull_server_eval")])
    ap.add_argument("--superlinear", type=Path, default=preds / "finverse_lgfull/superlinear/result/result.json")
    a = ap.parse_args()
    ours = {}
    for path in a.exaone:
        part = records(path)
        if set(part) & set(ours):
            raise SystemExit(f"{path} repeats cells already read")
        ours.update(part)
    ours_sl = records(a.superlinear)
    table = published({"timesfm-3.0-pytorch"})
    pub_sl = table[CONTROL]

    swap = kept_cells(ours, ours_sl, pub_sl)
    cells = set(swap) & set(table[TARGET])
    control(ours_sl, pub_sl, cells)
    n_all = Counter(c[0] for c in table[TARGET])
    n_kept = Counter(c[0] for c in cells)
    print("cells kept: " + ", ".join(f"{t} {n_kept[t]}/{n_all[t]}" for t in TIERS))
    print("  by kind: " + ", ".join(f"{k} {v}" for k, v in
                                     Counter("exact" if c[4].startswith(EXACT) else "MASE scaled" for c in cells).items()))

    same = {m: {c: v for c, v in t.items() if c in cells} for m, t in table.items()}
    print(f"EXAONE among {len(same)} models on the kept cells:")
    report("published", same, TARGET)
    ours_table = {**same, TARGET: {c: (swap[c], None) for c in cells}}
    r = report("ours", ours_table, TARGET)
    order = sorted(ours_table, key=lambda m: r[m]["sum"])
    print("  top 8 with our EXAONE:", ", ".join(f"{m} ({r[m]['sum']:g})" for m in order[:8]))
    sl_table = {**same, CONTROL: {c: v for c, v in ours_sl.items() if c in cells}}
    for c in cells:
        if c[4].startswith("mase"):
            sl_table[CONTROL].pop(c, None)
            sl_table[CONTROL][c] = pub_sl[c]
    print("Super-Linear control (exact cells ours, MASE cells published by construction):")
    report("published", same, CONTROL)
    report("ours", sl_table, CONTROL)


if __name__ == "__main__":
    main()
