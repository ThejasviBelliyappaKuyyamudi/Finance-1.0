"""Re-rank LG's published FinVerse leaderboard with one model's scores replaced by ours.

Usage: python swap_rank.py <our result.json> <leaderboard model> [--exclude model ...]

The published per-cell values of every leaderboard model are kept; only the named model's
cells are replaced by the values from our LG-evaluator result.json. Cells we did not score
keep their published value. Ranking follows the leaderboard note: per cell, average ranks
after rounding values to 4 decimals; tier K is the geometric mean of cell ranks; tiers are
placed by K and summed.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

SPACE = Path(__file__).resolve().parent.parent / "finverse_space"
TIERS = ("tier1", "tier2", "tier3")


def direction(metric: str) -> int:
    return -1 if metric.startswith(("mase", "vol")) else 1


def records(path: Path) -> dict:
    d = json.loads(path.read_text())
    i = {c: k for k, c in enumerate(d["rank_record_columns"])}
    out = {}
    for r in d["records"]:
        key = (r[i["tier"]], r[i["detail_category"]], r[i["frequency"]], r[i["unit"]], r[i["metric"]])
        out[key] = (r[i["value"]], r[i["rank"]])
    return out


def published(exclude: set[str]) -> dict[str, dict]:
    index = json.loads((SPACE / "leaderboard_data.json").read_text())["result_files"]
    return {f["model"]: records(SPACE / f["path"]) for f in index if f["model"] not in exclude}


def rank(table: dict[str, dict]) -> dict:
    models = list(table)
    cells = sorted(set().union(*(t.keys() for t in table.values())))
    per_tier = defaultdict(lambda: defaultdict(list))
    for cell in cells:
        sign = direction(cell[4])
        vals = np.array([np.nan if (v := table[m].get(cell, (None,))[0]) is None else v for m in models], float)
        ok = np.isfinite(vals)
        ranks = rankdata(-sign * np.round(vals[ok], 4), method="average")
        for m, r in zip(np.array(models)[ok], ranks):
            per_tier[cell[0]][m].append(r)
    out = {m: {} for m in models}
    present = [t for t in TIERS if per_tier[t]]
    for t in present:
        k = np.array([np.exp(np.mean(np.log(per_tier[t][m]))) for m in models])
        place = rankdata(k, method="average")
        for m, kv, p in zip(models, k, place):
            out[m][t] = (float(kv), float(p))
    for m in models:
        out[m]["sum"] = sum(out[m][t][1] for t in present)
    out["_cells"] = {t: max(len(v) for v in per_tier[t].values()) for t in present}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ours", nargs="?")
    ap.add_argument("model", nargs="?")
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--tiers", nargs="*", default=list(TIERS), help="tiers whose cells are swapped in")
    ap.add_argument("--metrics", nargs="*", default=[""], help="metric prefixes swapped in (default: all)")
    ap.add_argument("--only-swapped", action="store_true", help="rank only on the swapped cells")
    a = ap.parse_args()
    table = published(set(a.exclude))
    if a.ours is not None and a.only_swapped:
        keep = {c for c in records(Path(a.ours)) if c[0] in a.tiers and c[4].startswith(tuple(a.metrics))}
        table = {m: {c: v for c, v in t.items() if c in keep} for m, t in table.items()}
    base = rank(table)
    if a.ours is None:
        for m in sorted(table, key=lambda m: base[m]["sum"])[:8]:
            print(m, {t: (round(v[0], 4), v[1]) for t, v in base[m].items() if t in TIERS}, base[m]["sum"])
        return
    ours = records(Path(a.ours))
    swapped = dict(table[a.model])
    n = defaultdict(int)
    for cell in swapped:
        if (cell[0] in a.tiers and cell[4].startswith(tuple(a.metrics)) and cell in ours
                and ours[cell][0] is not None and np.isfinite(ours[cell][0])):
            swapped[cell] = ours[cell]
            n[cell[0]] += 1
    new = rank({**table, a.model: swapped})
    total = defaultdict(int)
    for cell in table[a.model]:
        total[cell[0]] += 1
    print(f"{a.model}: swapped cells " + ", ".join(f"{t} {n[t]}/{total[t]}" for t in TIERS) + f"  ({len(table)} models)")
    for label, r in (("published", base[a.model]), ("ours", new[a.model])):
        print(f"  {label:9s} " + "  ".join(f"{t} #{r[t][1]:g} (K {r[t][0]:.2f})" for t in TIERS if t in r) + f"  sum {r['sum']:g}")
    order = sorted(table, key=lambda m: new[m]["sum"])
    print("  overall position:", order.index(a.model) + 1, "of", len(order), "| ahead:", order[:order.index(a.model)][:6])


if __name__ == "__main__":
    main()
