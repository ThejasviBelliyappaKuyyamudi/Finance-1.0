"""Rank models from the result files of LG's FinVerse evaluator.

Cells are the (detail category, frequency, unit, metric) entries of LG's published EXAONE result
file; per cell the models are ranked 1..N (ties averaged), a tier score is the
geometric mean of a model's cell ranks (paper Eq. 13) and tier placements are
summed, as in score.py. Only cells where every model has a finite value count.

Usage: ``rank_lg.py <arm> <model> [<model> ...]``; reads
``lg_preds/<arm>/<model>/result/result.json``, writes
``results/lg_rank_<arm>.json``.
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np
from scipy.stats import rankdata, spearmanr

from common import HERE, LABELS, PUBLISHED
from score import PAPER, higher_is_better, paper_among, tier


def records(path) -> dict[tuple, float]:
    data = json.loads(path.read_text())
    cols = data["rank_record_columns"]
    out = {}
    for rec in data["records"]:
        row = dict(zip(cols, rec))
        if isinstance(row["value"], (int, float)) and math.isfinite(row["value"]):
            out[(row["detail_category"], row["frequency"], row["unit"], row["metric"])] = float(row["value"])
    return out


def main() -> None:
    arm, models = sys.argv[1], sys.argv[2:]
    cells = set(records(PUBLISHED))
    values = {m: records(HERE / "lg_preds" / arm / m / "result" / "result.json") for m in models}
    ranks = {t: {m: [] for m in models} for t in (1, 2, 3)}
    for key in sorted(cells):
        t = tier(key[3])
        if t is None or any(key not in values[m] for m in models):
            continue
        x = np.asarray([values[m][key] for m in models]) * (-1 if higher_is_better(key[3]) else 1)
        for m, r in zip(models, rankdata(x)):
            ranks[t][m].append(float(r))
    result = {"arm": arm, "models": models, "n_cells": {t: len(ranks[t][models[0]]) for t in ranks},
              "ranking": {m: {} for m in models}, "paper_among": paper_among(models)}
    for t in ranks:
        scores = [math.exp(np.mean(np.log(ranks[t][m]))) for m in models]
        for m, s, p in zip(models, scores, rankdata(scores)):
            result["ranking"][m][f"tier{t}"] = {"avg_rank": s, "place": float(p)}
    for m in models:
        result["ranking"][m]["rank_sum"] = sum(result["ranking"][m][f"tier{t}"]["place"] for t in ranks)
    ours = [result["ranking"][m]["rank_sum"] for m in models]
    paper = [result["paper_among"][m]["rank_sum"] for m in models]
    result["spearman_rank_sum_vs_paper"] = float(spearmanr(ours, paper).statistic)
    for t in ranks:
        a = [result["ranking"][m][f"tier{t}"]["place"] for m in models]
        b = [result["paper_among"][m][f"tier{t}"] for m in models]
        result[f"spearman_tier{t}_vs_paper"] = float(spearmanr(a, b).statistic)
    (HERE / "results" / f"lg_rank_{arm}.json").write_text(json.dumps(result, indent=1))
    print(f"{arm}: cells per tier {result['n_cells']}")
    for m in sorted(models, key=lambda m: result["ranking"][m]["rank_sum"]):
        r = result["ranking"][m]
        tiers = "  ".join(f"T{t} #{r[f'tier{t}']['place']:.0f} ({r[f'tier{t}']['avg_rank']:.2f})" for t in ranks)
        print(f"  {LABELS[m]:16s} {tiers}  rank sum {r['rank_sum']:.0f}  (paper among these: {paper_among(models)[m]['rank_sum']:.0f})")
    print("  Spearman vs paper: rank sum {:.2f}; tiers {}".format(
        result["spearman_rank_sum_vs_paper"],
        ", ".join(f"{result[f'spearman_tier{t}_vs_paper']:.2f}" for t in ranks)))


if __name__ == "__main__":
    main()
