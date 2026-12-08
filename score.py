"""FinVerse 3-tier scores of the five models on each arm.

    python score.py [arm ...]

Metric values come from exaone-finverse-like/evaluate.py (imported, unchanged)
and are aggregated as its main() does: per-series metrics averaged over the
series of a panel, IC and portfolio metrics computed on the panel. A cell is
(panel, metric); per cell the 5 models are ranked 1..5 (ties averaged), a tier
score is the geometric mean of a model's cell ranks (paper Eq. 13), tiers are
placed 1..5 and the placements summed into the rank sum. Only series that every
model forecast on identical origins are scored.
"""

from __future__ import annotations

import json
import math
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from common import ARMS, FINVERSE, HERE, LABELS, MODELS, WINDOW, arm_models, cell_metrics, load_series, origins_for, panels, result_path

sys.path.insert(0, str(FINVERSE))
import evaluate  # noqa: E402

OUT = HERE / "results"
PAPER = {  # Table 7: tier placements among 44 models, rank sum
    "exaone": (1, 1, 1, 3),
    "chronos2_synth": (9, 3, 2, 14),
    "reverso_small": (6, 2, 6, 14),
    "tirex11": (2, 4, 14, 20),
    "chronos2": (8, 13, 9, 30),
    "toto2_4m": (15, 24, 13, 52),
    "superlinear": (24, 11, 31, 66),
    "ttm_r3": (35, 21, 43, 99),
}


def tier(metric: str) -> int | None:
    if metric.startswith(("mase", "hr")):
        return 1
    if metric.startswith("ic_"):
        return 2
    if re.match(r"(return|sharpe|mdd|vol)_h1", metric):
        return 3
    return None


def higher_is_better(metric: str) -> bool:
    return not metric.startswith(("mase", "vol_"))


def group(arm: str, panel: str) -> str:
    if arm == "finstress":
        return re.match(r"(case\d_[a-z_]+?)_L\d", panel).group(1)
    return arm if arm == "merged" else panel.split("__")[1]


def common_stems(arm: str, folder: Path) -> list[str]:
    stems = []
    for csv in sorted(folder.glob("*.csv")):
        paths = [result_path(arm, m, folder.name, csv.stem) for m in arm_models(arm)]
        if not all(p.exists() for p in paths):
            continue
        origins = [np.load(p)["origins"] for p in paths]
        if all(np.array_equal(origins[0], o) for o in origins[1:]):
            stems.append(csv.stem)
    return stems


def score_panel(task):
    arm, detail, frequency, folder = task
    models = arm_models(arm)
    metrics = cell_metrics(arm, detail, frequency)
    steps = evaluate.STEPS[frequency]
    stems = common_stems(arm, folder)
    if not stems:
        return folder.name, None
    data = {s: load_series(folder / f"{s}.csv") for s in stems}
    # A subset arm reuses another arm's forecasts and keeps the origins of its own span; the band
    # counts are summed over all origins of a series, so they cannot be split and are left out.
    subset = "results_from" in ARMS[arm]
    values, coverage = {}, {}
    for model in models:
        series = []
        cov = {}
        for s in stems:
            z = np.load(result_path(arm, model, folder.name, s))
            dates, y = data[s]
            origins, median = z["origins"], z["median"].astype(np.float64)
            if subset:
                keep = np.isin(origins, origins_for(arm, frequency, dates, len(y), WINDOW[frequency], y))
                if not keep.any():
                    continue
                origins, median = origins[keep], median[keep]
            series.append((dates, y, [int(o) for o in origins], median))
            if subset:
                continue
            for band in ("90", "80"):
                if f"hits{band}" in z:
                    h, c = cov.get(band, (0, 0))
                    cov[band] = (h + z[f"hits{band}"], c + z[f"count{band}"])
        per_series = [evaluate.series_metrics(y, o, yh, steps, metrics) for _, y, o, yh in series]
        ours = {}
        for name in metrics:
            vals = [m[name] for m in per_series if m.get(name) is not None and math.isfinite(m[name])]
            if vals:
                ours[name] = float(np.mean(vals))
        ours.update(evaluate.panel_ic(series, steps, metrics))
        ours.update(evaluate.panel_portfolio(series, steps, frequency, metrics))
        values[model] = ours
        coverage[model] = {b: (h.tolist(), c.tolist()) for b, (h, c) in cov.items()}
    return folder.name, {
        "frequency": frequency,
        "group": group(arm, folder.name),
        "n_series": len(series),
        "n_windows": int(sum(len(o) for _, _, o, _ in series)),
        "metrics": {name: {m: values[m].get(name) for m in models} for name in sorted(metrics) if tier(name)},
        "coverage": coverage,
    }


def cell_ranks(cells: dict, models: list[str]) -> dict[int, dict[str, list[float]]]:
    """Per tier, each model's rank in every cell where all models have a value."""
    out = {1: {m: [] for m in models}, 2: {m: [] for m in models}, 3: {m: [] for m in models}}
    for panel in cells.values():
        for name, by_model in panel["metrics"].items():
            vals = [by_model[m] for m in models]
            if any(v is None or not math.isfinite(v) for v in vals):
                continue
            x = np.asarray(vals) * (-1 if higher_is_better(name) else 1)
            for m, r in zip(models, evaluate.rank_average(x) + 1):
                out[tier(name)][m].append(float(r))
    return out


def ranking(cells: dict, models: list[str]) -> dict:
    ranks = cell_ranks(cells, models)
    result = {"n_cells": {t: len(ranks[t][models[0]]) for t in ranks}, "models": {m: {} for m in models}}
    for t, by_model in ranks.items():
        if not by_model[models[0]]:
            continue
        scores = np.asarray([math.exp(np.mean(np.log(by_model[m]))) for m in models])
        places = evaluate.rank_average(scores) + 1
        for m, s, p in zip(models, scores, places):
            result["models"][m][f"tier{t}"] = {"avg_rank": float(s), "place": float(p)}
    for m in models:
        result["models"][m]["rank_sum"] = float(sum(v["place"] for k, v in result["models"][m].items() if k.startswith("tier")))
    return result


def coverage_summary(cells: dict, models: list[str]) -> dict:
    """Pooled band coverage over business-daily panels at the FinVerse horizons."""
    out = {}
    for m in models:
        for band in ("90", "80"):
            hits = count = None
            for panel in cells.values():
                if panel["frequency"] != "Business-daily" or band not in panel["coverage"][m]:
                    continue
                h, c = (np.asarray(a) for a in panel["coverage"][m][band])
                hits, count = (h, c) if hits is None else (hits + h, count + c)
            if hits is None:
                continue
            rate = hits / np.maximum(count, 1)
            out.setdefault(m, {})[band] = {
                "nominal": int(band) / 100,
                **{f"h{h}": float(rate[h - 1]) for h in (1, 5, 21, 63, 126, 252)},
                "mean_all_h": float(np.sum(hits) / np.sum(count)),
            }
    return out


def paper_among(models: list[str]) -> dict:
    """Table 7 tier places re-ranked among the given models, plus their sum."""
    out = {m: {} for m in models}
    for t in range(3):
        for m, p in zip(models, evaluate.rank_average(np.asarray([PAPER[m][t] for m in models], float)) + 1):
            out[m][f"tier{t + 1}"] = float(p)
    for m in models:
        out[m]["rank_sum"] = sum(out[m].values())
    return out


def spearman(a, b) -> float | None:
    return evaluate.spearman(np.asarray(a, float), np.asarray(b, float))


def main() -> None:
    arms = sys.argv[1:] or list(ARMS)
    tasks = [(arm, *p) for arm in arms for p in panels(arm)]
    with ProcessPoolExecutor(max_workers=6) as pool:  # the CPU package overheats with more
        done = list(pool.map(score_panel, tasks))
    OUT.mkdir(exist_ok=True)
    rank_path = OUT / "ranking.json"
    summary = json.loads(rank_path.read_text()) if rank_path.exists() else {"arms": {}}
    i = 0
    for arm in arms:
        n = len(panels(arm))
        cells = {name: c for name, c in done[i:i + n] if c}
        i += n
        (OUT / f"scores_{arm}.json").write_text(json.dumps(cells, indent=1))
        models = arm_models(arm)
        overall = ranking(cells, models)
        by_group = {}
        for g in sorted({c["group"] for c in cells.values()}):
            by_group[g] = ranking({k: c for k, c in cells.items() if c["group"] == g}, models)
        summary["arms"][arm] = {
            "models": models,
            "n_panels": len(cells),
            "n_series": sum(c["n_series"] for c in cells.values()),
            "n_windows": sum(c["n_windows"] for c in cells.values()),
            "overall": overall,
            "by_group": by_group,
            "coverage": coverage_summary(cells, models),
            "paper_among": paper_among(models),
        }
    summary["labels"] = LABELS
    summary["paper_table7"] = {m: dict(zip(("tier1", "tier2", "tier3", "rank_sum"), v)) for m, v in PAPER.items()}
    summary["paper_among5"] = paper_among(MODELS)
    summary["spearman_rank_sum"], summary["spearman_tier"] = {}, {"tier1": {}, "tier2": {}, "tier3": {}}
    for models in {tuple(s.get("models", MODELS)) for s in summary["arms"].values()}:
        same = {a: s for a, s in summary["arms"].items() if tuple(s.get("models", MODELS)) == models}
        among = paper_among(list(models))
        sums = {a: [s["overall"]["models"][m]["rank_sum"] for m in models] for a, s in same.items()}
        sums["paper"] = [among[m]["rank_sum"] for m in models]
        names = list(sums)
        summary["spearman_rank_sum"].update({f"{a} vs {b}": spearman(sums[a], sums[b]) for k, a in enumerate(names) for b in names[k + 1:]})
        for t in ("tier1", "tier2", "tier3"):
            places = {a: [s["overall"]["models"][m].get(t, {}).get("place", np.nan) for m in models] for a, s in same.items()}
            places["paper"] = [among[m][t] for m in models]
            summary["spearman_tier"][t].update({f"{a} vs {b}": spearman(places[a], places[b]) for k, a in enumerate(names) for b in names[k + 1:]})
    rank_path.write_text(json.dumps(summary, indent=1))
    for arm in arms:
        o = summary["arms"][arm]["overall"]
        among = summary["arms"][arm]["paper_among"]
        print(f"\n{arm}: cells per tier {o['n_cells']}")
        for m in sorted(summary["arms"][arm]["models"], key=lambda m: o["models"][m]["rank_sum"]):
            r = o["models"][m]
            tiers = "  ".join(f"T{t} #{r[f'tier{t}']['place']:.0f} ({r[f'tier{t}']['avg_rank']:.2f})" for t in (1, 2, 3) if f"tier{t}" in r)
            print(f"  {LABELS[m]:24s} {tiers}  rank sum {r['rank_sum']:.0f}  (paper among these: {among[m]['rank_sum']:.0f})")
    print("\nSpearman of rank sums:", {k: None if v is None else round(v, 2) for k, v in summary["spearman_rank_sum"].items()})

if __name__ == "__main__":
    main()
