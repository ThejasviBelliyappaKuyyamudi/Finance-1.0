"""Report figures: forecast vs actual per arm (one panel per model) and rank comparison."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common import HERE, LABELS, MODELS  # noqa: E402
from example_windows import EXAMPLES, example  # noqa: E402

FIG = HERE / "results" / "figures"
ARM_TITLE = {"finstress": "FinStressTS (synthetic)", "merged": "Merged generator (synthetic)", "real": "Real data (data_v2)",
             "real2022": "Real equities, 2022", "real2023": "Real data, 2023"}
COLORS = {"exaone": "#c0392b", "chronos2_synth": "#2471a3", "reverso_small": "#7d3c98", "tirex11": "#1e8449", "chronos2": "#d68910"}


def forecast_figure(arm: str) -> None:
    panel, stem, dates, y, o = example(arm)
    w, h = 260, 260
    fig, axes = plt.subplots(1, 5, figsize=(22, 4.2), sharey=True)
    x_ctx, x_fut = np.arange(-w + 1, 1), np.arange(1, h + 1)
    for ax, m in zip(axes, MODELS):
        z = np.load(HERE / "results" / "examples" / f"{arm}__{m}.npz")
        ax.plot(x_ctx, y[o - w + 1:o + 1], color="0.35", lw=1, label="input (260 days)")
        fut = y[o + 1:o + 1 + h]
        ax.plot(x_fut[:len(fut)], fut, color="black", lw=1.2, label="actual")
        ax.plot(x_fut, z["median"], color=COLORS[m], lw=1.6, label="median forecast")
        levels = [round(float(q), 2) for q in z["levels"]]
        for lo, hi, alpha in ((0.05, 0.95, 0.15), (0.1, 0.9, 0.25)):
            if lo in levels and hi in levels:
                ax.fill_between(x_fut, z["quantiles"][levels.index(lo)], z["quantiles"][levels.index(hi)],
                                color=COLORS[m], alpha=alpha, lw=0, label=f"{int(lo * 100)}-{int(hi * 100)}% band")
                break
        ax.axvline(0, color="0.6", ls=":", lw=0.8)
        ax.set_title(LABELS[m], fontsize=11)
        ax.set_xlabel("business days from origin")
        ax.legend(fontsize=7, loc="upper left")
    axes[0].set_ylabel("price")
    fig.suptitle(f"{ARM_TITLE[arm]}: {panel.split('__')[0]} / {stem}, origin {dates[o]}", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / f"forecast_{arm}.png", dpi=130)
    plt.close(fig)


def rank_figure(summary: dict) -> None:
    arms = list(summary["arms"])
    columns = arms + ["paper"]
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.4), sharey=True)
    for ax, key in zip(axes, ("tier1", "tier2", "tier3", "rank_sum")):
        width = 0.8 / len(columns)
        for k, col in enumerate(columns):
            vals = []
            for m in MODELS:
                src = summary["paper_among5"][m] if col == "paper" else summary["arms"][col]["overall"]["models"][m]
                v = src.get(key)
                vals.append(v if key == "rank_sum" or col == "paper" else (v or {}).get("place", np.nan))
            ax.bar(np.arange(len(MODELS)) + (k - (len(columns) - 1) / 2) * width, vals, width,
                   label="paper Table 7 (re-ranked among 5)" if col == "paper" else ARM_TITLE[col])
        ax.set_xticks(np.arange(len(MODELS)), [LABELS[m] for m in MODELS], rotation=25, ha="right", fontsize=9)
        ax.set_title({"tier1": "Tier 1 placement", "tier2": "Tier 2 placement", "tier3": "Tier 3 placement",
                      "rank_sum": "Rank sum (lower is better)"}[key])
    axes[0].set_ylabel("placement among the 5 (1 = best)")
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "rank_comparison.png", dpi=130)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    for arm in EXAMPLES:
        forecast_figure(arm)
    rank_figure(json.loads((HERE / "results" / "ranking.json").read_text()))


if __name__ == "__main__":
    main()
