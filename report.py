"""Build EXAONE_report/Top5_synthetic_vs_real.{md,pdf} from results/ranking.json.

Tables are generated from the result files; the hand-written interpretation is
read from report_findings.md so no number in the tables is typed by hand.
Run with exaone-finverse-like/.plotvenv (has markdown); PDF via headless Chrome.
"""

from __future__ import annotations

import json
import shutil
import subprocess

import markdown

from common import HERE, LABELS, MODELS, PROJECT, REAL_SPAN, SYNTHETIC_ORIGINS

REPORT = PROJECT / "EXAONE_report"
FIGS = REPORT / "figures_top5"
ARM_TITLE = {"finstress": "FinStressTS", "merged": "Merged generator", "real": "Real (data_v2)",
             "real2022": "Real equities, 2022", "real2023": "Real (data_v2), 2023"}

MODEL_IO = """| Model | Checkpoint | Input it accepts | What we feed it | Output |
|---|---|---|---|---|
| EXAONE Finance | LG `exaone_forecast.finance` (released package, untouched venv) | univariate context, any length | last 260 values | 21 quantiles (0.01 ... 0.99) per step, direct |
| Chronos-2 | `amazon/chronos-2` | univariate or multivariate, optional covariates | last 260 values, univariate | 21 quantiles (0.01 ... 0.99) per step |
| Chronos-2 (Synthetic) | `autogluon/chronos-2-synth` (trained on synthetic data only) | same as Chronos-2 | last 260 values, univariate | 13 quantiles (0.01 ... 0.99) per step |
| TiRex-1.1 | `NX-AI/TiRex-1.1-gifteval`, torch backend | univariate context | last 260 values | 9 quantiles (0.1 ... 0.9) + mean per step |
| Reverso (Small) | `reverso_small` checkpoint, `reverso_torch` | univariate, fixed 2048-step context | last 260 values, left-padded with the first value to 2048 (authors' eval code) | point forecast only, 48 steps per autoregressive block |

All five are scored on the median (q50) path, as in the paper; Reverso's point forecast is its median."""


def tier_table(o: dict, paper: dict | None = None) -> str:
    rows = ["| Model | Tier 1 # (avg rank) | Tier 2 # (avg rank) | Tier 3 # (avg rank) | Rank sum |" + (" Paper (among 5) |" if paper else ""),
            "|---|---|---|---|---|" + ("---|" if paper else "")]
    for m in sorted(MODELS, key=lambda m: (o["models"][m]["rank_sum"], o["models"][m].get("tier1", {}).get("place", 9))):
        r = o["models"][m]
        cells = [f"{r[t]['place']:g} ({r[t]['avg_rank']:.2f})" if t in r else "n/a" for t in ("tier1", "tier2", "tier3")]
        extra = f" {paper[m]['rank_sum']:g} |" if paper else ""
        rows.append(f"| {LABELS[m]} | " + " | ".join(cells) + f" | **{r['rank_sum']:g}** |" + extra)
    rows.append(f"\nCells ranked per tier: Tier 1 {o['n_cells']['1']}, Tier 2 {o['n_cells']['2']}, Tier 3 {o['n_cells']['3']}.")
    return "\n".join(rows)


def group_table(groups: dict) -> str:
    rows = ["| Group | " + " | ".join(LABELS[m] for m in MODELS) + " |", "|---|" + "---|" * len(MODELS)]
    for g, o in groups.items():
        rows.append(f"| {g} | " + " | ".join(f"{o['models'][m]['rank_sum']:g}" for m in MODELS) + " |")
    return "\n".join(rows)


def coverage_table(arms: dict) -> str:
    rows = ["| Arm | Model | Band | h=1 | h=5 | h=21 | h=63 | h=126 | h=252 | all steps |", "|---|---|---|---|---|---|---|---|---|---|"]
    for arm, s in arms.items():
        for m in MODELS:
            for band, c in s["coverage"].get(m, {}).items():
                rows.append(f"| {ARM_TITLE[arm]} | {LABELS[m]} | {band}% | " +
                            " | ".join(f"{100 * c[f'h{h}']:.0f}%" for h in (1, 5, 21, 63, 126, 252)) + f" | {100 * c['mean_all_h']:.0f}% |")
    return "\n".join(rows)


def stylized_table(facts: dict) -> str:
    names = {"excess_kurtosis": "Excess kurtosis (fat tails)", "acf_r_1": "ACF of returns, lag 1",
             "acf_abs_1": "ACF of |returns|, lag 1 (vol clustering)", "acf_abs_5": "ACF of |returns|, lag 5",
             "acf_abs_20": "ACF of |returns|, lag 20", "leverage": "corr(r_t, |r_t+1|) (leverage)",
             "ann_vol": "Annualised volatility", "hurst_log_vol": "Hurst of log volatility (roughness)"}
    rows = ["| Fact (median over series) | Real equities | FinStressTS | Merged |", "|---|---|---|---|"]
    for k, label in names.items():
        rows.append(f"| {label} | " + " | ".join(f"{facts[a][k]:.3f}" if k in facts[a] else "n/a" for a in ("real_equities", "finstress", "merged")) + " |")
    rows.append(f"| Series | " + " | ".join(str(facts[a]["n_series"]) for a in ("real_equities", "finstress", "merged")) + " |")
    return "\n".join(rows)


def spearman_table(summary: dict) -> str:
    pairs = list(summary["spearman_rank_sum"])
    rows = ["| Pair | Rank sum | Tier 1 | Tier 2 | Tier 3 |", "|---|---|---|---|---|"]
    fmt = lambda v: "n/a" if v is None else f"{v:+.2f}"
    for p in pairs:
        rows.append(f"| {p} | {fmt(summary['spearman_rank_sum'][p])} | " +
                    " | ".join(fmt(summary["spearman_tier"][t][p]) for t in ("tier1", "tier2", "tier3")) + " |")
    return "\n".join(rows)


def main() -> None:
    summary = json.loads((HERE / "results" / "ranking.json").read_text())
    facts = json.loads((HERE / "data" / "stylized_facts.json").read_text())
    findings = (HERE / "report_findings.md").read_text()
    FIGS.mkdir(parents=True, exist_ok=True)
    for f in (HERE / "results" / "figures").glob("*.png"):
        shutil.copy(f, FIGS / f.name)
    arms = summary["arms"]
    paper = summary["paper_among5"]
    lo, hi = REAL_SPAN["Business-daily"]

    data_rows = ["| Arm | Panels | Series | Forecast windows | Origins per series |", "|---|---|---|---|---|"]
    origin_text = {"finstress": f"{SYNTHETIC_ORIGINS} consecutive days after 1,000 days of history",
                   "merged": f"{SYNTHETIC_ORIGINS} consecutive days after 1,000 days of history",
                   "real": f"business-daily and daily: every day with next date in [{lo}, {hi}); lower frequencies: every origin from 2020",
                   "real2022": "every day with next date in 2022 (Equity OHLCV Close only)",
                   "real2023": "business-daily and daily: every day with next date in 2023; lower frequencies: every origin from 2020"}
    for arm, s in arms.items():
        data_rows.append(f"| {ARM_TITLE[arm]} | {s['n_panels']} | {s['n_series']:,} | {s['n_windows']:,} | {origin_text[arm]} |")

    paper_rows = ["| Model | Tier 1 # | Tier 2 # | Tier 3 # | Rank sum (of 44) | Re-ranked among these 5: T1 / T2 / T3, sum |", "|---|---|---|---|---|---|"]
    for m in MODELS:
        p, a = summary["paper_table7"][m], paper[m]
        paper_rows.append(f"| {LABELS[m]} | {p['tier1']} | {p['tier2']} | {p['tier3']} | {p['rank_sum']} | "
                          f"{a['tier1']:g} / {a['tier2']:g} / {a['tier3']:g}, **{a['rank_sum']:g}** |")

    md = findings.format(
        MODEL_IO=MODEL_IO,
        DATA_TABLE="\n".join(data_rows),
        STYLIZED=stylized_table(facts),
        PAPER_TABLE="\n".join(paper_rows),
        **{f"TIERS_{arm.upper()}": tier_table(s["overall"], paper) for arm, s in arms.items()},
        GROUPS_FINSTRESS=group_table(arms["finstress"]["by_group"]) if "finstress" in arms else "",
        GROUPS_REAL=group_table(arms["real"]["by_group"]) if "real" in arms else "",
        SPEARMAN=spearman_table(summary),
        COVERAGE=coverage_table(arms),
    )
    (REPORT / "Top5_synthetic_vs_real.md").write_text(md)
    css = """@page { size: A4; margin: 16mm; }
body{font-family:'DejaVu Sans',Arial,sans-serif;font-size:10pt;line-height:1.38;color:#222;}
h1{font-size:17pt;color:#1f3b63;text-align:center;margin-bottom:4px}
h2{font-size:13pt;color:#1f3b63;border-bottom:1px solid #1f3b63;padding-bottom:2px;margin-top:16px}
h3{font-size:11pt;color:#2d5486}
table{border-collapse:collapse;width:100%;margin:6px 0;font-size:8.6pt}
th,td{border:1px solid #bbb;padding:3px 5px;text-align:left;vertical-align:top}
th{background:#e8eef6}
img{max-width:100%;display:block;margin:6px auto}
code{font-size:8.8pt;background:#f3f3f3;padding:0 2px}"""
    body = markdown.markdown(md, extensions=["tables", "fenced_code", "sane_lists", "smarty"])
    html = REPORT / "Top5_synthetic_vs_real.html"
    html.write_text(f"<html><head><meta charset='utf-8'><style>{css}</style></head><body>{body}</body></html>")
    subprocess.run(["google-chrome", "--headless", "--disable-gpu", "--no-sandbox", "--no-pdf-header-footer",
                    f"--print-to-pdf={REPORT / 'Top5_synthetic_vs_real.pdf'}", f"file://{html}"], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    html.unlink()
    print("wrote", REPORT / "Top5_synthetic_vs_real.pdf")


if __name__ == "__main__":
    main()
