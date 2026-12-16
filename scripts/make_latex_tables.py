"""Stage 6: write LaTeX table fragments (tables/*.tex) from outputs/*.csv, so every number in REPORT.tex comes from a file.
Run: cd scripts; python make_latex_tables.py"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT, TAB = ROOT / "outputs", ROOT / "tables"
TAB.mkdir(exist_ok=True)
H = [5, 20, 65, 130, 260]
NM = {"exaone": "EXAONE", "tirex": "TiRex", "chronos": "Chronos-Bolt", "persist": "Persistence",
      "exaone-tirex": "EXAONE $-$ TiRex", "exaone-chronos": "EXAONE $-$ Chronos-Bolt", "exaone-persist": "EXAONE $-$ Persistence"}


def esc(s):
    for a, b in [("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#")]:
        s = str(s).replace(a, b)
    return s


def write(name, text):
    import re
    text = re.sub(r"(?<=[\s\[,(])-(?=\d)", "$-$", text)      # proper minus sign for negative numbers
    (TAB / name).write_text(text)
    print("wrote tables/" + name)


def cell(est, lo, hi, d=3, diff=False):
    star = r"$^{*}$" if diff and (lo > 0 or hi < 0) else ""
    return f"{est:.{d}f}{star}\\,{{\\scriptsize[{lo:.{d}f}, {hi:.{d}f}]}}"


B = pd.read_csv(OUT / "bootstrap_ci.csv")


def ci_table(scope, variant, blocks, caption, label, models_for_diff=True):
    """blocks: list of (metric title, metric key, [model keys]) -> rows"""
    d = B[(B.scope == scope) & (B.variant == variant)]
    lines = [r"\begin{table}[H]\centering\scriptsize", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{ll" + "r" * len(H) + "}", r"\toprule",
             "Metric & Model & " + " & ".join(f"$h={h}$" for h in H) + r" \\", r"\midrule"]
    for ti, (title, key, models) in enumerate(blocks):
        for i, m in enumerate(models):
            row = d[(d.metric == key) & (d.model == m)].set_index("h")
            if row.empty:
                continue
            cells = [cell(row.loc[h].est, row.loc[h].lo, row.loc[h].hi, diff=("-" in m)) for h in H]
            lines.append((esc(title) if i == 0 else "") + " & " + NM.get(m, esc(m)) + " & " + " & ".join(cells) + r" \\")
        if ti < len(blocks) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}}", f"\\caption{{{caption}}}", f"\\label{{{label}}}", r"\end{table}"]
    return "\n".join(lines)


m3 = ["exaone", "tirex", "chronos", "exaone-tirex", "exaone-chronos"]
note = (" Cells show the estimate and, in brackets, the 95\\% block-bootstrap interval; $^{*}$ marks a paired difference whose interval excludes 0.")
write("ci_forward_common.tex", ci_table("common", "forward", [("RelMAE", "relmae", m3), ("Hit rate", "hr", m3), ("IC", "ic", m3)],
      "Identical-window comparison, forward change (base $x(t)$), pooled over datasets. RelMAE $<1$ beats persistence." + note, "tab:ci-forward"))
m4 = ["exaone", "tirex", "chronos", "persist", "exaone-tirex", "exaone-chronos", "exaone-persist"]
write("ci_paper_common.tex", ci_table("common", "paper", [("Hit rate", "hr", m4), ("IC", "ic", m4), ("RelMAE", "relmae", ["exaone", "tirex", "chronos", "exaone-tirex", "exaone-chronos"])],
      "Identical-window comparison, paper-style change (base $x(t-h)$, Eq.~11). Persistence here is the momentum signal." + note, "tab:ci-paper"))
write("ci_calib_common.tex", ci_table("common", "-", [("q10--q90 coverage (nominal 0.80)", "cov10_90", m3), ("Weighted quantile loss", "wql", m3)],
      "Interval coverage and weighted quantile loss on identical windows." + note, "tab:ci-calib"))

# full scope EXAONE
d = B[B.scope == "full"]
def full_row(title, variant, key, model):
    r = d[(d.variant == variant) & (d.metric == key) & (d.model == model)].set_index("h")
    return title + " & " + " & ".join(cell(r.loc[h].est, r.loc[h].lo, r.loc[h].hi, diff=("-" in model)) for h in H) + r" \\"
L = [r"\begin{table}[H]\centering\scriptsize", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{l" + "r" * len(H) + "}", r"\toprule",
     "EXAONE, all windows & " + " & ".join(f"$h={h}$" for h in H) + r" \\", r"\midrule",
     full_row("Forward RelMAE", "forward", "relmae", "exaone"), full_row("Forward hit rate", "forward", "hr", "exaone"),
     full_row("Forward IC", "forward", "ic", "exaone"), r"\midrule",
     full_row("Paper RelMAE", "paper", "relmae", "exaone"), full_row("Paper hit rate", "paper", "hr", "exaone"),
     full_row("Paper IC", "paper", "ic", "exaone"), full_row("Hit rate $-$ persistence", "paper", "hr", "exaone-persist"),
     full_row("IC $-$ persistence", "paper", "ic", "exaone-persist"), r"\midrule"]
for k, t in [("cov25_75", "50\\% interval (q25--q75)"), ("cov10_90", "80\\% interval (q10--q90)"), ("cov5_95", "90\\% interval (q05--q95)"), ("cov1_99", "98\\% interval (q01--q99)")]:
    L.append(full_row(t, "-", k, "exaone"))
L.append(full_row("Weighted quantile loss", "-", "wql", "exaone"))
L += [r"\bottomrule", r"\end{tabular}}",
      "\\caption{EXAONE on all evaluation windows (about 300k forecast rows). Datasets are weighted equally within each horizon. " + note.strip() + "}", r"\label{tab:ci-full}", r"\end{table}"]
write("ci_full.tex", "\n".join(L))

# tier 3
t3 = pd.read_csv(OUT / "bootstrap_tier3.csv")
L = [r"\begin{longtable}{llrrrlr}", r"\caption{Tier-3 style portfolios (top 10\% by signal, equal weight, long only, no costs): Sharpe ratio of the EXAONE signal against the momentum signal and the equal-weight market, with a 95\% block-bootstrap interval on the Sharpe difference. Bold = interval excludes 0.}\label{tab:tier3}\\",
     r"\toprule", r"Dataset & $h$ & Periods & Sharpe EXAONE & Sharpe other & Other & Difference [95\% CI] \\", r"\midrule\endfirsthead",
     r"\toprule", r"Dataset & $h$ & Periods & Sharpe EXAONE & Sharpe other & Other & Difference [95\% CI] \\", r"\midrule\endhead"]
for r in t3.sort_values(["dataset", "other", "h"]).itertuples():
    sig = r.lo > 0 or r.hi < 0
    dd = f"{r.diff:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]"
    dd = f"\\textbf{{{dd}}}" if sig else dd
    L.append(f"{esc(r.dataset)} & {r.h} & {r.n_periods} & {r.sharpe_exaone:.2f} & {r.sharpe_other:.2f} & {esc(r.other.replace('_all', ''))} & {dd} \\\\")
L += [r"\bottomrule", r"\end{longtable}"]
write("tier3.tex", "\n".join(L))

# per-dataset comparison (common windows)
t1 = pd.read_csv(OUT / "compare_tier1.csv"); ic = pd.read_csv(OUT / "compare_ic.csv")
f = t1[t1.variant == "forward"].groupby(["dataset", "model"]).relmae.mean().unstack()
p = ic[ic.variant == "paper"].groupby(["dataset", "model"]).ic.mean().unstack()
L = [r"\begin{table}[H]\centering\scriptsize", r"\begin{tabular}{lrrrrrr}", r"\toprule",
     r" & \multicolumn{3}{c}{Forward RelMAE (mean over $h$)} & \multicolumn{3}{c}{Paper IC (mean over $h$)} \\",
     r"Dataset & EXAONE & TiRex & Chronos-Bolt & EXAONE & TiRex & Chronos-Bolt \\", r"\midrule"]
for ds in f.index:
    L.append(f"{esc(ds)} & {f.loc[ds,'exaone']:.3f} & {f.loc[ds,'tirex']:.3f} & {f.loc[ds,'chronos']:.3f} & {p.loc[ds,'exaone']:.3f} & {p.loc[ds,'tirex']:.3f} & {p.loc[ds,'chronos']:.3f} \\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\caption{Per-dataset comparison on identical windows (means over the five horizons, no intervals). EXAONE has the highest (worst) RelMAE in 10 of 11 datasets; crypto is a tie with Chronos-Bolt at 1.063.}", r"\label{tab:perdataset}", r"\end{table}"]
write("perdataset.tex", "\n".join(L))

# efficiency
e = pd.read_csv(OUT / "claim_tests_efficiency.csv")
L = [r"\begin{table}[H]\centering\scriptsize", r"\begin{tabular}{lrrr}", r"\toprule", r"Test & $x$ & Latency (s) & Peak GPU memory (MB) \\", r"\midrule"]
names = {"B1_context": "Context length $L$ (batch 64, $H=64$)", "B1_batch": "Batch size ($L=365$, $H=64$)", "B2_horizon": "Horizon $H$ (16 series, $L=365$)"}
for t, g in e.groupby("test", sort=False):
    for i, r in enumerate(g.itertuples()):
        L.append((names[t] if i == 0 else "") + f" & {r.x} & {r.seconds:.3f} & {r.peak_mb:.0f} \\\\")
    L.append(r"\midrule")
L[-1] = r"\bottomrule"
L += [r"\end{tabular}", r"\caption{Latency (median of 5 runs) and peak GPU memory of EXAONE Finance on a GTX 1650 (4 GB), real contexts.}", r"\label{tab:eff}", r"\end{table}"]
write("efficiency.tex", "\n".join(L))

# gaps
g = pd.read_csv(OUT / "claim_tests_gaps.csv")
spans = sorted(g.span.unique())
def row(model, col, d=4):
    x = g[g.model == model].set_index("span")[col]
    return " & ".join(f"{x[s]:.{d}f}" for s in spans)
L = [r"\begin{table}[H]\centering\scriptsize", r"\begin{tabular}{l" + "r" * len(spans) + "}", r"\toprule", "Blank span (rows) & " + " & ".join(map(str, spans)) + r" \\", r"\midrule",
     r"\multicolumn{" + str(len(spans) + 1) + r"}{l}{\emph{Mean absolute error of the 20-day return}} \\",
     "EXAONE, NaN passed through & " + row("exaone_nan", "mae_return") + r" \\", "EXAONE, forward-filled first & " + row("exaone_ffill", "mae_return") + r" \\",
     "TiRex, NaN passed through & " + row("tirex_nan", "mae_return") + r" \\", r"\midrule",
     r"\multicolumn{" + str(len(spans) + 1) + r"}{l}{\emph{Mean change of the median forecast vs.\ the full-context forecast, as a share of price}} \\",
     "EXAONE, NaN passed through & " + row("exaone_nan", "rel_shift") + r" \\", "EXAONE, forward-filled first & " + row("exaone_ffill", "rel_shift") + r" \\",
     "TiRex, NaN passed through & " + row("tirex_nan", "rel_shift") + r" \\", r"\bottomrule", r"\end{tabular}",
     r"\caption{Gap test (C1): 521 real windows with fully observed 365-row contexts; one random contiguous span blanked to NaN per window (the last value is always kept); $h=20$. One mask per window; no confidence intervals.}", r"\label{tab:gaps}", r"\end{table}"]
write("gaps.tex", "\n".join(L))

# volatility
v = pd.read_csv(OUT / "claim_tests_vol.csv")
L = [r"\begin{table}[H]\centering\scriptsize", r"\begin{tabular}{llrrrrrr}", r"\toprule", r" & & \multicolumn{3}{c}{Forward RelMAE} & \multicolumn{3}{c}{q10--q90 coverage} \\",
     r"$h$ & Volatility tercile & EXAONE & TiRex & Chronos-Bolt & EXAONE & TiRex & Chronos-Bolt \\", r"\midrule"]
for (h, t), gg in v.groupby(["h", "vol_tercile"], sort=False):
    gg = gg.set_index("model")
    L.append(f"{h} & {t} & " + " & ".join(f"{gg.loc[m,'relmae']:.3f}" for m in ["exaone", "tirex", "chronos"]) + " & " + " & ".join(f"{gg.loc[m,'cov80']:.3f}" for m in ["exaone", "tirex", "chronos"]) + r" \\")
L += [r"\bottomrule", r"\end{tabular}", r"\caption{Error and coverage by trailing 60-row volatility tercile (within dataset and horizon), identical windows.}", r"\label{tab:vol}", r"\end{table}"]
write("vol.tex", "\n".join(L))

# crossing
c = pd.read_csv(OUT / "claim_tests_crossing.csv")
L = [r"\begin{table}[H]\centering\scriptsize", r"\begin{tabular}{lrrr}", r"\toprule", r"Dataset & Rows & Rows with quantile crossing & Smallest gap between adjacent quantiles \\", r"\midrule"]
for r in c.itertuples():
    L.append(f"{esc(r.dataset)} & {r.n:,} & {r.rows_with_crossing} & {r.min_gap:.4g} \\\\")
L += [r"\midrule", f"Total & {c.n.sum():,} & {c.rows_with_crossing.sum()} & \\\\", r"\bottomrule", r"\end{tabular}", r"\caption{Quantile crossing (D1) in every saved EXAONE forecast. A negative gap means a higher quantile level was forecast below a lower one.}", r"\label{tab:cross}", r"\end{table}"]
write("crossing.tex", "\n".join(L))

# published
A = pd.read_csv(OUT / "published_aggregate.csv", index_col=0).head(10)
L = [r"\begin{table}[H]\centering\scriptsize", r"\begin{tabular}{lrrrrrrr}", r"\toprule", r" & \multicolumn{2}{c}{Tier 1 (point)} & \multicolumn{2}{c}{Tier 2 (IC)} & \multicolumn{2}{c}{Tier 3 (portfolio)} & \\",
     r"Model & Place & Avg.\ rank & Place & Avg.\ rank & Place & Avg.\ rank & Rank sum \\", r"\midrule"]
for m, r in A.iterrows():
    L.append(f"{esc(m)} & {int(r.tier1_place)} & {r.tier1_gm:.2f} & {int(r.tier2_place)} & {r.tier2_gm:.2f} & {int(r.tier3_place)} & {r.tier3_gm:.2f} & {int(r.rank_sum)} \\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\caption{LG's published FinVerse results, 45 models, re-aggregated by me: average rank = geometric mean of per-cell ranks (report Eq.~13); place = position by that average; rank sum = sum of the three places. Top 10 shown.}", r"\label{tab:pubagg}", r"\end{table}"]
write("pub_aggregate.tex", "\n".join(L))

W = pd.read_csv(OUT / "published_winrate_exaone.csv").sort_values("win_rate", ascending=False)
L = [r"\begin{longtable}{lrrrr}", r"\caption{Pairwise win rate of EXAONE against every other model on LG's published cells (ties split), with a 95\% interval from resampling the 70 specs. Bold = interval includes 0.5.}\label{tab:winrate}\\",
     r"\toprule", r"Opponent & Size & Win rate & Lower & Upper \\", r"\midrule\endfirsthead", r"\toprule", r"Opponent & Size & Win rate & Lower & Upper \\", r"\midrule\endhead"]
for r in W.itertuples():
    nm = f"\\textbf{{{esc(r.model)}}}" if r.lo <= 0.5 else esc(r.model)
    L.append(f"{nm} & {esc(r.size) if isinstance(r.size, str) and r.size else '--'} & {r.win_rate:.3f} & {r.lo:.3f} & {r.hi:.3f} \\\\")
L += [r"\bottomrule", r"\end{longtable}"]
write("pub_winrate.tex", "\n".join(L))

S = pd.read_csv(OUT / "published_scope_tier.csv")
L = [r"\begin{table}[H]\centering\scriptsize", r"\begin{tabular}{llrrrll}", r"\toprule", r"Scope & Tier & Cells & EXAONE avg.\ rank & EXAONE place & Best model & Best avg.\ rank \\", r"\midrule"]
for r in S.itertuples():
    L.append(f"{esc(r.scope)} & {r.tier[-1]} & {r.n_cells} & {r.exaone_gm:.2f} & {r.exaone_place} & {esc(r.best_model)} & {r.best_gm:.2f} \\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\caption{EXAONE's placement by asset scope and tier on LG's published cells (45 models). The published data has three scopes (Country, Individual, Inter-country), not the four in the report.}", r"\label{tab:scope}", r"\end{table}"]
write("pub_scope.tex", "\n".join(L))

Z = pd.read_csv(OUT / "published_size_vs_rank.csv", index_col=0).dropna(subset=["params_M"])
big = Z[Z.params_M >= 1000]
rob = pd.read_csv(OUT / "published_robustness_exaone.csv", index_col=0).iloc[:, 0]
write("pub_robust.tex", "\n".join([r"\begin{table}[H]\centering\scriptsize", r"\begin{tabular}{lr}", r"\toprule", r"Outcome in a resample of the 70 specs & Share of 2000 draws \\", r"\midrule",
    f"EXAONE places 1st in Tier 1 & {rob['tier1']:.3f} \\\\", f"EXAONE places 1st in Tier 2 & {rob['tier2']:.3f} \\\\", f"EXAONE places 1st in Tier 3 & {rob['tier3']:.3f} \\\\",
    f"EXAONE places 1st in all three tiers & {rob['all3']:.3f} \\\\", f"EXAONE has the lowest rank sum & {rob['rank_sum_1st']:.3f} \\\\", r"\bottomrule", r"\end{tabular}",
    r"\caption{How stable the \#1 position is when the 70 categories (specs) are resampled with replacement and the per-cell ranks are held fixed.}", r"\label{tab:robust}", r"\end{table}"]))

# datasets
sm = pd.read_csv(ROOT / "data" / "processed" / "summary.csv")
L = [r"\begin{table}[H]\centering\scriptsize", r"\begin{tabular}{llrrrr}", r"\toprule", r"Dataset & Source & Series & First date & Rows & Series with non-positive values \\", r"\midrule"]
for r in sm.itertuples():
    src = {"Yahoo Finance (yfinance)": "Yahoo Finance"}.get(r.source, r.source)
    src = "FRED" if src.startswith("FRED") else ("Binance" if src.startswith("Binance") else src)
    L.append(f"{esc(r.dataset)} & {esc(src)} & {r.n_series} & {r.first} & {r.n_rows:,} & {r.series_with_nonpositive} \\\\")
L += [r"\midrule", f"Total & & {sm.n_series.sum()} & & & {sm.series_with_nonpositive.sum()} \\\\", r"\bottomrule", r"\end{tabular}",
      r"\caption{The 11 public daily datasets (processed, data end 2026-11-19). Series with any non-positive value are dropped from the forecasts because ratio-based change targets are undefined for them.}", r"\label{tab:data}", r"\end{table}"]
write("datasets.tex", "\n".join(L))
