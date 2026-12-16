"""Stage 6: checks of the report's rank claims (A1, A4, A5, A6) using LG's OWN published per-cell results for all models
(data/published/models/*/result.json, from the public FinVerse leaderboard Space; see fetch_published.py). This is NOT my own rerun:
the numbers are LG's. I re-aggregate them and test how robust the rankings are. Run: cd scripts; python published_analysis.py
Outputs: outputs/published_*.csv"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PUB = ROOT / "data" / "published" / "models"
OUT = ROOT / "outputs"
KEY = ["tier", "aspect", "scope", "category", "spec", "detail_category", "frequency", "series_id", "metric"]
rng = np.random.default_rng(0)

rows, cfg = [], {}
for d in sorted(PUB.iterdir()):
    r = json.load(open(d / "result.json"))
    rows.append(pd.DataFrame(r["records"], columns=r["rank_record_columns"]))
    cfg[d.name] = json.load(open(d / "config.json"))
R = pd.concat(rows, ignore_index=True)
R["cell"] = R[KEY].astype(str).agg("|".join, axis=1)
models = sorted(R.model.unique())
print("models", len(models), "cells", R.cell.nunique(), "records", len(R))

# --- 1. consistency: are ranks consistent with values? (direction inferred per metric)
def direction(g):
    s = g.groupby("cell").apply(lambda x: x["value"].rank().corr(x["rank"], method="spearman"), include_groups=False)
    return -1 if s.mean() > 0 else 1        # +1: higher value = better (rank 1)
dirs = {m: direction(g) for m, g in R.groupby("metric")}
R["score"] = R.metric.map(dirs) * R["value"]
R["rank_re"] = R.groupby("cell")["score"].rank(ascending=False, method="average")
agree = (np.abs(R.rank_re - R["rank"]) < 1e-6).mean()
print(f"recomputed ranks equal published ranks in {agree:.1%} of records (ties/rounding explain the rest)")

# --- 2. aggregate rank per model per tier: geometric mean of per-cell ranks (report Eq. 13), then placement
def table(df):
    g = df.groupby(["model", "tier"])["rank"].apply(lambda x: np.exp(np.log(x).mean())).unstack()
    place = g.rank(method="min")
    t = pd.concat([g.add_suffix("_gm"), place.add_suffix("_place")], axis=1)
    t["rank_sum"] = place.sum(axis=1)
    return t.sort_values(["rank_sum", "tier1_gm"])
T = table(R)
T.to_csv(OUT / "published_aggregate.csv")
print(T.head(6).round(2).to_string())

# --- 3. A4: pairwise win rate of EXAONE (ties split) over shared cells, and with spec-level bootstrap CI
P = R.pivot(index="cell", columns="model", values="rank")
spec = R.drop_duplicates("cell").set_index("cell").spec.reindex(P.index)
ex = P["exaone-forecast"]
wr = {m: ((ex < P[m]).sum() + 0.5 * (ex == P[m]).sum()) / (P[m].notna() & ex.notna()).sum() for m in models if m != "exaone-forecast"}
specs = spec.unique()
idx_by_spec = {s: np.flatnonzero((spec == s).to_numpy()) for s in specs}
B = 2000
exv, Pv = ex.to_numpy(), P.drop(columns="exaone-forecast").to_numpy()
oth = [m for m in P.columns if m != "exaone-forecast"]
boot = np.zeros((B, len(oth)))
for b in range(B):
    ii = np.concatenate([idx_by_spec[s] for s in rng.choice(specs, len(specs))])
    e, p = exv[ii][:, None], Pv[ii]
    ok = ~np.isnan(p)
    boot[b] = (((e < p) & ok).sum(0) + 0.5 * ((e == p) & ok).sum(0)) / ok.sum(0)
W = pd.DataFrame({"model": oth, "win_rate": [wr[m] for m in oth], "lo": np.percentile(boot, 2.5, 0), "hi": np.percentile(boot, 97.5, 0)})
W["size"] = [cfg[m].get("model_size", "") for m in oth]
W = W.sort_values("win_rate")
W.to_csv(OUT / "published_winrate_exaone.csv", index=False)
print("A4: EXAONE win rate range", W.win_rate.min().round(3), W.win_rate.max().round(3), "| opponents with CI lower bound <= 0.5:",
      list(W[W.lo <= 0.5].model))

# --- 4. robustness of #1: resample specs, recompute per-tier geometric-mean rank and rank sum
tiers = ["tier1", "tier2", "tier3"]
spec_all = R.spec.to_numpy()
wins = {t: 0 for t in tiers}; wins["rank_sum_1st"] = 0; wins["all3"] = 0
rs = []
sub = {m: g for m, g in R.groupby("model")}
Rr = R.assign(lr=np.log(R["rank"]))
agg = Rr.groupby(["spec", "tier", "model"]).lr.agg(["sum", "count"]).reset_index()
for b in range(B):
    pick = pd.Series(rng.choice(specs, len(specs))).value_counts()
    a = agg[agg.spec.isin(pick.index)].copy()
    a["w"] = a.spec.map(pick)
    a["s"] = a["sum"] * a.w; a["c"] = a["count"] * a.w
    g = a.groupby(["model", "tier"])[["s", "c"]].sum()
    gm = (g.s / g.c).unstack()
    pl = gm.rank(method="min")
    best = {t: pl.loc["exaone-forecast", t] == 1 for t in tiers}
    for t in tiers:
        wins[t] += best[t]
    wins["all3"] += all(best.values())
    s = pl.sum(axis=1)
    wins["rank_sum_1st"] += s["exaone-forecast"] == s.min()
    rs.append(s["exaone-forecast"])
rob = pd.Series({k: v / B for k, v in wins.items()})
rob.to_csv(OUT / "published_robustness_exaone.csv", header=["share_of_spec_bootstrap_draws"])
print("A1 robustness (share of 2000 spec-resamples where EXAONE is ...):\n", rob.round(3).to_string(), "\nrank-sum 95% range", np.percentile(rs, [2.5, 97.5]))

# --- 5. A5: EXAONE placement by scope x tier (and by category)
def place(df, by):
    out = []
    for k, d in df.groupby(by):
        g = d.groupby("model")["rank"].apply(lambda x: np.exp(np.log(x).mean()))
        r = g.rank(method="min")
        out.append(dict(zip(by, k if isinstance(k, tuple) else (k,)), n_cells=d.cell.nunique(), exaone_gm=g["exaone-forecast"],
                        exaone_place=int(r["exaone-forecast"]), best_model=g.idxmin(), best_gm=g.min(),
                        percentile=100 * (1 - (r["exaone-forecast"] - 1) / (len(g) - 1))))
    return pd.DataFrame(out)
S = place(R, ["scope", "tier"])
Cc = place(R, ["category", "tier"])
S.to_csv(OUT / "published_scope_tier.csv", index=False); Cc.to_csv(OUT / "published_category_tier.csv", index=False)
print("A5 scope x tier:\n", S.round(2).to_string(index=False))
print("EXAONE top-3 in", int((S.exaone_place <= 3).sum()), "of", len(S), "scope x tier panels;", int((Cc.exaone_place <= 3).sum()), "of", len(Cc), "category x tier panels")

# --- 6. A6: size vs aggregate rank
def params(s):
    m = re.match(r"([\d.]+)\s*([MB])", str(s))
    return float(m.group(1)) * (1 if m.group(2) == "M" else 1000) if m else np.nan
Z = T.copy(); Z["params_M"] = [params(cfg[m].get("model_size", "")) for m in Z.index]
Z.to_csv(OUT / "published_size_vs_rank.csv")
zz = Z.dropna(subset=["params_M"])
from scipy.stats import spearmanr
print("A6: Spearman(size, tier1 geometric-mean rank) =", round(spearmanr(zz.params_M, zz.tier1_gm)[0], 3), "n =", len(zz))
print("billion-scale models:", zz[zz.params_M >= 1000][["params_M", "tier1_place", "tier2_place", "tier3_place"]].round(0).to_string())
