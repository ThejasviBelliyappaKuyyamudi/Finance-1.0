# EXAONE Finance 1.0: independent test of the technical report's claims

Report: arXiv 2609.04239. Claims list: `claims.md` (A accuracy, B efficiency, C robustness, D probabilistic). Reproduce: `README_REPRODUCE.md`.
All numbers below come from files in `outputs/`; file names are given per section. CIs are 95% block-bootstrap intervals
(`outputs/bootstrap_ci.csv`, `bootstrap_tier3.csv`: resampling unit = origin month, circular blocks of ceil(h/21) months, 2000 draws).

## Bottom line

On my public-data panel, EXAONE Finance runs well (fast, small memory, no NaN outputs, gaps tolerated), but it does **not** show the
accuracy leadership the report claims, and its quantiles are **too narrow** beyond a one-week horizon.
- Versus the two baselines I could run (TiRex, Chronos-Bolt-base) on identical windows, EXAONE has **worse** point error at every horizon
  (RelMAE worse than TiRex by 0.04 to 0.18, CIs exclude 0), a hit rate of about 0.50 on forward change, and forward IC near 0 (like the baselines).
- The paper-style change target (Eq. 11, base x(t-h)) mostly contains known history: plain momentum scores IC 0.59 to 0.67 and hit rate 0.72 to 0.77,
  and EXAONE is **below** momentum on both (IC gap -0.07 to -0.19, CIs exclude 0).
- I can't test the headline "#1 of 44 models" at all: FinVerse data and 41 of the 44 models are unavailable to me.

| Verdict | Claims |
|---|---|
| Contradicted (on my setup) | A1, A2, A5, D2 (beyond h=5) |
| Not supported / inconclusive | A3, A6, C3 (skill sense), C4 |
| Supported | B1 (weakly), B2, B3 (param count), C1, C6, D1 (shape; rare crossings found) |
| Partly | C2, B4 (numbers only, no paper figure) |
| Can't test | A4, A7, A8, C5, D3 |

## Where my setup differs from the authors' (and how that could change the results)

| Item | Authors (FinVerse / report) | Mine | Possible effect |
|---|---|---|---|
| Data | 116,897 series, 60,232 targets, FRED, EIA, others; not public yet | 761 public daily series, 11 datasets, 2020-01 to 2026-11, S&P 500 current list | Different assets and regime; my sample is one 2020-26 path, mostly rising equities. Rank claims untestable. |
| Frequency | D, BD, W, M, Q, A | Daily only (your decision) | Weekly to annual claims untested. |
| Context | FinVerse D 365 / report Table 5 daily L=260 (they differ) | 365; 260 as a sensitivity check | Tiny: RelMAE 1.123 (260) vs 1.139 (365). |
| Horizons | 1w, 1m, 1q, 1h, 1y | h = 5, 20, 65, 130, 260 rows | Same as Table 5 daily. |
| Origins | Stride not stated | First row of each month from 2020-01 (<= 83) | Origins overlap for h > 21; handled by block bootstrap. |
| Tier 1 metric | RelMAE-type (MAE / naive MAE) [from a model summary of FinVerse, not verbatim]; plain MASE in the report | RelMAE vs persistence on the change; HR; no MASE/dHR/d2HR | If their naive is different (e.g. seasonal), levels shift; ordering between models should not. |
| Change target | Eq. 11, base x(t-p) | Both: "paper" (base x(t-h)) and "forward" (base x(t)) | Paper variant includes h known rows; flatters every model, momentum most. |
| Tier 2 / 3 | Spearman by asset subgroup; top 10% long-only, hold, all offsets | IC per origin per dataset (>= 10 series); top 10% (min 10), monthly origins, no costs, Sharpe without rf, datasets with >= 30 series | Fine details differ; no baselines run in Tier 3. |
| Baselines | 43 models | TiRex (`NX-AI/TiRex`, v1.1 not verified), Chronos-Bolt-base; on a subset (every 2nd origin, 50 random S&P stocks) | Subset noise handled by the bootstrap; two baselines only. Both may have seen 2015-2025 market data in pretraining (EXAONE's corpus is synthetic per the paper), which would advantage them on the overlap. |
| Missing data | Not stated | Origin kept if >= 90% of context observed and last value observed; NaN passed through; no fill | Affects only the few series with gaps. |

Other caveats: survivorship bias (current S&P list); Yahoo futures are not roll-adjusted; unadjusted closes (no dividends); no costs;
single regime; the baseline comparison has 38 to 42 origin months, so differences of a few hundredths are inside the noise (see CIs).

## A. Accuracy

Common-window comparison (EXAONE / TiRex / Chronos-Bolt), pooled over datasets, forward variant, `outputs/bootstrap_ci.csv`:

| h | RelMAE EXAONE | RelMAE TiRex | RelMAE Chronos | EXAONE - TiRex [CI] | HR EXAONE [CI] |
|---|---|---|---|---|---|
| 5 | 1.069 | 1.026 | 1.074 | +0.042 [0.020, 0.068] | 0.494 [0.472, 0.518] |
| 20 | 1.113 | 1.035 | 1.069 | +0.078 [0.040, 0.120] | 0.496 [0.470, 0.521] |
| 65 | 1.202 | 1.043 | 1.074 | +0.158 [0.067, 0.293] | 0.509 [0.483, 0.539] |
| 130 | 1.216 | 1.033 | 1.022 | +0.183 [0.122, 0.273] | 0.482 [0.434, 0.531] |
| 260 | 1.095 | 0.998 | 0.989 | +0.097 [0.064, 0.138] | 0.504 [0.482, 0.525] |

RelMAE below 1 beats persistence. Only Chronos-Bolt at h=260 comes close to 1; none of the three clearly beats persistence on this panel.

**A1 (#1 of 44 in Tier 1): contradicted on my setup, exact claim untestable.** EXAONE is the worst of the three models at every horizon
(CIs vs TiRex exclude 0 at all five horizons; vs Chronos-Bolt at h=65, 130, 260 and borderline at h=20). It is best of the three in 3 of 55 dataset x horizon cells and
last in 10 of 11 datasets (tied for second in crypto). The forward hit rate is a coin flip (0.48 to 0.51, all CIs contain 0.5) for EXAONE, and 0.51 to 0.52 (TiRex) and 0.48 to 0.55 (Chronos-Bolt).
Paper variant HR: EXAONE 0.68 to 0.72 vs persistence/momentum 0.72 to 0.77 (EXAONE minus persistence -0.02 to -0.07, all CIs exclude 0).
Weights on the other side: my metric definition may differ from LG's, and the baselines may have seen the same market period in pretraining.

**A2 (#1 in Tier 2, IC): contradicted on my setup.** Paper-variant IC: EXAONE 0.46 to 0.56, TiRex 0.56 to 0.60, Chronos-Bolt 0.53 to 0.61, persistence (momentum) 0.59 to 0.67.
EXAONE minus TiRex: -0.04 (h=5), -0.09, -0.11, -0.13, -0.03 (h=260), all CIs exclude 0. The forward IC, which excludes known history, is about 0 for all models
(EXAONE -0.008 to 0.052; the only EXAONE CIs excluding 0 in the common set are h=65 [0.023, 0.081] and h=260 [0.016, 0.061]; TiRex h=260 0.045 [0.016, 0.079]).
So any IC level near 0.5 is mainly the known past.

**A3 (#1 in Tier 3, top-10% portfolio): not supported / inconclusive.** Sharpe differences vs momentum and vs equal-weight (3 datasets with >= 30 series x 5 horizons = 30 comparisons,
`outputs/bootstrap_tier3.csv`): only 4 CIs exclude 0 (expected by chance at 95%: about 1.5): EXAONE better than equal-weight in sp500 h=5 (+1.10 [0.17, 2.09]) and crypto h=260 (+0.11 [0.03, 0.45]);
vs momentum, worse in sp500 h=260 (-0.15 [-0.32, -0.06]) and better in crypto h=260 (+0.07 [0.01, 0.20]). EXAONE's portfolio behaves like momentum (e.g. sp500 h=5 Sharpe 2.53 vs momentum 2.60 vs equal-weight 1.42).
I did not run Tier 3 for TiRex or Chronos-Bolt, so no comparison to other foundation models. Costs, K and rebalancing rules were my choices.

**A4 (rank sum 3, win rate > 0.5 vs all 43): can't test** (needs the 44 models and FinVerse). In my 3-model head-to-head EXAONE does not beat TiRex or Chronos-Bolt on point error (A1).

**A5 (top-3 in 10 of 11 scope x tier panels): contradicted by analogy only.** Scope analogues by RelMAE (forward, mean over horizons, EXAONE vs TiRex vs Chronos): single stocks 1.112 / 1.004 / 1.030,
sector ETFs 1.136 / 0.987 / 1.023, indices 1.141 / 1.046 / 1.053, country ETFs 1.123 / 1.013 / 1.036. EXAONE is third in all four.

**A6 (beats billion-scale models with 202M params; larger does not reliably help): not supported, partly untestable.** I can't run billion-scale models on 4 GB.
Against the two I could run, EXAONE (202M) is worse than TiRex (141 MB checkpoint, so roughly 35M params; count not verified) and than Chronos-Bolt-base (821 MB checkpoint, roughly 205M).
"Larger does not reliably help" is consistent with this, but "EXAONE beats larger models" is not shown.

**A7 (synthetic-only pretraining, transfers to real data): can't test provenance.** Transfer is real in a weak sense: at h=5 EXAONE's error is within 7% of persistence and its q10-q90 coverage is 0.78 (nominal 0.80).
It does not transfer to skill beyond persistence (A1, A2).

**A8 (forecast plots track truth better than Chronos-2 (Synthetic)): not tested.** Chronos-2 (Synthetic) was not run. Plot `04b_quantile_bands_vs_baselines.png` (AAPL, h=20, 41 origins) shows
all three models tracking similarly; q10-q90 covers 71% (EXAONE), 68% (TiRex), 59% (Chronos-Bolt); one stock, anecdotal.

## B. Efficiency (GTX 1650 4 GB, `outputs/claim_tests_efficiency.csv`, real contexts, median of 5 runs)

**B1 (cost linear in length and variates): supported, weakly.** Latency vs batch of independent series (1 to 378): log-log slope 0.90, linear R^2 = 1.000 (0.024 s for 1 series, 0.77 s for 64, 4.6 s for 378).
Latency vs context length L = 64 to 512 at batch 64: essentially flat (0.742 s to 0.768 s, log-log slope 0.02); peak memory 885 MB at every L. So cost is no worse than linear in L, but the L range is only 8x and the dependence is
too small to confirm linearity. "Variates" here means separate series; grouped multi-variate channels were not exercised (see C5).

**B2 (one forward pass for the whole horizon, up to 2048): supported.** H = 16 to 2048 all run (H=2048 uses 901 MB); latency grows from 0.17 s to 0.84 s (about 0.16 s fixed + 0.33 ms per extra step, linear R^2 = 1.000,
i.e. linear in the number of output patches), with no autoregressive blow-up. The wrapper makes a single `self.model(...)` call per batch (`forecaster.py`).

**B3 (202M parameters, Pareto frontier of size vs accuracy): param count supported (`model_spec.md`); the Pareto claim is not supported** on my data, since a smaller model (TiRex) is more accurate.

**B4 (no numbers in the report): n/a.** My numbers: EXAONE about 0.015 s per window (batch 64, H=260) vs TiRex 0.125 and Chronos-Bolt 0.2 on the same GPU (different batching; Chronos-Bolt is autoregressive beyond 64 steps), so EXAONE is roughly 8 to 13 times faster here.

## C. Robustness

**C1 (robust to contiguous missing spans): supported.** 521 real windows with fully observed 365-row contexts, one random contiguous span blanked to NaN (last value kept), h=20, `claim_tests_gaps.csv`. Mean absolute error of the 20-day return:

| Span (rows) | 0 | 5 | 20 | 60 | 120 | 240 |
|---|---|---|---|---|---|---|
| EXAONE, NaN passed through | 0.0667 | 0.0667 | 0.0668 | 0.0654 | 0.0680 | 0.0720 |
| EXAONE, forward-fill first | 0.0667 | 0.0666 | 0.0676 | 0.0663 | 0.0662 | 0.0720 |
| TiRex, NaN passed through | 0.0642 | 0.0650 | 0.0642 | 0.0651 | 0.0639 | 0.0652 |

EXAONE's error is unchanged up to 120 blank rows (+2%) and rises 8% at 240; passing NaN is as good as forward-filling. However its median forecast moves more than TiRex's
(mean |change| as a share of price: EXAONE 0.5%, 0.9%, 1.8%, 2.9%, 4.4% vs TiRex 0.6%, 0.6%, 0.9%, 1.2%, 1.9% for the five spans). One mask per window, no CIs computed; wiggles of about 0.001 (e.g. span 60 below span 0) show the noise level.

**C2 (natural missingness): partly.** Contexts with genuine gaps (e.g. ^GSPC 14/365 NaN, DGS10 16/365 in `02_processed_vs_raw.png`) produced finite forecasts: 0 NaN output rows in 520,025. I did not separate accuracy by missingness.

**C3 (zero-shot across asset classes): supported only in the weak sense.** Finite, sensible forecasts for all 11 datasets, but no skill over persistence in any class (forward RelMAE: crypto 1.063, sp500 1.112, country ETF 1.123, FRED 1.269, bond ETF 1.188).

**C4 (arcsinh gives robustness to heavy tails): not supported; no ablation possible** (weights trained with arcsinh on). By trailing 60-row volatility tercile (`claim_tests_vol.csv`), EXAONE's RelMAE rises with volatility
(h=65: 1.10, 1.16, 1.23) and its gap to TiRex widens in the high tercile at h=65 (EXAONE 1.230 vs TiRex 1.042; at low volatility 1.101 vs 1.030). No evidence of special robustness; coverage also stays too narrow in every tercile (h=20 q10-q90 0.66 to 0.71).

**C5 (grouped / multichannel): can't test.** The released checkpoint was not trained with grouping (README); I did not run it.

**C6 (max context 512): supported.** Prepending 88 very different values to a 512-value series changes the output by exactly 0.0.

## D. Probabilistic

**D1 (21 quantiles, 0.01 to 0.99): supported for shape and levels; quantile crossing exists but is rare.** Output is (n, 21, H) with levels asserted in `run_inference.py`.
Crossings occur in 79 of 520,025 saved forecast rows (0.015%): 75 of 18,065 FRED rows (0.4%), 2 of 203,435 S&P rows, 2 in the showcase trajectories; none elsewhere. Largest violation -0.21 (price units, S&P).
(This corrects the Stage 3 note "quantiles monotone", which came from a small check.) The report does not claim non-crossing.

**D2 ("accurate and well calibrated"): contradicted beyond h=5.** EXAONE, all windows (`bootstrap_ci.csv`, scope full; coverage of central interval, nominal in brackets):

| h | 50% interval | 80% | 90% | 98% |
|---|---|---|---|---|
| 5 | 0.480 [0.451, 0.507] | 0.783 [0.752, 0.812] | 0.883 [0.854, 0.907] | 0.969 [0.949, 0.984] |
| 20 | 0.406 | 0.700 [0.672, 0.726] | 0.824 | 0.951 |
| 65 | 0.335 | 0.599 [0.557, 0.639] | 0.726 | 0.891 |
| 130 | 0.294 | 0.524 [0.465, 0.583] | 0.640 | 0.826 |
| 260 | 0.300 | 0.522 [0.455, 0.597] | 0.629 | 0.821 |

At h=5 the intervals are close to nominal; at longer horizons they cover about half to 70% of what they should. The baselines are also too narrow (q10-q90 coverage TiRex 0.76 / 0.72 / 0.64 / 0.63 / 0.57,
Chronos-Bolt 0.76 / 0.68 / 0.68 / 0.54 / 0.31), so this is a field-wide weakness, but EXAONE is below TiRex at h=20 to 260 (differences -0.04 to -0.12, CIs exclude 0).
Weighted quantile loss (lower is better) is level with the baselines at h=5, 20 and worse at h >= 65 (EXAONE - TiRex +0.005 [0.003, 0.008] at h=65, +0.012 [0.008, 0.017] at h=130).
Also, the median is biased at long horizons in this sample: at 1y only 37.5% of outcomes fell below q50 (2020-26 was a rising market). Plots: `05a`, `05b`, `05c`.

**D3 (trained with pinball loss on all 21 quantiles): can't test** (training detail).

## Notes on how to read this

- Contradicted means: on my panel and metrics, with 95% CIs excluding "no difference" in the claim's direction. It does not show that the authors' benchmark numbers are wrong; their data and 41 of 43 baselines are not available.
- The strongest finding does not depend on the metric choice: the paper-style target is dominated by known history, so momentum beats EXAONE on it, and on forward change nobody (EXAONE included) beats a coin flip by a meaningful margin.
- Not done: Tier 3 for baselines; weekly to annual frequencies; Chronos-2, TimesFM-2.5; accuracy split by missingness; CIs for the gap test.
