# Top-5 FinVerse models, zero-shot, on synthetic and real data

**Models:** EXAONE Finance, Chronos-2 (Synthetic), Reverso (Small), TiRex-1.1, Chronos-2 (the top 5 of the EXAONE paper's Table 7)
**Data:** FinStressTS (synthetic), a merged rough-volatility generator (synthetic), and the real FinVerse-style panel `data_v2`
**Scoring:** the paper's 3-tier FinVerse system (Section 5.2, Eq. 13), computed with the metric code of our earlier EXAONE replication

## 1. Summary

- **On our data, EXAONE Finance does not come first. It comes last on two of the three arms.** On real data, EXAONE is #5 of 5 on rank sum (14). On FinStressTS it is also #5 (14), and on the merged generator it ties for #3 (10). The paper ranks it #1 in every tier.
- **TiRex-1.1 is the most consistent model.** It is #1 in Tier 1 (point accuracy) on all three arms, and first or tied first on rank sum on all three.
- **The gaps are small.** On real equities, every model calls the direction of a one-month move correctly about 50–53% of the time, close to a coin flip. A rank of 1 versus 5 often rests on differences in the third decimal.
- **The two synthetic arms agree with each other more than with real data.** The Spearman correlation of rank sums is +0.79 between the two synthetic arms, +0.46 between FinStressTS and real, and +0.21 between merged and real. No arm reproduces the paper's order (Spearman −0.87, −0.56 and −0.40 against Table 7). So these generators, used as test beds, don't predict the paper's real-data ranking. They also only partly predict the ranking on our real data.
- **A different period doesn't make EXAONE first either.** Re-run on US equities in 2022 (a falling market), EXAONE has the best directional hit rates (0.53–0.56 at a month and longer), but it still has the worst error ratio and the most volatile portfolio. It ties for #4 of 5.
- **A full year with FinVerse-style origins gives the same result.** On all real panels with every daily origin in 2023, TiRex-1.1 is #1 in all three tiers and EXAONE is last, the same order as in 2024H1.
- **The EXAONE adapter is verified.** Its median forecasts are identical (zero difference) to the earlier replication, which called LG's own `fc.point` on the same windows. The ranking reflects how EXAONE behaves, not a wiring error.

## 2. What each model takes in and gives out

{MODEL_IO}

No model was trained, fine-tuned or modified. Each runs through its authors' released inference code with released weights.

## 3. Data arms

{DATA_TABLE}

- **FinStressTS** (KDD 2026, MIT licence) has 6 stress cases (GARCH, HAR, heavy tails, regime switching, Hawkes jumps, zero-inflated Poisson jumps) × 5 difficulty levels. Each panel has 50 firms over 2,000 days. Its returns are used exactly as generated and turned into prices with `100 * exp(cumsum r)` on a business-day calendar. Cases 1 (GARCH) and 3 (heavy tails) come out at about 23–30% volatility per day, because of their own settings (idiosyncratic variance 0.04). That makes them far more extreme than real equities.
- **Merged generator** (`top5/generators/merged.py`) is one simulation that combines five mechanisms. It uses rough-Bergomi volatility (Hurst exponent 0.06–0.18, computed by FFT on 78 intraday steps per day) with a leverage effect. It adds market-wide Markov regimes (calm, normal, stress), Hawkes market jumps with a jump-risk premium in the drift, idiosyncratic Poisson jumps, and Student-t shocks with market, group and idiosyncratic factors (5 groups of 10 assets). Daily closes are sampled from the intraday path, and realized variance is saved separately.
- **Real** is `data_v2`, the FinVerse-style panel from our earlier EXAONE replication. It has 67 scored panels across 74 categories; three panels have no observations in the evaluation window.

Stylized facts of daily returns, as the median over series:

{STYLIZED}

The merged generator is close to real equities on volatility clustering and leverage, with heavier tails than real. FinStressTS shows much weaker volatility clustering and thin tails. The real-equity Hurst value comes from the noisy Parkinson high-low estimator, which pulls it down. So the gap to the merged value of 0.14 overstates the real difference.

## 4. Protocol

- **Window and horizon** follow the FinVerse cell for each frequency. For business-daily data that is 260 days of history and 260 days ahead; other frequencies use the same table as the replication.
- **Origins** are one forecast per day inside the evaluation span, the same for every model. All five models are scored on exactly the same series and origins, and a series is scored only if every model forecast it.
- **Evaluation span.** It is shorter than in FinVerse, because TiRex was at first limited to about 20 windows per second on this 8 GB laptop GPU. Real business-daily and daily series use origins whose next date falls in the first half of 2024, so all 260- and 365-step outcomes are known. Lower frequencies use every origin from 2020. Synthetic series use 21 consecutive origins after 1,000 days of history. Origins stay consecutive so that the Tier 3 rebalancing finds a forecast on every rebalancing date.
- **Metrics** come from `exaone-finverse-like/evaluate.py`, unchanged, aggregated exactly as in its `main()`. Tier 1 covers the MASE variants and the hit rates HR, HR′ and HR′′. Tier 2 is the cross-sectional IC. Tier 3 is a top-max(10, 10%) long-only portfolio's return, Sharpe ratio, volatility and maximum drawdown. Everything is scored on the median forecast.
- **Ranking** follows the paper's Eq. 13. A cell is one panel × one metric. In each cell the 5 models are ranked 1–5, with ties averaged. A model's tier score is the geometric mean of its cell ranks, the tiers are placed 1–5, and the three placements add up to the rank sum (lower is better). For synthetic panels, the metric set is the one LG publishes for the Equity OHLCV Close business-daily cell.

## 5. Results

### 5.1 The paper's Table 7, for reference

{PAPER_TABLE}

### 5.2 Real data (`data_v2`)

{TIERS_REAL}

Rank sum by frequency, real data:

{GROUPS_REAL}

On the real equity panel (Equity OHLCV Close, 564 stocks, 69,936 forecasts), the one-month hit rate is between 0.502 and 0.526 for every model. LG publishes 0.515 for EXAONE on the same cell. EXAONE's raw error ratio (MASE, all horizons) is 1.154, against 0.997–1.033 for the others and 1.072 in LG's published value. A value above 1 means it does worse than simply repeating the last price. EXAONE does have the best quarterly IC (0.038), but its one-month IC (0.009) is the lowest. The portfolio Sharpe ratios (about 2.5–3.0 at one-month holding) are high for every model because the first half of 2024 was a strong rising market. They say little about skill.

![Forecast vs actual, real](figures_top5/forecast_real.png)

### 5.3 FinStressTS

{TIERS_FINSTRESS}

Rank sum by FinStressTS case:

{GROUPS_FINSTRESS}

EXAONE does relatively well on the two most extreme cases (GARCH and heavy tails, where Chronos-2 (Synthetic) is best). It is last or near last on the realistic-volatility cases: regime switching, Hawkes jumps and zero-inflated Poisson jumps.

![Forecast vs actual, FinStressTS](figures_top5/forecast_finstress.png)

### 5.4 Merged generator

{TIERS_MERGED}

![Forecast vs actual, merged](figures_top5/forecast_merged.png)

### 5.5 Do the arms agree?

Spearman correlation of model placements between arms, and with the paper's Table 7 re-ranked among these 5 (+1 means the same order, −1 the reverse):

{SPEARMAN}

![Rank comparison](figures_top5/rank_comparison.png)

### 5.6 Period check: real equities in 2022

This section asks whether EXAONE's low place is caused by the 2024H1 window. The same US equity panel is re-run with origins whose next date falls in 2022, a falling market with a rate shock, the opposite of the rising first half of 2024. 559 of the 564 stocks have enough history; all 5 models are scored on the same 139,189 forecasts.

{TIERS_REAL2022}

**The period changes the order, but it does not put EXAONE first.** EXAONE ties for #4 (rank sum 12, with TiRex-1.1). Chronos-2 (Synthetic) and Reverso share #1 (6). The 2022 order is almost unrelated to the 2024H1 real order (Spearman +0.16) and to the paper (0.0). TiRex-1.1 drops from #1 in Tier 1 to #5.

EXAONE's results in 2022 are split:

- **Direction.** It has the best hit rate at most horizons: 0.528 at one month (others 0.487–0.517), 0.546 at a quarter, 0.558 at a half-year and 0.560 at a year. It also has the best quarterly IC (0.040). In 2024H1 its hit rates were in the middle of the pack. This is the part of the paper's claim that does show up here.
- **Size of the move.** Its MASE is still the worst at every horizon (1.175 over all horizons, against 1.019–1.085). So it calls the direction more often but misses by more.
- **Portfolio.** Its top-stock portfolio has the highest volatility (0.38 against 0.29–0.32 at one-month holding) and the deepest drawdowns (−0.27 to −0.31). That places it last in Tier 3. Its forecasts pick out the most volatile stocks, which hurt in a falling year.

So the period explains part of the gap: on direction, EXAONE goes from average in 2024H1 to best in 2022. It does not explain the whole ranking. On a single US equity panel, in either period, the weak error ratio and the risky portfolio keep EXAONE out of first place. The paper's #1 likely also depends on the full FinVerse data, periods and panels, which we cannot reproduce exactly.

### 5.7 FinVerse-style origins over a full year: real data, 2023

FinVerse uses every day from 2020-01-01 as a forecast origin. That is about 1.9 million forecasts per model here, roughly 18 hours on this laptop. As the closest run that fits in about 3 hours, all 67 real panels are re-run with every business-daily and daily origin whose next date falls in 2023 (259,059 new forecasts per model). Lower frequencies keep every origin from 2020, as before. In total that is 5,691 series and 389,221 forecasts per model.

{TIERS_REAL2023}

**A full year gives the same answer as the half-year.** TiRex-1.1 is #1 in all three tiers (rank sum 3), and EXAONE is last (rank sum 14). The order of rank sums is identical to the 2024H1 real arm (Spearman +1.0), and is again close to the reverse of the paper's (−0.40).

On the US equity panel (564 stocks, 140,318 forecasts), EXAONE's one-month hit rate is 0.504, against 0.494–0.521 for the others and 0.515 in LG's published result. Its error ratio (MASE, all horizons) is 1.106, against 0.996–1.052 for the others and 1.072 published. Its one-month IC (0.014) is the best of the five but below LG's 0.054, and its quarterly IC (−0.005) is far below LG's 0.078. Its one-month Sharpe ratio (1.56) is the highest of the five, but so is its volatility (0.20, against 0.16–0.18).

### 5.8 Uncertainty bands (secondary, outside the 3 tiers)

This is the share of real business-daily actual values inside each model's band, pooled over panels. A well-calibrated 90% band holds 90% of outcomes. Reverso has no band.

{COVERAGE}

Chronos-2's 90% band stays close to nominal at every horizon. EXAONE's band is right at 1–5 days but much too narrow beyond a quarter: about 62% coverage at 126 and 252 days.

## 6. What this means for the project

1. **On data like ours, EXAONE's #1 leaderboard position does not carry over.** Paper rank is not a reason to pick it; it needs testing on the target data.
2. **TiRex-1.1 is the safest default** for point and direction accuracy across real data and both generators. Chronos-2 gives the best-calibrated uncertainty.
3. **Synthetic arms aren't a substitute for real-data evaluation.** The two generators agree with each other (+0.79), but each reproduces the real-data ranking only weakly, and the merged one barely at all (+0.21), even though it matches real stylized facts much better than FinStressTS. Matching real statistics doesn't guarantee matching real model rankings. Synthetic data is more useful for stress-testing a chosen model than for choosing between models.

## 7. Limits

- **Evaluation span.** Real origins cover 2024H1 and, separately, calendar 2023 for all panels, plus calendar 2022 for the US equity panel only. FinVerse uses every origin from 2020. Synthetic arms use 21 origins per series. Rankings do change across periods (Section 5.6). 2024H1 was a rising market, which inflates Tier 3 for every model.
- **Small differences.** Many cells differ only in the third decimal, and no significance test is applied, as in the paper's Eq. 13.
- **Possible data leakage.** The real data (2024) may overlap the pre-training data of some models. Their publication dates suggest this is more likely for the later models.
- **TiRex backend.** TiRex ran on its default CUDA (xLSTM kernel) backend. Its forecasts differ from the torch backend by a median of 0.03% and at most 1.7% (bf16 kernels), checked on 1,024 windows. The kernels were built with the CUDA 13.2 toolchain and native sm_89 code (`top5/env.sh`); the model is unchanged.
- **Hardware.** The run was interrupted by repeated hard power-offs of the laptop under load on kernel 7.0.0-44. Every series is cached, and a run resumes only the missing series, so no result mixes partial runs.
- **Cases 1 and 3.** FinStressTS cases 1 and 3 have unrealistically high volatility (about 23–30% per day), as the generator produces them.

## 8. Files

- **Code:** `Project/top5/` contains `common.py`, `models.py`, `exaone_adapter.py`, `run.py`, `score.py`, `figures.py`, `report.py`, and `generators/merged.py`, `finstress_to_prices.py` and `stylized.py`.
- **Results:** `top5/results/ranking.json` and `scores_<arm>.json`, plus the forecast caches in `results/<arm>/<model>/`.
- **Stylized facts:** `top5/data/stylized_facts.json`. Merged-generator parameters: `top5/data/merged_params.json`.
