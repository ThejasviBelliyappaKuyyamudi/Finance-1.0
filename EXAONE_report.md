# EXAONE Finance 1.0: public rerun of the FinVerse protocol

Group project, *Time-Series Foundation Models for Financial Forecasting*, weeks 1–4.
Report date: 21 November 2026.

## 1. Summary

We scored the released EXAONE Finance checkpoint, unmodified, on a public dataset built in the shape of FinVerse, and set every score next to the cell LG published. There is no ranking.

On 69 of the 70 evaluated FinVerse categories, 5,735 series and 1,912,826 forecasts, hit rate and error ratio reach the same conclusion as LG about 80% of the time. Hit rates sit 2.4 points lower at the median. Error ratios sit 0.7% higher. Both sides beat a no-change forecast on 55% of the error-ratio cells.

The cross-sectional ranking signal on stocks and ETFs does not match. LG's one-month information coefficient is 0.054 on stocks and 0.079 on ETFs. Ours is 0.006 and −0.012.

This is not the FinVerse dataset. FinVerse is unreleased. One published cell, quarterly financial flows, had no usable public series. Stocks are 584 series against FinVerse's 6,143, and ETFs are 217 against 5,107. The macro and fixed-income categories match FinVerse's series counts.

A separate, smaller test, the same 20-day protocol as `summary.md`, is in Section 6. On 22,300 forecasts the median forecast loses to a no-change forecast, the 90% band covers 87.2%, and telling the model which assets belong together does not help.

## 2. What EXAONE Finance is

| Item | Value |
|---|---|
| Paper | S. Lee et al., *EXAONE Finance 1.0* (2026), [arXiv:2609.04239](https://arxiv.org/abs/2609.04239) |
| Code | Official repository, commit `1ef132e` (21 Oct 2026), used unmodified. BSD-3 |
| Weights | `LG-AI-Research/EXAONE-Finance-1.0`. Non-commercial licence |
| Size | About 202 million parameters. 12 blocks, width 1,024, feed-forward width 4,096 |
| Mixing | No attention. Time is a causal convolution (512 channels, kernel 7, 2 layers). Series are a group-aware pooling MLP (width 512, up to 16 groups) |
| Context | Up to 512 observations, patches of 16 |
| Horizon | Up to 2,048 steps, one forward pass |
| Normalisation | Per-series instance normalisation, then arcsinh. Inputs stay in natural units |
| Training data | Synthetic, according to the paper |
| Output | 21 quantiles: 0.01, 0.05, 0.10, …, 0.95, 0.99. The point forecast is the median |

```python
from exaone_forecast.finance import from_pretrained

fc = from_pretrained(device="cuda:0")
median = fc.point(list_of_histories, horizon=260)   # (n, 260)
```

The public `point` call gives every series its own group. The repository and its environment were not changed. Scripts live in `exaone-finverse-like/` and call only `from_pretrained` and `point`.

Environment: Python 3.12, PyTorch 2.14.1 (CUDA 13.0), transformers 5.23.0, NumPy 2.5.5, NVIDIA RTX 3000 Ada, 8 GB.

## 3. The dataset

FinVerse (J. Lee et al., 2026, arXiv:2608.03259) evaluates 60,232 of 116,897 series from 1 January 2020, in 10 categories and 67 detail categories. The paper says it is built from public sources such as FRED and the US EIA, and that the dataset will be released on acceptance. It is not on Hugging Face. LG's published EXAONE file has one aggregate cell per detail category, frequency, and metric: 70 category–frequency pairs.

`data_v2/` rebuilds those 70 pairs from the same kinds of sources. Each folder is named `<detail category>__<frequency>`, the names in LG's file. Each CSV is `date,value`, from 1 January 2010 where the source allows.

| Source | What it supplies |
|---|---|
| FRED | Fixed income, US macro, FX, commodity spot, money-market rates |
| US EIA weekly petroleum stocks | Inventory Stock, 7 series, the FinVerse count |
| Yahoo Finance | Equities, ETFs, futures, crypto, equity and country indices |
| SEC EDGAR company facts | Quarterly revenue, income, EPS, balance sheet, cash flow |

Macro, rates, inventories, and the small market panels match the series counts in FinVerse Appendix Table 5. The individual-instrument panels are a slice of that table, because the public download was capped:

| Category | Ours | FinVerse Table 5 |
|---|---:|---:|
| Equity OHLCV Close | 584 | 6,143 |
| ETF OHLCV Close | 217 | 5,107 |
| Crypto Pair Close (Top 100) | 96 | 100 |
| Future Front | 26 | 27 |
| FX Pair, Country Index, US Equity Index | 21, 20, 9 | 21, 20, 9 |
| Revenue / Net Income / EPS Diluted | 362 / 396 / 410 | 3,677 / 4,357 / 4,166 |
| Inflation, Labor, Industrial Production by Industry | 10, 14, 28 | 10, 14, 28 |
| Inventory Stock (weekly) | 7 | 7 |

Quarterly financial flows is the missing cell. The FRED candidates for that one FinVerse series did not yield a file that could be scored.

Prices are closing prices without dividends. Fundamentals are calendar-quarter values from SEC frames. A missing quarterly flow is the year-to-date figure minus the prior year-to-date figure.

## 4. The protocol

This is the FinVerse protocol (paper Section 3.3 and Appendix C), applied to `data_v2/`.

- Evaluation starts 1 January 2020. Every later observation is a forecast origin.
- History length equals the prediction length: 260 business-daily, 365 daily, 52 weekly, 12 monthly, 4 quarterly. Annual series use 4 observations of history and a 1-step forecast, which is FinVerse's minimum lookback and prediction length for annual data.
- A category's score is the mean of its per-series scores, then set next to LG's cell with the same name.
- Step sizes follow the paper's steps per year: 252 business-daily, 365 daily, 52 weekly, 12 monthly, 4 quarterly, 1 annual. Week, month, quarter, half-year, and year are 5, 21, 63, 126, and 252 business days.

| Family | Question | Same conclusion means |
|---|---|---|
| Hit rate | Was the change in the right direction? | Both above 0.5, or both at or below 0.5 |
| Error ratio | Is the error smaller than a no-change forecast? | Both below 1, or both at or above 1 |
| IC | Do the forecasts rank assets in the right order? | Both positive, or both at or below 0 |

Portfolio return, Sharpe, drawdown, and volatility are scored with FinVerse's top-decile rule (at least 10 names) and are listed in `comparison_v2.json`. They are not given a pass or fail, because the paper defines no cutoff.

Crypto percentage-change error ratios are left out of the error-ratio totals. LG's values run from about 30 to several hundred and ours sit near 1, which is what a near-zero price in the denominator does. The raw error ratio `mase_pct0` for crypto is kept.

## 5. Results against LG's published cells

![LG against our cells](figures/fig13_paper_vs_ours.png)

*Figure 13. Each point is one published metric on one category. The dashed line is exact agreement. The grey cross is a coin flip for hit rate and a no-change forecast for the error ratio.*

| Family | Cells | Same conclusion | Same conclusion when LG is clearly off the cutoff | Within a set tolerance | Median gap (ours − LG) | Order correlation |
|---|---:|---:|---:|---:|---:|---:|
| Hit rate | 775 | 81% | 85% of 588 cells more than 5 points from 0.5 | 55% within 0.05 | −0.024 | 0.74 |
| Error ratio | 932 | 80% | 85% of 662 cells more than 0.10 from 1 | 70% within 20% of LG's value | +0.007 | 0.74 |
| IC | 69 | 75% | 77% of 65 cells more than 0.02 from 0 | 45% within 0.05 | +0.020 | 0.69 |

LG's hit rate is above a coin flip on 83% of cells. Ours is above a coin flip on 74%. Both error-ratio sets beat no-change on 55% of cells.*

### 5.1 Market prices

| Category | Series | Hit rate, 1 month, LG / ours | Error ratio, all steps, LG / ours | IC, 1 month, LG / ours | IC, 1 year, LG / ours |
|---|---:|---|---|---|---|
| Stocks | 584 | 0.515 / 0.510 | 1.072 / 1.130 | 0.054 / 0.006 | 0.103 / −0.003 |
| ETFs | 217 | 0.553 / 0.495 | 1.050 / 1.198 | 0.079 / −0.012 | 0.114 / −0.094 |
| FX | 21 | 0.517 / 0.488 | 1.112 / 1.192 | 0.039 / −0.003 | −0.099 / 0.070 |
| Country indices | 20 | 0.548 / 0.526 | 1.035 / 1.107 | 0.058 / 0.019 | 0.025 / −0.025 |
| Futures | 26 | 0.516 / 0.509 | 1.105 / 1.167 | −0.002 / 0.013 | −0.085 / −0.008 |
| Crypto, level error | 96 | 0.511 / 0.500 | 1.004 / 0.981 | 0.044 / 0.022 | 0.136 / 0.086 |

On stocks, direction and the "does not beat no-change" conclusion match. The ranking signal does not: LG's year-ahead IC is 0.103 and ours is −0.003. ETFs are the largest market disagreement. LG is above a coin flip at one month (0.553) and we are at 0.495, and every ETF IC we score is negative where LG's is positive.

![Hit rate by category](figures/fig14_hit_rate_bars.png)

*Figure 14. Hit rate by category. The dashed line is a coin flip. The left panel is one month ahead. The right panel is one quarter ahead and includes the fundamental series from Section 5.2.*

![Information coefficient by category](figures/fig16_ic_bars.png)

*Figure 16. Information coefficient. The dashed line is zero, which is no ranking skill. Market prices are one month ahead. Company fundamentals are one quarter ahead.*

### 5.2 Macro, rates, and fundamentals

| Category | Series | Hit rate, LG / ours | Error ratio, all steps, LG / ours |
|---|---:|---|---|
| Inflation, 1 month | 10 | 0.776 / 0.801 | 0.787 / 0.720 |
| Labor, 1 month | 14 | 0.569 / 0.560 | 1.041 / 0.929 |
| Activity, 1 month | 10 | 0.626 / 0.538 | 1.116 / 1.138 |
| GDP, 1 quarter | 2 | 0.740 / 0.593 | 1.255 / 1.044 |
| Implied volatility, 1 month | 9 | 0.540 / 0.594 | 0.975 / 1.045 |
| Treasury yields, 1 month | 11 | 0.539 / 0.494 | 1.090 / 1.261 |

Inflation is the clean match. Both are far above a coin flip, and both beat no-change, ours by more (0.72 against LG's 0.79). GDP is two series and 54 origins, so the 0.74 against 0.59 hit rate is a thin comparison.

Company fundamentals, one quarter ahead:

| Item | Firms | Hit rate, LG / ours | Level error ratio, LG / ours | IC, 1 quarter, LG / ours |
|---|---:|---|---|---|
| Revenue | 362 | 0.565 / 0.516 | 2.170 / 1.063 | 0.102 / 0.264 |
| Net income | 396 | 0.529 / 0.597 | 1.728 / 0.961 | 0.106 / 0.311 |
| EPS diluted | 410 | 0.520 / 0.591 | 2.260 / 0.961 | 0.103 / 0.313 |

The direction conclusion is the same side of a coin flip. The level of the error ratio is not. LG is well above 1 and we are near 1, so on our SEC sample the median beats a no-change forecast for net income and EPS, and LG's published cell does not. The quarter-ahead IC is positive on both sides and larger on ours. These series are about a tenth of FinVerse's firm counts, and the quarter construction (year-to-date minus prior year-to-date) can differ from FinVerse's.

![Error ratio by category](figures/fig15_error_ratio_bars.png)

*Figure 15. Error ratio against a no-change forecast, using every forecast step. The dashed line is 1. Below it, the median beats no-change. The right panel uses a wider scale because LG's fundamental cells sit near 2.*

![Gap across every cell](figures/fig17_gap_histograms.png)

*Figure 17. Difference between this run and LG across every scored cell. The dashed line is exact agreement. The red line is the median: −0.024 for hit rate, and +0.7% for the error ratio. The error-ratio panel keeps cells whose values lie between 0.2 and 5, which drops the crypto percentage-change cells.*

### 5.3 Where the conclusion flips

Agreement is high on equities (95% of that category's cells), capacity utilisation (97%), inventories (100%), and monthly breakevens (100%). It is low where the category has few series and LG's number sits near the cutoff:

| Category | Share of cells with the same conclusion | What differs |
|---|---:|---|
| Bond total return, 10 series | 19% | LG's error ratios are about 0.7. Ours are about 1.5 |
| Money market, 8 series | 27% | Hit rates fall from the mid-0.50s to just under 0.5 |
| ETFs, 217 series | 52% | Direction and IC, Section 5.1 |
| Forward inflation, 1 series | 45% | One series, business-daily |
| US equity indices, 9 series | 50% | Hit rates near 0.5 on both sides |

Bond total return is the one large, repeated disagreement: the same ICE BofA total-return indices, and our error ratios land on the other side of 1.

## 6. The 20-day claims test

This section is the earlier protocol shared with `summary.md`. It is not the FinVerse protocol. History is 260 days, the horizon is 20 days, and there is one origin every 20 business days: 136 dates, 13 January 2016 to 9 October 2026, 22,300 forecasts on 169 series from the first public panel (60 stocks, 30 ETFs, 20 FX, 20 country indices, 20 futures, 19 coins).

Baselines are a flat last price, a drift line, an always-up direction call, and a band built from each series' own past 1-to-20-day moves. Uncertainty is a cluster bootstrap over the 136 dates, 2,000 resamples. A gap is treated as real when the 95% interval excludes zero.

| Test | Friend, 20 stocks | This panel, 169 series |
|---|---|---|
| Error, EXAONE / no-change | 0.0396 / 0.0370 | 0.0414 / 0.0384 |
| Gap against no-change | Real, EXAONE worse | Real, interval +0.0022 to +0.0037 |
| Direction, EXAONE / always up | 53.7% / 59.1% | 54.7% / 55.7%, gap inside noise |
| 90% band coverage | 87.4% | 87.2% |
| 50% band coverage | – | 45.9% |
| Pinball, EXAONE / history band | 0.01379 / 0.01301 | 0.01460 / 0.01378 |
| Last 65 days blanked, 90% coverage | 60.8% | 63.2% |
| Last 65 days blanked, error vs last price seen | 0.1327 vs 0.1053 | 0.1398 vs 0.1086 |
| 20% missing at random, 90% coverage | – | 90.1%, error 0.0476 vs 0.0414 clean |

EXAONE is worse than no-change on stocks, FX, futures, and crypto, and tied on ETFs and country indices. No panel shows a direction edge over always-up.

The paper says the realised value stays inside the 25%–75% band in most windows of its Figures 9 and 10, and prints no rate. On this panel that band covered 45.9%. The 90% band is on target at step 1 and 83% by step 20. Quantile crossing occurred in 0.19% of forecasts.

Return correlation is 0.32 inside a group and 0.11 across groups, so groups could matter. Changing `group_ids` on the released model changes pinball loss by 0.2% to 0.4%, and true groups do no better than shuffled groups. The weights were not trained on real groups. Calling the model with each series in its own group matches `predict()` to seven digits of average pinball loss.

At a 20-step horizon, time grows linearly: 0.27 s for 128 series and 9.39 s for 4,096. At a 260-step horizon the same GPU produced about 320 forecasts a second and used about 2 GB.

Figures 4, 5, 7, 8, and 9 in `figures/` are this protocol. Figures 10 to 12 are the first 11-panel comparison and are superseded by Figures 13 to 17 and Section 5.

## 7. Conclusions

1. **The published hit rates and error ratios mostly recur on a public stand-in of the same categories.** About 80% of cells give the same conclusion, and the median gaps are 2.4 hit-rate points and 0.7% of the error ratio. The order of categories correlates 0.74.
2. **That conclusion is often "no better than no-change."** Both LG's file and this run beat no-change on 55% of error-ratio cells. On stocks both error ratios are above 1.
3. **The stock and ETF ranking signal does not recur.** IC is about 0 here and 0.05 to 0.12 in LG's file. Fundamentals IC is positive on both sides.
4. **Inflation is the category where both runs clearly beat no-change** (0.79 and 0.72).
5. **On the 20-day test, the median loses to a flat price, the bands are slightly narrow, blanking the last quarter drops 90% coverage to 63%, and groups do nothing.** Those tests were not repeated on the 5,735-series set.
6. **Rank against the other 43 FinVerse models was not tested.**

A fair statement for the proposal: *on a public dataset with FinVerse's categories, frequencies, and scoring rules, the released EXAONE checkpoint reproduces LG's published hit rates and error ratios closely enough to reach the same conclusion on about four cells in five, and that conclusion is mixed; the published cross-sectional edge on stocks and ETFs does not appear.*

## 8. Use cases for three people

1. **Risk manager setting a limit.** Needs a 1-day, 5-day, and 22-day move size. The 20-day test says the 90% band covers 87% and falls to 83% by day 20, and it is not safe to set a limit from the band until that gap is measured on the book in question.
2. **Portfolio manager sizing a hedge.** Needs the size of the move, not its sign. The stock error ratio is above 1 in both LG's cell and this run, so a hedge rule should not depend on the median price path. The open question is whether a volatility read off the quantiles, which the paper does not define, beats HAR or GARCH on VOLARE under QLIKE.
3. **Macro analyst.** Needs the next turn in inflation, labour, and GDP. Inflation is the result that supports this use: both runs beat no-change, with hit rates near 0.78. GDP does not transfer cleanly (0.74 against 0.59) and rests on two series.

## 9. Limitations

- The series are public stand-ins. FinVerse's own files were not used. Equity, ETF, and fundamentals coverage is a fraction of Table 5.
- Quarterly financial flows has no score.
- Crypto percentage-change error ratios are not comparable and are excluded from Section 5.
- Week, month, quarter, half-year, and year steps are our reading of the paper's steps-per-year table.
- Fundamentals quarters are reconstructed from SEC year-to-date filings. A different quarter definition would move those cells.
- The 20-day tests in Section 6 use 169 series, not the 5,735.
- Assets move together, so 1.9 million origins are not 1.9 million independent trials. The Section 6 bootstrap accounts for that. Section 5 reports the FinVerse mean, which does not.

## 10. How to reproduce

From `/home/thejasvi.belliyappa/Downloads/exaone-finverse-like/`. The EXAONE environment is `../EXAONE-Forecast/.venv`. Plotting uses `.plotvenv`.

| Step | Command | Output |
|---|---|---|
| Download the 70-category panel | `.plotvenv/bin/python data_v2.py` | `data_v2/<category>__<frequency>/*.csv` |
| Score one or more categories | `EXAONE_DATA=data_v2 EXAONE_OUT=results_v2/out.json ../EXAONE-Forecast/.venv/bin/python evaluate.py "Inflation__Monthly"` | JSON of paper vs ours. Forecasts are cached under `results_v2/cache/` |
| Compare, no ranks | `.plotvenv/bin/python compare_v2.py results_v2/batchA.json results_v2/batchB.json results_v2/batchC.json` | `comparison_v2.json` |
| Figure 13 | `.plotvenv/bin/python make_fig13.py` | `../EXAONE_report/figures/fig13_paper_vs_ours.png` |
| Figures 14–17 | `.plotvenv/bin/python make_comparison_figures.py` | `fig14` hit rate, `fig15` error ratio, `fig16` IC, `fig17` gaps |

The three result files are `results_v2/batchA.json` (62 categories), `batchB.json` (stocks), and `batchC.json` (fundamentals). LG's cells are `published/exaone-forecast.json`.

The 20-day test is `test_claims.py`, reading the first panel from `data.py`, and writes `claims_results.json`.

## 11. Terms

| Term | Meaning |
|---|---|
| Hit rate | Share of forecasts with the correct sign of change |
| Error ratio | Forecast error divided by the error of a no-change forecast. Below 1 beats no change |
| IC | Average rank correlation between forecast and realised moves across assets on the same date. Zero means no ranking skill |
| Cell | One metric on one FinVerse detail category and frequency |
| Same conclusion | Both numbers on the same side of 0.5 (hit rate), 1 (error ratio), or 0 (IC) |
| Origin | The last date the model is allowed to see |
| Quantile | A level the outcome should fall below a stated share of the time |
