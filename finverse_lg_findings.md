# EXAONE and four small models on LG's FinVerse test set

Run on 2–3 Dec 2026, one laptop GPU (RTX 3000 Ada 8 GB), turbo off. Data: LG's released `EXAONE-BI/Finverse-Data`
test set, all 60,232 evaluated series in 70 cells. Models run zero-shot through their own released APIs.
Scoring: `exaone-finverse-like/evaluate.py`, our implementation of the FinVerse formulas, and (section 3b) LG's own
evaluator from the FinVerse supplementary material (`finverse_supp/lg/finverse_submission_code_final`), run unchanged.

Sections 9–12 were added on 6 Dec 2026 (a full year 2021, LG's public leaderboard files, and a control-cell test).
Section 14 (LG's exact origin rule) was added on 7 Dec 2026.

## 0. Verdict (6 Dec 2026)

With LG's released weights, code and evaluator, EXAONE Finance 1.0 reproduces neither its published FinVerse values
nor its first place. Our pipeline does reproduce the published values for the other models we ran, so the gap most
likely lies in the released checkpoint.

- Our ranking code rebuilds Table 7 exactly from LG's leaderboard data: all 44 models, every tier place and rank sum
  (section 10).
- On the 580 hit-rate cells where our full-span Super-Linear equals LG's published value exactly, Super-Linear and
  Chronos-2 are within 0.001 of LG's numbers on average. EXAONE is 0.036 lower and clearly lower in 64% of those
  cells (section 11).
- With LG's exact origins on six business-daily panels (section 14), Super-Linear and Chronos-2 match their
  published hit rate and IC to within 0.0001 on average. EXAONE is 0.110 lower on hit rate and 0.044 lower on IC.
- Over all of 2021 among five models, Chronos-2 is first in every tier. EXAONE is 3rd, 3rd and 4th, tied third
  overall (section 9). The paper has EXAONE first in every tier.
- LG submitted EXAONE's leaderboard result on 22 July 2026. The public weights were first uploaded on 4 September
  2026 and have not changed since. Nothing public says which checkpoint or settings produced the 22 July result
  (section 12).
- Limit: LG's released evaluator is a different version from the one behind the leaderboard. Its MASE, IC and
  portfolio values differ by a steady few percent, and some cells are named differently. So the released EXAONE
  cannot be re-ranked among all 44 models. Only hit rates are directly comparable (section 10).

## 1. Summary (2–3 Dec)

- Over LG's full span from 2020 (one origin every 21 business days, all 70 cells), the order is
  Chronos-2 (rank sum 5), TTM-R3 and Toto-2.0-4M (8), EXAONE (10), Super-Linear (14).
  The paper's order among these five is EXAONE, Chronos-2, Toto-2.0-4M, Super-Linear, TTM-R3.
- Tier 1 (point accuracy) matches the paper's order closely (Spearman +0.9; only Chronos-2 and EXAONE swap places).
  Tier 2 (cross-sectional IC) does not (−0.8), and Tier 3 (portfolio) shows no relation (0.0).
- Our EXAONE does not reproduce LG's published EXAONE values. On LG's own equity cell over LG's span, its hit
  rate is at chance level (0.499 vs LG's 0.515 at 1 month) and its IC is about zero or negative (−0.014 vs +0.054).
  Chronos-2, run through the same pipeline, reaches LG's EXAONE accuracy levels (hit rate 0.511, MASE 1.098).
- The scoring passes an oracle check (IC and hit rate exactly 1), so dates and values align. The difference lies in
  EXAONE's own forecasts on this data, for reasons we could not find: the released API, checkpoint and settings
  match the paper's description.
- LG's own evaluator, run unchanged on the same forecasts, confirms this (section 3b). On equities our EXAONE
  scores HR 0.496 and IC −0.024 at 1 month, against 0.515 and +0.054 published. Over all cells the order is
  Toto-2.0-4M 6, Chronos-2 and TTM-R3 8, Super-Linear 11, EXAONE 12. So the gap is not in our scoring code.
- So our ranking is not evidence against LG's result. It shows that the released checkpoint, run as documented,
  does not give LG's published numbers here. What LG ran differently (checkpoint, inputs or settings) is not
  visible in the released material.

## 2. Runs

| Run | Origins | Windows per model | GPU time |
|---|---|---|---|
| Four quarters (`finverse`) | next date in Q1 2020, Q1 2021, Q2 2022, Q4 2023 | 1,700,019 | ~3 h 15 min (5 models) |
| Equity check (`finverse_eq_monthly`) | equity cell, 2020 onward, every 21st business day | 348,387 | EXAONE 21 min, Chronos-2 14 min |
| Full span (`finverse_monthly`) | all 70 cells, 2020 onward; business-daily every 21st business day, daily every 30th day, lower frequencies every origin | 1,279,010 | 80 min (5 models, equity reused) |

The sampled grid uses the same dates for every series, so each date is a full cross-section. IC and the pointwise
metrics are means over origins, so the sampled grid estimates their full-span values. The Tier 3 backtest needs
a signal on every rebalance date. With sampled origins only the one-month holding period is fully covered, so Tier 3
in the full-span run is approximate.

## 3. Full-span ranking (`finverse_monthly`)

Cells per tier: 1,737 / 69 / 128. Place in each tier (geometric-mean cell rank in brackets), then the rank sum.

| Model | Tier 1 | Tier 2 | Tier 3 | Rank sum | Paper place among these 5 | Paper place among 44 |
|---|---|---|---|---|---|---|
| Chronos-2 | 1 (1.70) | 3 (2.77) | 1 (2.38) | 5 | 2 | #5 |
| TTM-R3 | 5 (3.84) | 1 (2.00) | 2 (2.38) | 8 | 5 | #36 |
| Toto-2.0-4M | 3 (2.67) | 2 (2.69) | 3 (2.44) | 8 | 4 | #15 |
| EXAONE | 2 (2.44) | 4 (2.77) | 4 (2.79) | 10 | 1 | #1 |
| Super-Linear | 4 (2.86) | 5 (2.89) | 5 (3.13) | 14 | 3 | #22 |

Spearman with the paper's order among the five: rank sum −0.15; Tier 1 +0.9, Tier 2 −0.8, Tier 3 0.0.

## 3b. Same forecasts, scored with LG's own evaluator

The `finverse_monthly` forecasts (median paths) were written in LG's prediction format (`to_lg_preds.py`: one
Arrow stream per cell, `series_id`, `pred_start_date` = first forecast date, `target`) and scored with
`finverse.evaluate(..., skip_sanity_check=True)`. The sanity check is skipped only because it requires every
origin, and we have one per 21 business days. The evaluator ran in its own venv with the package as shipped
(`finverse_supp/.venv`) and took about 4 minutes per model on the CPU. LG's package has no cross-model ranking, so
`rank_lg.py` ranks the models on the cells of LG's published result file (cell, unit, metric) with the paper's
rule, as in section 3.

Equity cell (`results/lg_eval_equity_compare.txt`):

| Metric | LG published EXAONE | EXAONE (ours, LG evaluator) | Chronos-2 (ours, LG evaluator) |
|---|---|---|---|
| HR 1m | 0.515 | 0.496 | 0.508 |
| HR 1q | 0.529 | 0.509 | 0.523 |
| MASE pct0 | 1.072 | 1.184 | 1.084 |
| IC 1w | 0.046 | 0.001 | −0.006 |
| IC 1m | 0.054 | −0.024 | 0.001 |
| IC 1q | 0.078 | −0.031 | 0.015 |

These agree with our own scoring (section 5) to within the different IC weighting (LG weights each date by its
number of assets).

All cells (`results/lg_rank_finverse_monthly.txt`; cells per tier 1,642 / 60 / 60):

| Model | Tier 1 | Tier 2 | Tier 3 | Rank sum | Paper place among these 5 |
|---|---|---|---|---|---|
| Toto-2.0-4M | 3 (2.70) | 2 (2.70) | 1 (2.24) | 6 | 4 |
| Chronos-2 | 1 (1.69) | 4 (2.81) | 3 (2.59) | 8 | 2 |
| TTM-R3 | 5 (3.88) | 1 (1.92) | 2 (2.35) | 8 | 5 |
| Super-Linear | 4 (2.85) | 3 (2.74) | 4 (2.80) | 11 | 3 |
| EXAONE | 2 (2.40) | 5 (3.01) | 5 (3.14) | 12 | 1 |

Spearman with the paper's order among the five: rank sum −0.67; Tier 1 +0.9, Tier 2 −0.8, Tier 3 −0.5. Tier 3 is
approximate, as in section 3. Against LG's published EXAONE values, cell by cell (`results/lg_eval_vs_published.txt`),
our EXAONE is as good or better in 39% of Tier 1 cells and 62% of Tier 2 cells. For Chronos-2 the shares are 56% and
38%.

## 4. The four quarters, separately

| Quarter | Order by rank sum (ties share a place) | Spearman with paper |
|---|---|---|
| Q1 2020 crash | TTM-R3 7; EXAONE, Super-Linear 8; Chronos-2, Toto 11 | −0.32 |
| Q1 2021 boom | Chronos-2 5; Super-Linear 7; EXAONE 8; Toto 10; TTM-R3 15 | +0.70 |
| Q2 2022 bear | TTM-R3 7; Chronos-2, Toto 8; Super-Linear 9; EXAONE 13 | −0.82 |
| Q4 2023 rally | Chronos-2, TTM-R3 7; EXAONE, Super-Linear 10; Toto 11 | −0.05 |
| All four pooled | TTM-R3 7; Chronos-2 8; Toto 9; EXAONE 10; Super-Linear 11 | −0.50 |

Chronos-2 wins Tier 1 in every quarter. The quarters were chosen by measured market conditions (`quarter_regimes.py`).
FinVerse's own per-year table (Table 18, without EXAONE) also moves a lot from year to year. Among our four
non-EXAONE models, our Q4 2023 order matches LG's 2023 order exactly.

## 5. Equity cell, LG data, LG span: our EXAONE vs LG's published EXAONE

5,623 stocks, 348,387 origins (`results/sanity_signals_equity.txt`).

| Forecast | HR 1m | HR 1q | MASE pct0 | IC 1w | IC 1m | IC 1q |
|---|---|---|---|---|---|---|
| Oracle (realised future) | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 |
| One-month reversal | 0.459 | 0.451 | 4.802 | −0.004 | 0.008 | −0.018 |
| Momentum | 0.457 | 0.455 | 1.829 | 0.003 | −0.008 | 0.018 |
| EXAONE (ours) | 0.499 | 0.501 | 1.212 | 0.002 | −0.014 | −0.029 |
| Chronos-2 (ours) | 0.511 | 0.519 | 1.098 | −0.007 | 0.004 | 0.016 |
| **EXAONE (LG published)** | **0.515** | **0.529** | **1.072** | **0.046** | **0.054** | **0.078** |

On our earlier Yahoo panel (584 large stocks, full span, no missing days) EXAONE reached HR 0.510 and MASE 1.130,
closer to LG's numbers. Its IC was still 0.006.

## 6. What was checked and ruled out

- Data: prices on a weekday grid, with market holidays as missing values (3.7%). Observed-point counts match the
  paper's Table 5. The oracle check confirms date alignment.
- Time span: the gap remains over LG's full span.
- Universe: the gap remains on LG's 6,143-stock cell.
- Variate grouping: the released forecaster sets one group per series (`group_ids = arange`). The README says
  grouping "is not exercised by the published checkpoint". The `input_only` open/high/low/volume series are
  therefore not used by EXAONE as released.
- Missing values: the model masks them and normalises with `nanmean`, as the paper describes ("no special
  preprocessing (e.g., imputation) is required at inference").
- Context: FinVerse uses the minimum lookback (260 business days) for every model. The EXAONE paper scores every
  model "on the same windows".
- Checkpoint: the Hugging Face repository (renamed `LG-AI-Research/EXAONE-Forecast-for-Finance-1.0`) has one
  weight file and one branch. The config matches the paper (arcsinh on, 21 quantiles, 512 max input).
- Forecast behaviour: EXAONE predicts a rise 56.6% of the time against 49.5% realised, and its median absolute
  one-month change is 4.4% against 7.8% realised. Its forecasts are not degenerate; they just carry no
  directional skill on this data.

## 7. Limits

- Our scoring is a reimplementation. LG's evaluator confirms it: its subgroup is the whole cell (`make_subgroups`
  returns `{"all": ids}`), and its change formula is ours. It weights IC by assets per date, where we use equal weights.
- In the grouped Balance Sheet and Cash Flow panels, IC is pooled across items that LG scores separately.
- In the full-span run Tier 3 is approximate, because origins are sampled.
- TTM-R3 is asked for 2 steps on annual panels, because its quantile head fails on a 1-step horizon.
- Annual and weekly panels have few origins in the quarter runs (4 and 516).

## 9. All of 2021, every origin (`finverse_2021`)

Every observed origin whose next date falls in 2021: 1,634,207 windows and 41,672 series per model, the same
windows for all five. Cells per tier: 1,710 / 69 / 128. Scored with `score.py` (the paper's ranking rule).
GPU time: the three small models 19 min together, then Chronos-2 and EXAONE about 1 h 45 min each including
heat pauses.

| Model | Tier 1 | Tier 2 | Tier 3 | Rank sum | Paper among these 5 (T1 / T2 / T3, sum) |
|---|---|---|---|---|---|
| Chronos-2 | 1 (1.79) | 1 (2.31) | 1 (2.00) | 3 | 2 / 3 / 2, 7 |
| Super-Linear | 4 (2.96) | 2 (2.38) | 2 (2.58) | 8 | 4 / 2 / 4, 10 |
| EXAONE | 3 (2.59) | 3 (2.60) | 4 (2.81) | 10 | 1 / 1 / 1, 3 |
| Toto-2.0-4M | 2 (2.47) | 5 (3.09) | 3 (2.78) | 10 | 3 / 5 / 3, 11 |
| TTM-R3 | 5 (3.68) | 4 (2.72) | 5 (2.97) | 14 | 5 / 4 / 5, 14 |

Spearman of rank sums with the paper among the five: +0.56. TTM-R3 is last in both, with the same tier places.

Without EXAONE, the four other models match the paper's order in 10 of 12 tier places:

| Model | Ours (T1 / T2 / T3) | Paper among these 4 |
|---|---|---|
| Chronos-2 | 1 / 2 / 1 | 1 / 2 / 1 |
| Super-Linear | 3 / 1 / 2 | 3 / 1 / 3 |
| Toto-2.0-4M | 2 / 4 / 3 | 2 / 4 / 2 |
| TTM-R3 | 4 / 3 / 4 | 4 / 3 / 4 |

Among only the three small models, 2021 gives exactly the paper's order: Toto 1/3/1, Super-Linear 2/1/2,
TTM-R3 3/2/3. Q1 2021 alone and the four pooled quarters did not.

## 10. LG's public leaderboard

LG's Hugging Face Space [`LG-AI-Research/FinVerse`](https://huggingface.co/spaces/LG-AI-Research/FinVerse) holds a
`result.json` for each of 45 models (`finverse_space/results/`). EXAONE's file there is byte-identical to
`exaone-finverse-like/published/exaone-forecast.json`. The 45th model is TimesFM-3.0, added on 4 Sep 2026, after
the paper. That is why the published EXAONE K values (6.79 / 7.72 / 7.89) differ from Table 7.

`swap_rank.py` ranks the published values with the leaderboard's stated rule:
- average ranks per cell after rounding to 4 decimals;
- a model missing a cell is left out of that cell;
- tier K is the geometric mean of the cell ranks, tiers are placed by K, and the places are summed.

With TimesFM-3.0 excluded, this rebuilds Table 7 exactly for all 44 models (for example EXAONE K 6.53 / 7.45 /
7.43, Chronos-2 8/13/9 sum 30, TTM-R3 35/21/43 sum 99).

Replacing one model's published values with our values does not work. Super-Linear's full-span run (every origin
from 2020, 12,290,243 windows) scored with LG's released evaluator moves from 24 / 11 / 31 to 11 / 5 / 22. Cell by
cell against LG's published Super-Linear:

| Metric | Cells | Identical | Median relative gap |
|---|---|---|---|
| Hit rate | 749 | 77% | 0% (90% of cells within 0.0005) |
| IC | 60 | 5% | 0.9% |
| Portfolio | 100 | 4% | 8.6% |
| MASE | 893 | 0.1% | 8.2% (ours lower in almost every cell) |

132 of the 1,934 published cells have no counterpart. The released evaluator produces 75 specs against the
leaderboard's 70. It names some categories differently ("Crypto Pair Close Top 100" against "Crypto Pair Close
(Top 100)") and splits "Balance Sheet" and "Cash Flow" into their items. A shift this uniform comes from the
evaluator or test-data version, not from the forecasts. Hit rates use only the direction of change, and they
agree.

The monthly sample (`finverse_monthly`) cannot replace a full span inside the 44-model table either. Swapping in
Chronos-2's monthly values moves it from 8 / 13 / 9 to 1 / 2 / 1.

## 11. Control-cell test: does the released EXAONE give LG's EXAONE values?

The 580 hit-rate cells where full-span Super-Linear equals LG's published value exactly are cells where the released
evaluator treats forecasts as the leaderboard evaluator did. On those cells, each model's `finverse_monthly` value
(LG evaluator) against its own published value:

| Model | Mean gap | Cells clearly lower (< −0.005) | Cells clearly higher (> +0.005) |
|---|---|---|---|
| Super-Linear | +0.001 | 3% | 7% |
| Chronos-2 | +0.001 | 3% | 8% |
| EXAONE | −0.036 | 64% | 27% |

Over all hit-rate cells, EXAONE's gap is negative at every frequency (business-daily −0.050, monthly −0.034,
quarterly −0.065, weekly −0.045) and every horizon (−0.014 to −0.050). That points to different forecasts rather
than one input setting. Toto-2.0-4M (−0.055) and TTM-R3 (+0.058) also differ from their published values. Their gaps
sit mostly in the monthly and quarterly panels with 12- and 4-point contexts. That is likely how we pad short
inputs for those two models; the released EXAONE code needs no padding.

A full-span EXAONE run (`finverse_full`) was started for an exact cell-by-cell version and stopped partway,
because it would not change the conclusion. Its partial cache resumes if the run is restarted.

## 12. What LG has published

| Item | Date | What it holds |
|---|---|---|
| Leaderboard submission of EXAONE (`config.json` in the Space) | 22 Jul 2026 | name, "200M", "pretrained"; no checkpoint hash or settings |
| EXAONE paper v1 / FinVerse paper v1 | 4 Aug 2026 | |
| GitHub `LGAI-Research/EXAONE-Forecast` | 3 Sep 2026 on | loader and `predict()` only; no FinVerse script, no tags, one closed issue (repository name) |
| Weights `exaone-finance-1.0.safetensors` | first uploaded 4 Sep 2026 | SHA-256 `b08305e5…`, unchanged in every later commit; our copy is identical |
| EXAONE paper v2 | 7 Sep 2026 | |
| FinVerse paper v3 | 23 Oct 2026 | still refers to the supplementary code only |

EXAONE's 1,934 published values are identical in every leaderboard version since 22 Jul 2026. Only their ranks
changed, when TimesFM-3.0 was added on 4 Sep. So LG never re-scored EXAONE after releasing the weights. The weights
repository has one branch, no tags and no other weight file. LG AI Research has no other public Finance checkpoint
on Hugging Face. The checkpoint behind the leaderboard is not publicly available.

The model card and the paper both say the released run treats every series as its own channel, so variate grouping
does not explain the gap. No independent reproduction or public report of a mismatch was found.

## 14. LG's exact origin rule (7 Dec 2026)

Our runs started a window only on an observed day (`observed_origins`). LG's own check code
(`finverse.check._expected_groups`, `finverse._time.expected_origins`) expects a different set. It takes every date on
the frequency grid from 2020-01-01, starting `lookback` periods after the first observation (no earlier than
2018-01-01). That set includes origins whose last context value is missing: the business day after a market
holiday, or a quarter whose latest report is missing.

On the 60,232 evaluated series:

| | Series | Origins |
|---|---|---|
| LG expects | 56,480 | 12,971,374 |
| Our full span (`finverse_full`) | 54,994 | 12,290,243 |
| Gap | 1,486 short quarterly series | 681,131 (5.3%) |

The missing origins by frequency: business-daily 459,938, quarterly 214,154, daily 2,104, monthly 181, weekly 10,
annual 4. The other 3,752 evaluated series have no origin under LG's rule either, so no submission covers all
60,232.

Arm `finverse_lgo` drops the observed-origin filter. On six business-daily panels (Country Index, FX Pair, Treasury
Yield, US Equity Index, Bond Total Return Index, Commodity Spot Bdaily), it gives exactly LG's 109,085 origins, none
missing and none extra. Three models were run there and scored with LG's released evaluator. Each model is compared
cell by cell with its own published values:

| Model | Hit rate: mean ours − published (25 cells) | IC: mean ours − published (15 cells) |
|---|---|---|
| Super-Linear | +0.0000 | −0.0000 |
| Chronos-2 | +0.0001 | +0.0001 |
| EXAONE | −0.1096 | −0.0436 |

MASE and portfolio values are lower than published by about the same amount for all three models (MASE −0.41 for
Super-Linear and Chronos-2). That is the evaluator-version difference of section 10, not a difference between
models. Fixing the origin rule raised Super-Linear's identical hit-rate cells on these panels from 52% to 68%.

The added origins are those with a missing last value, which EXAONE's masked-context training is meant to handle.
With them included, EXAONE still falls far short of its published values, while the two baselines match theirs.

The full span with LG's rule has not been run (about 9–10 h for EXAONE). Sections 9 and 11 use the observed-origin
rule.

## 13. Files

- `common.py`: arms `finverse`, `finverse_<year>q<n>`, `finverse_monthly`, `finverse_eq_monthly`, `finverse_2021`,
  `finverse_full`, `finverse_lgo` (LG's origin rule on six panels).
- `results/lg_expected_origins.json`: LG's expected origin count per prediction file, input-only files included.
- `lg_preds/finverse_lgo/<model>/result/result.json`: Super-Linear, Chronos-2 and EXAONE on LG's origins, LG evaluator.
- `swap_rank.py`: rebuilds LG's leaderboard from the published `result.json` files and swaps one model's values in.
- `../finverse_space/`: LG's leaderboard files (`leaderboard_data.json`, `results/<model>/result.json`).
- `lg_preds/finverse_full/superlinear/result/result.json`: full-span Super-Linear, LG evaluator.
- `score.py`: per-arm model lists, subset arms, paper re-ranking per model set.
- `results/scores_<arm>.json`, `results/ranking.json`: cell metrics and rankings.
- `sanity_signals.py`, `results/sanity_signals_equity.txt`: the reference-forecast check.
- `quarter_regimes.py`: market conditions per quarter.
- `thermal_guard_restart.sh`: stops the run after 15 s with the GPU at 83 °C or more and restarts it once cooled. The CPU
  sits at its own 100 °C limit under turbo, so CPU temperature no longer stops the run.
- `to_lg_preds.py`, `lg_eval_all.sh [arm] [model...]`, `rank_lg.py`: LG-format predictions (`lg_preds/<arm>/<model>/`), LG's evaluator
  output (`lg_preds/<arm>/<model>/result/`), ranking (`results/lg_rank_<arm>.json`).
