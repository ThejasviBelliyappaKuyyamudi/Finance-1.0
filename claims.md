# EXAONE Finance: claims and how to test them

Source: the technical report (`domains/finance/EXAONE_Finance_v1.0_Technical_Report.pdf`, arXiv 2609.04239) and `domains/finance/README.md`.
I read the local PDF and README only. I did NOT fetch arXiv, the HF page, or the FinVerse paper (arXiv 2608.03259, same authors).

Testable: **Yes** = public data + released weights are enough. **Partly** = a weaker version can be tested. **No** = needs LG's private data/other models.

Jargon: *zero-shot* = no training on the test data. *Quantile* = the q-th percentile of the predicted distribution (q50 = median). *MASE* = error divided by the error of a naive "repeat the last value" forecast (below 1 beats naive). *HR* = hit rate, how often the predicted direction of change is right. *IC* = information coefficient, rank correlation between predicted and realized changes across assets. *Sharpe* = return divided by volatility. *MDD* = maximum drawdown, the worst peak-to-trough loss.

## A. Accuracy

| # | Claim | How to test with public data | Testable? |
|---|---|---|---|
| A1 | Ranks #1 of 44 models in Tier 1 (point accuracy, MASE + hit rate); avg rank 6.53 vs TiRex-1.1 at 6.98 | Run on public daily/weekly/monthly series (Yahoo, FRED, Stooq, Binance), score MASE/HR on change-based targets (Eq. 11), compare against baselines that run locally (Chronos-Bolt, Chronos-2, TimesFM-2.5, TiRex, ...) | **Partly.** The ranks come from FinVerse and 43 baselines. I can only compare against baselines I can run on a 4 GB GPU, and on my own panel. |
| A2 | #1 in Tier 2 (cross-sectional IC, avg rank 7.45) | Panel of many assets (e.g. S&P 500 members, sector ETFs, country indices) at each origin; Spearman of predicted vs realized change; mean over origins | **Partly** (same limits as A1). IC values are small and noisy, so many origins are needed. |
| A3 | #1 in Tier 3 (top-K% equal-weight long-only backtest, avg rank 7.43) | Same panel; backtest the top-K% by predicted change; report return, Sharpe, vol, MDD | **Partly.** Costs, K, and rebalance rules are not in the report. I must choose them and say so. |
| A4 | Rank sum 3 vs best baseline 14; only model with win rate >0.5 against all 43 (0.51 to 0.90) | Needs all 44 models on identical windows | **No** for the exact numbers. A head-to-head against a handful of baselines is possible. |
| A5 | Top-3 in 10 of 11 scope×tier panels (inter-country, country, sector, individual); 95 to 100th percentile in 10 of 11 | Split my panel by scope (indices / sector ETFs / single stocks) and compare ranks | **Partly.** Only a rough analogue. |
| A6 | Beats billion-scale models with 202M params; larger does not reliably help in finance | Compare against small and large public models of the same family (e.g. Chronos-Bolt small/base, TimesFM) | **Partly.** I can't run the billion-scale ones (Toto-2.0-2.5B) on 4 GB. |
| A7 | Pretrained on synthetic data only, "no real market data", yet transfers to real assets | Cannot inspect the training data. The zero-shot results on real data are the evidence. | **No** (provenance can't be verified). Transfer is indirectly tested by A1 to A3. |
| A8 | Forecast plots track truth more closely than Chronos-2 (Synthetic) (Figs 9, 10) | Plot forecasts vs Chronos-2 on my data | **Partly**, anecdotal. Chronos-2 (Synthetic) is not a public checkpoint that I know of; I haven't checked. |

Note: all tier metrics are computed on the **median (q50)**. Exact windows, change periods p, positions h, K, and MASE details are defined in FinVerse, which I haven't read.

## B. Efficiency

| # | Claim | How to test | Testable? |
|---|---|---|---|
| B1 | Cost is linear in sequence length L and number of variates C (no attention) | Time and measure peak GPU memory against L (up to 512) and batch size/number of series; fit a scaling curve | **Yes**, with a caveat: max context is 512, so the L range is small. The "linear in variates" claim only matters for grouped inputs, which this release doesn't exercise. |
| B2 | One forward pass for the whole horizon (no autoregressive roll-out, no KV cache); horizons up to 2048 | Check that latency is flat in horizon within a patch and grows only by ⌈H/16⌉ tokens; test H=2048 | **Yes** |
| B3 | 202M params, "Pareto frontier" of size vs performance | Count params (known); the performance half is A6 | **Partly** |
| B4 | Report gives **no** latency/memory/throughput numbers, so there is nothing numeric to confirm or refute | I can measure my own numbers on a GTX 1650 and a CPU, but they are not comparisons to a paper figure | n/a |

## C. Robustness

| # | Claim | How to test | Testable? |
|---|---|---|---|
| C1 | Masked-context training makes the model robust to contiguous missing spans; forecasts "through" gaps without imputation | Take real series, blank out contiguous spans (NaN) of varied length/position in the context, compare error vs the full-context forecast, and vs a baseline that needs imputation. Blanking real data is a controlled test, not fabricated data, and I'd label it. | **Yes** |
| C2 | Handles natural missingness (market closures, halts, unreported periods) | Use series with genuine gaps (crypto vs equities with holidays, sparse macro) | **Yes** |
| C3 | Zero-shot across asset classes (FX, commodities, crypto, fixed income, equities, ETFs, macro) | Collect a few public series per class and score each | **Yes** (small sample) |
| C4 | Arcsinh instance normalization gives robustness to heavy tails | Compare error around extreme moves or high-volatility windows (can't turn arcsinh off without altering the checkpoint config; a config flag `use_arcsinh` exists, but the weights were trained with it on) | **Partly** (stratify by volatility; no ablation) |
| C5 | Many-channel / grouped panels (OHLCV of one security, related assets) are supported by the group-aware mixer | Needs group_ids with multiple series per group. The README says the **released checkpoint treats every series as its own channel** and does not exercise grouping; the forecaster wrapper passes a unique group id per series. | **No/untested by authors.** I could call the model directly with shared group ids, but that is outside what the authors report, so it would be exploratory. |
| C6 | Max context 512 handles long panels | Feed >512 points and check that only the last 512 are used (known from code) | **Yes** (trivial) |

## D. Probabilistic

| # | Claim | How to test | Testable? |
|---|---|---|---|
| D1 | 21 quantile outputs (0.01 to 0.99) | Check output shape (n, 21, H) and **monotonicity** (no quantile crossing) | **Yes** |
| D2 | "Accurate and well calibrated" (qualitative, from Figs 9/10: truth usually inside [q25, q75]) | Empirical coverage of each central interval (50%, 80%, 90%, 98%) and per-quantile hit rate vs nominal, pinball loss/CRPS vs baselines | **Yes.** The report gives no calibration numbers; this is the only "claim" and it is qualitative. |
| D3 | Trained with pinball loss on all 21 quantiles | n/a (training detail) | **No** |

Gaps worth flagging up front:
- The report contains **no** calibration numbers, no efficiency numbers, no ablations (arcsinh, masking, synthetic data, conv vs attention), and no per-metric tables, only ranks.
- Ranks are relative to 43 baselines on a benchmark by the same authors. If the benchmark data isn't public, A1 to A5 can only be tested by analogy.
