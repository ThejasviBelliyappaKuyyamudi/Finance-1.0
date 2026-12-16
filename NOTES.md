# NOTES (memory between sessions)
NEW SESSION: read this file, then TASK.md (full brief + Stage 3-5 spec). Stages 1-4 DONE and approved; Stage 5 DONE (awaiting user approval). Project complete unless the user asks for more.

Project: independently test EXAONE Finance claims on real public data. Work in stages; do only the stage asked, then stop.
Rules: no fabricated/synthetic data; report honestly; ask before downloads >~2 GB or paid APIs; keep outputs short.

## Setup
- `source .venv/bin/activate` (Python 3.12, torch 2.15.0+cu132, editable `exaone_forecast[finance]`). Repo root `/home/pranavjay/EXAONE-Forecast`.
- Weights cached: `~/.cache/huggingface/hub/models--LG-AI-Research--EXAONE-Finance-1.0` (772 MB).
- HW: i7-10750H, 7.6 GB RAM, GTX 1650 4 GB, 221 GB disk free.
- Tech report text (for grep): `/tmp/claude-1001/-home-pranavjay-EXAONE-Forecast/7648adc0-8cda-49d5-b99e-175dc544833b/scratchpad/report.txt` (may be cleared; regenerate with `pdftotext -layout domains/finance/EXAONE_Finance_v1.0_Technical_Report.pdf out.txt`).

## Stage 1: DONE, approved by user.
- Wrote `claims.md` (A accuracy, B efficiency, C robustness, D probabilistic, each with test method + testability) and `model_spec.md` (input/output spec + feasibility).
- Key facts: context 512, horizon ≤2048, 21 quantiles, NaN = missing, normalization internal (arcsinh), no frequency input, univariate in practice (group ids unique per series), median used for all paper metrics, non-commercial weights.
- Weights and code are public, so no stop condition. Model should run on this machine (to be confirmed in Stage 3).

## Open problems / for later stages
- Still not read: HF model page/license text. FinVerse paper read via a fetch subagent (see below).
- Paper has no calibration, efficiency or ablation numbers, only ranks vs 43 baselines. Those claims can be tested only by my own measurements.
- Baselines I can run on 4 GB are to be chosen (Chronos-Bolt, Chronos-2, TimesFM-2.5, TiRex-1.1 are candidates; check sizes before downloading).
- Wrapper default batch_size=1024 may OOM on 4 GB; use a smaller batch.
- Grouped/multichannel capability is not exercised by the released checkpoint (claim C5 untestable as published).

## FinVerse findings (arXiv 2608.03259 v3, read via subagent; HTML was truncated, items marked [S] are from a model summary, not verbatim)
- Data NOT public: "will be made publicly available upon acceptance". Code only in supplementary material. So A1-A5 can only be tested by analogy on my own public-data panel.
- Scale: 116,897 series; eval set 60,232 target series from 2020-01-01 on; freqs D, BD, W, M, Q, A. Sources named: FRED, U.S. EIA; others not stated. Country/individual scopes are U.S.-centred.
- Context=horizon-min lookback: D 365, BD 260, W 52, M 12, Q 4, A 1 (min 4). Differs from report Table 5 (daily L=260); report says 'same geometry as evaluation', so one of them is loose. Horizons: 1w, 1m, 1q, 1h, 1y.
- Main Tier-1 metric in FinVerse is RelMAE (MAE / naive MAE), not plain MASE [S]; HR, dHR, d2HR variants.
- IC: Spearman across assets at each origin; 'subgroup' undefined. Tier 3 ('Tier' wording is the report's, not FinVerse's): equal-weight long-only top 10%, min 10 assets, hold 1w/1m/1q/1h/1y, all start offsets averaged, no costs, price returns only, Sharpe without risk-free [S].
- Origin stride, train/test boundary beyond 2020-01-01, missing-value handling: not stated. No calibration/quantile metrics in FinVerse.
- Consequence: Stage 2 design must be mine; document every difference from FinVerse.

## Stage 2: DONE, approved by user. User decisions: DAILY frequency only; S&P 500 current list OK (survivorship bias accepted).
- Re-run: `source .venv/bin/activate; python scripts/fetch_data.py` (resumable; skips datasets in data/raw/manifest.json; delete manifest entry to refetch) then `python scripts/process_data.py`.
- Extra pip installs in .venv: yfinance 1.8.0, requests, pyarrow, lxml, scipy. (Add to the pinned requirements in Stage 5.)
- Raw: data/raw/ (yf_*.parquet, binance_klines_1d.parquet, fred/*.csv, sp500 list). Processed: data/processed/<dataset>.parquet (date x series, closes, NaN kept), meta.csv, summary.csv, TRANSFORMS.md. Sources/timestamps: DATA_SOURCES.md.
- Gotchas: FRED throttles custom User-Agents (use requests default). WILL5000PR gave 404 (not substituted). An interrupted first run lost the in-memory manifest; entries for 11 datasets were rebuilt from file mtimes (marked in DATA_SOURCES.md).
- Download day 2026-11-20 dropped (possibly incomplete last bar); data end = 2026-11-19. Test origins start 2020-01-01 (contexts may use earlier data). No fill/impute.
- 11 datasets, 761 series. Non-positive series (ratio targets undefined): CL=F, DCOILWTICO, DFII10, DGS1MO, DGS3MO, T10Y2Y, T10Y3M. Short history (<365 obs before 2020): crypto 35, sp500 29, fred 4: decide per-origin eligibility in Stage 3.
- Caveats for the report: Yahoo continuous futures are not roll-adjusted; indices missing rate (3.9%) is union-calendar holiday mismatch; models like Chronos/TimesFM may have seen 2015-2025 market data in pretraining (EXAONE's corpus is synthetic per the paper), so baselines may be advantaged on the overlap; panel is much smaller than FinVerse and US/global-ETF centred.
- Proposed Stage 3 setup (not yet decided): context 365 obs (FinVerse daily), horizons 5/20/65/130/260 steps, origins stepped monthly from 2020-01-01, batch size small for 4 GB GPU.

## Stage 3: DONE (awaiting user approval)
- Model loads on cuda:0 (5 s, 0.81 GB; batch 64 x H=260 in ~1 s, 0.98 GB peak). No OOM; no pinned-deps change needed (installed editable). H=260 slice == H=5 run (diff 6e-5), quantiles monotone, NaN context OK.
- Re-run: `cd scripts; python run_inference.py [dataset|showcase]` (~17 min total; sp500 is 11 min) then `python evaluate.py`. Code: scripts/common.py (ALL setup constants), run_inference.py, evaluate.py. Log: outputs/inference.log.
- Setup (mine, not FinVerse's, which isn't public): context 365 rows ending AT origin; targets = rows t+h strictly after; h in {5,20,65,130,260} rows; origins = first row of each month from 2020-01 (<=83); window eligible if x(t) observed and >=90% of context observed; series with any non-positive value dropped; FRED on weekday calendar (weekend rows dropped); each series its own channel (group id unique); median q50 for point metrics. 300,325 forecast rows (283,122 have a realized target), 11 datasets.
- Outputs: outputs/forecasts_<dataset>.parquet (21 quantiles q01..q99 at the 5 horizons + x_origin, x_base=x(t-h), y_true, target_date), outputs/showcase_full.parquet (12 series, full 1..260 trajectories, all origins), outputs/metrics_{tier1,tier2_ic,tier3_portfolio,calibration}.csv.
- Metric definitions (differences from FinVerse): change period p=h; naive = persistence yhat=x(t); RelMAE = MAE(model)/MAE(naive) on the change (FinVerse's exact naive definition unknown); no MASE/dHR/d2HR variants; IC needs >=10 series/origin; Tier-3 only datasets >=30 series (sp500, country_etf, crypto), top 10% min 10 assets, hold h rows, origins monthly (overlapping for h>21), Sharpe no rf, no costs, MDD from every ceil(h/21)-th origin chain (approximation). NO real baselines yet besides persistence/momentum/equal-weight.
- KEY RESULTS (honest): (1) Paper-style change (base x(t-h), Eq.11) contains h days of KNOWN past: HR~0.70, IC~0.5 for EXAONE but a naive momentum signal (x(t)/x(t-h)) gets IC 0.61-0.67 and HR 0.73-0.77, i.e. EXAONE is below plain momentum and those levels are mostly known history. (2) Forward-only change (base x(t)): HR 0.49-0.50 (coin flip; up-frequency 0.53-0.62), IC -0.01..0.07 (se 0.01-0.05, ~0 for most datasets, crypto 0.072 se 0.023), RelMAE vs zero-change 1.09-1.21 (worse than persistence). (3) Calibration is too narrow: at h=20 q05 hit 0.092, q95 0.915 (90% interval covers ~82%); 1y: q50 hit 0.375 - median under-forecasts because 2020-26 was a rising market (median fwd 1y return +10.9% vs model median -1.3%). WQL/mean|y| grows 0.010 (h=5) -> 0.086 (h=260). Tier 3 results: see outputs/metrics_tier3_portfolio.csv (not yet reviewed in detail).
- Caveats: 2020-2026 single regime sample, one path; IC ses are small-sample; monthly origins overlap; survivorship bias in S&P; no baselines so the paper's rank claims remain untested (needs user OK to download baseline weights; candidates Chronos-Bolt, Chronos-2, TimesFM-2.5, TiRex-1.1 - check sizes first).
- Tier 3 (Sharpe, top-10% by paper-style signal q50/x(t-h)): sp500 h=5: EXAONE 2.53 / momentum 2.60 / equal-weight 1.42; h=20: 1.01/0.93/0.82; h=260: 1.05/1.20/1.08. country_etf and crypto similar: EXAONE ~= momentum, both near/above equal-weight at short h. Because the signal contains the known past, this mostly reflects momentum, consistent with forward IC ~0. Only ~71-83 monthly periods, so differences of a few tenths of Sharpe are within noise (no confidence intervals computed yet).

## Stage 3 addendum: baselines (user approved adding two)
- Installed in .venv: chronos-forecasting 2.3.2, tirex-ts 1.4.2 (+accelerate, scikit-learn, joblib...; torch untouched). Weights: amazon/chronos-bolt-base (821 MB, Apache-2.0), NX-AI/TiRex (141 MB ckpt; license 'other' - check terms before any non-research use). Note: HF repo NX-AI/TiRex is TiRex (v1.1 per paper naming not verified).
- Speed on GTX 1650: EXAONE ~0.015 s/window; TiRex 0.125; Chronos-Bolt 0.2 (OOM at chunk 256 -> chunk 32). So baselines ran on a SUBSET: every 2nd monthly origin, 50 random S&P stocks (seed 0): ~10.7k windows (53,376 window-horizon rows). EXAONE scored on identical rows.
- Re-run: `cd scripts; python run_baselines.py tirex; python run_baselines.py chronos` (resumable; set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True), then `python evaluate_baselines.py` -> outputs/compare_{tier1,ic,calibration}.csv. Both baselines only give q10..q90 (9 levels); Chronos-Bolt >64 steps is autoregressive.
- RESULTS (same windows, mean over dataset x horizon; relmae<1 beats persistence): forward variant: RelMAE TiRex 1.027, Chronos 1.046, EXAONE 1.139; HR 0.524/0.518/0.497; IC ~0 for all (0.014/0.001/0.022). Paper variant: RelMAE 1.028/1.048/1.141; HR 0.739/0.739/0.704; IC 0.577/0.557/0.496 (known past dominates). 80% interval coverage (nominal 0.80): TiRex 0.665, EXAONE 0.619, Chronos 0.593 (all too narrow; Chronos 0.305 at h=260); WQL (lower better): TiRex 0.042, Chronos 0.044, EXAONE 0.048. Tier 3 not run for baselines.
- Context sensitivity (scripts/sensitivity_context.py, planned before seeing results): EXAONE with 260 rows (LG's daily L) instead of 365: RelMAE 1.123 vs 1.139, HR 0.510 vs 0.501 - tiny gain, ranking vs baselines unchanged.
- Not done / caveats: no significance tests or bootstrap CIs (do in Stage 5; differences by origin are correlated); single 2020-26 regime; subset only; persistence reference used for RelMAE may differ from FinVerse; rank claims vs the other 41 models remain untestable. On my data EXAONE does NOT lead TiRex/Chronos-Bolt in point accuracy, which contradicts the paper's Tier-1 ordering (EXAONE #1; TiRex 2nd), but metrics/data differ from FinVerse's.

## Stage 4: DONE (awaiting user approval)
- Re-run: `cd scripts; python make_plots.py` (~1 min, reads existing data/outputs only) -> plots/*.png (10 files). Showcase = 12 series from common.SHOWCASE.
- 01_input_raw (raw close, full history), 02_processed_vs_raw (raw vs processed overlay + 365-row context at origin 2024; the two are identical by construction: close only, truncated 2026-11-19, no fill; panels show context NaN count), 03_point_forecast_{2022,2024} (q50 vs realized, 260-step), 04_quantile_bands_{2022,2024} (21 quantiles as 10 nested bands), 04b (AAPL h=20, q10-q90 bands of EXAONE/TiRex/Chronos at same origins, 41 targets), 05a (EXAONE 21-level calibration per horizon, pooled + per dataset), 05b (hit rates + q10-q90 coverage vs baselines, identical windows), 05c (EXAONE central-interval coverage 50/80/90/98%).
- Baselines have only q10..q90 at the 5 horizons (no full trajectories), so they appear only in 04b/05b, not in the 260-step band plots.
- Visual observations (single origins, anecdotal): at origin 2024 EXAONE q50 drifts down while most series rose (SPY, QQQ, JPM, GLD, GC=F realized above q99 band by year end); consistent with the Stage 3 median under-forecast in the 2020-26 up-market. 05b coverage q10-q90: h=5 0.77/0.76/0.76, h=20 0.68/0.72/0.69, h=65 0.60/0.64/0.67, h=130 0.52/0.63/0.53, h=260 0.52/0.57/0.31 (EXAONE/TiRex/Chronos).
- Colors: EXAONE blue, TiRex orange, Chronos aqua (light theme only; palette not run through validate_palette.js).

## Stage 5: DONE (awaiting user approval)
- Files: REPORT.md (claim-by-claim, verdict table, setup differences), README_REPRODUCE.md (root README.md is upstream's, untouched), requirements.txt (pinned), scripts/reproduce.sh (single command; NOT re-run end to end, only the new scripts bootstrap_ci.py and claim_tests.py were run), scripts/bootstrap_ci.py -> outputs/bootstrap_ci.csv + bootstrap_tier3.csv (month-block bootstrap, B=2000, seed 0), scripts/claim_tests.py -> outputs/claim_tests_{efficiency,crossing,vol,gaps}.csv.
- Verdicts: contradicted A1, A2, A5, D2 (h>5); not supported A3, A6, C3(skill), C4; supported B1(weak), B2, B3(params), C1, C6, D1; partly C2, B4; can't test A4, A7, A8, C5, D3.
- New facts: quantile crossing exists (79/520,025 rows; FRED 0.4%) - corrects the Stage 3 'monotone' note. Latency flat in L (64-512), linear in batch, ~linear in output patches; H=2048 OK (901 MB). EXAONE ~8-13x faster per window than TiRex/Chronos on this GPU.
- Not done: Tier 3 for baselines, Chronos-2/TimesFM, weekly-annual frequencies, CIs for the gap test, accuracy by missingness. Palette not run through validate_palette.js.

## Stage 6 (combined study with teammate's approach): step 1 DONE
- Teammate's file link was truncated; real source = LG's public leaderboard Space `huggingface.co/spaces/LG-AI-Research/FinVerse` (files: results/<model>/result.json + config.json, results/index.json lists 45 model folders incl. chronos-2, chronos-2-synth, chronos-bolt-base, timesfm, tirex...). Saved under data/published/: exaone-forecast_result.json (1934 per-cell records: tier/aspect/scope/category/spec/detail_category/frequency/metric/value/rank vs field, 70 specs), exaone-forecast_config.json, index.json.
- This also contains OTHER models' per-cell results (not yet downloaded) -> A4/A5 rank claims can be partly checked from LG's own published numbers (not my runs). Earlier note 'FinVerse data not public' still true for the raw series; cell results ARE public.
- Teammate's EXAONE_report.md (untracked, not mine, numbers unverified) compares to these cells.
- Next: download the other 44 result.json (small, ~0.4 MB each), build the 70-category public dataset, run EXAONE + baselines, score with FinVerse protocol, combined report. Not started; wait for user go-ahead.

## Stage 6 step 2: LG's published results for all 45 models, DONE (awaiting user OK for next step)
- Fetched: scripts/fetch_published.py -> data/published/models/<model>/{result,config}.json (45 models, 17 MB). Analysis: scripts/published_analysis.py -> outputs/published_*.csv. These are LG's numbers, NOT my reruns. Leaderboard has 45 models (report: 44) and EXAONE avg ranks differ slightly from report Table 7 (6.79/7.72/7.89 vs 6.53/7.45/7.43; TiRex-1.1 7.30/10.05/16.41, rank sum 21 vs 20) -> leaderboard updated after the report.
- Findings from LG's data: EXAONE #1 in all 3 tiers (rank sum 3, next 12 timesfm-3.0). Pairwise win rate EXAONE vs each other model 0.507-0.897 (report: 0.51-0.90, reproduced); CI (spec-bootstrap) includes 0.5 vs tirex-1.1/tirex-2-pretrain/tirex-2-zs. Robustness (2000 resamples of the 70 specs, ranks fixed): EXAONE #1 in tier1 78%, tier2 52%, tier3 68%, all three 37.5%, lowest rank sum 92%. Scope x tier: top-3 in 7 of 8 panels (data has 3 scopes, report says 4/11 panels). Size vs rank: Spearman -0.03 (n=39); Toto 1B/2.5B place 17-24 in tier1 -> A6 supported by LG's data. Ranks recomputed from values match published ranks in 94% of records.
- Raw FinVerse series still unavailable; my own rerun (Stages 3-5) did not reproduce the lead vs TiRex/Chronos-Bolt -> the two sources conflict; reconciling them is the point of the combined report.

## Stage 6 step 3: LaTeX report written (NOT compiled: no TeX engine on this machine)
- REPORT.tex (article, all 10 plots, tables from CSVs via scripts/make_latex_tables.py -> tables/*.tex). Build: `pdflatex REPORT.tex` twice, or upload REPORT.tex + plots/ + tables/ to Overleaf. Static checks done (environments/braces balanced, all figure/table files exist, no non-ASCII).
- Content = REPORT.md + new Section 5 (LG's published results, A1/A4/A5/A6) + data/setup/terms/reproduce sections in the style of the teammate's EXAONE_report.md. Teammate's numbers NOT used.
- Plots 05a (taller) and 05c (legend, caption) regenerated. reproduce.sh now also runs fetch_published, published_analysis, make_latex_tables.
