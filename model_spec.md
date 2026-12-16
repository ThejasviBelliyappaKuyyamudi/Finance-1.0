# EXAONE Finance 1.0: input/output spec

Sources: `config.json` in the HF cache snapshot, `src/exaone_forecast/finance/{forecaster,model,config}.py`, tech report §4, `domains/finance/README.md`.
Entry point: `from exaone_forecast.finance import from_pretrained` -> `EXAONEFinanceForecaster`.

| Item | Spec |
|---|---|
| Parameters | 202,319,520, float32, 12 blocks, d=1024, ff=4096, CNN 512ch kernel 7 × 2 layers, variate MLP 512, up to 16 groups |
| Context length | **512** max (`context_length`). Longer series: only the last 512 values are used. Shorter: left-padded with NaN (treated as missing). |
| Input tensor (model) | `context`: `(B, 512)` float32, NaN = missing. `group_ids`: `(B,)` long. B = number of series (variate-rows). |
| Input (wrapper) | A 1D array/list (one series), a list of 1D arrays of different lengths, or a 2D `(n_series, T)` array. Returns `(n_q, H)` for a single series and `(n_series, n_q, H)` for many. |
| Channels | Univariate: **each series is its own channel/group** (wrapper sets `group_ids = arange(B)`). The architecture supports groups (C variates per group, ≤16 groups), but the released checkpoint wasn't trained with grouping (README "Limitation"). |
| Forecast horizon | 1 to **2048** (`max_output_patches=128` × patch 16). Single forward pass, ⌈H/16⌉ output patches. |
| Patching | Non-overlapping patches of 16 (stride 16) for input and output. Left-padded so the most recent points are patch-aligned. |
| Frequency | **No frequency input.** The model never sees a frequency tag. Time encoding is position relative to the forecast origin (scale 512). Paper's eval geometry: daily L=260 with H∈{5,20,65,130,260}; weekly L=52, H∈{1,4,12,26,52}; monthly L=12, H∈{1,3,6,12,24}; quarterly L=4; annual L=10 (Table 5). Pretraining used these windows, so these are the "natural" settings. |
| Normalization | Done **inside** the model: per-series mean/std over observed values only, then arcsinh (`use_arcsinh: true`); outputs are inverted back to the original scale. Feed raw values on natural scale (prices, rates). |
| Missing values | Encode as NaN. Mask is derived from `isnan`. Masked positions are excluded from the normalization stats and zeroed in the token. No imputation needed. A fully-NaN series would be an edge case I'd check, not assume. |
| Output | `quantile_preds`: `(B, 21, H)` on the original scale. Levels: 0.01, 0.05, 0.10, 0.15, ..., 0.90, 0.95, 0.99 (index 10 = median). Helpers: `.predict`, `.point` (median), `.interval(lower, upper)`. |
| Paper's metrics use | Median (q50) only. |
| Targets in paper | Change-based: Δ = ŷ(t+h)/x(t−p) − 1 (Eq. 11), so inputs should be **levels** (prices/index levels), not returns. Positive values are assumed by this ratio. |
| Exposed but unused | `future_covariates` (the wrapper passes None). |

Open questions I could not resolve from the local files (FinVerse paper not read): exact window start/stride, change periods p, K for the top-K% portfolio, rebalancing/cost assumptions, MASE scaling details, and the data/frequency per asset scope.

## Feasibility

| Question | Answer |
|---|---|
| Weights public? | **Yes.** `LG-AI-Research/EXAONE-Finance-1.0` on Hugging Face, `exaone-finance-1.0.safetensors` (772 MB), already in `~/.cache/huggingface`. |
| Code public? | **Yes.** `github.com/LGAI-Research/EXAONE-Forecast` (local clone, editable install). Code: BSD-3-Clause-LG AI Research. |
| License of weights | EXAONE AI Model License Agreement 1.2-NC: **non-commercial research/education only**. (Per the repo README; I haven't opened the license text on the Hub.) Fine for this study. |
| Training data / FinVerse | Pretraining corpus and generator: not released (as far as the README/report say). FinVerse: separate paper (arXiv 2608.03259); whether the data is downloadable is **unknown, to check in Stage 2**. |
| Model needs | ~0.8 GB weights fp32. CPU or any CUDA GPU. Activation memory grows with batch size; wrapper default `batch_size=1024` may OOM on 4 GB, so use a smaller batch. |
| My machine | i7-10750H (12 threads), 7.6 GB RAM (about 3.8 GB available now), GTX 1650 4 GB (driver 615.78.08), 221 GB free disk. torch 2.15.0+cu132, Python 3.12.16, venv `.venv`. |
| Verdict | **Runs here** (project notes: `from_pretrained()` works on cuda:0, CPU fallback on OOM). Not yet tested in this session. Stage 3 will confirm. |
| Not runnable here | Large baselines (e.g. Toto-2.0 1B/2.5B, TiRex-2, other big models) may not fit 4 GB. Baseline selection happens later. |
