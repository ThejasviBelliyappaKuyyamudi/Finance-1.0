# TASK (saved from the user's original brief; read NOTES.md first, then this)

Goal: reproduce and test the claims of EXAONE Finance (arXiv 2609.04239) using real public data. Work in stages; the user says which stage to do; do ONLY that stage, then stop and wait for approval. Update NOTES.md at the end of every stage (decisions, file paths, re-run commands, done, open problems; keep it short).

Rules: write code to files, don't paste big outputs (show ~20 lines or a summary); be honest, never tune to make EXAONE look good; don't guess, check source or ask; tell the user before any download over ~2 GB or any paid API use. NO fabricated/synthetic/simulated data. Raw data untouched in data/raw/, cleaned in data/processed/, log transformations. No future leakage; state the context/target boundary.

## Stage 3: Get the model running
- Install the model and its pinned dependencies, load the official weights.
- Run inference end to end on the real Stage 2 data. Debug until it works.
- Reproduce the paper's evaluation setup as closely as possible (metrics, horizons, normalization). Document every difference.
- Save predictions, including all quantile outputs, to outputs/ (parquet/CSV).

## Stage 4: Plots (PNG in plots/, one script regenerates all; labeled, units, date axes)
1. Input data: raw series as downloaded.
2. Processed data: what goes into the model, next to the raw data.
3. Model output: point forecast vs realized values.
4. Quantile heads: every output quantile as bands around the forecast, actuals overlaid.
5. Calibration/coverage: how often the real value falls inside each quantile band vs nominal.

## Stage 5: Claim-by-claim report
REPORT.md going through every claim in claims.md: supported / contradicted / can't test, with numbers. State where my setup differs from the authors' and how that could change results. Include a README with a single command to reproduce everything and a pinned requirements file.
