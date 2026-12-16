#!/usr/bin/env bash
# One command to rebuild every number and plot:  bash scripts/reproduce.sh
# Needs: internet (data + weights), a CUDA GPU (4 GB is enough), ~2 h total. Steps are resumable.
set -euo pipefail
cd "$(dirname "$0")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python fetch_data.py                 # raw data -> data/raw (skips what is in manifest.json; live data will differ from the reported run)
python process_data.py               # -> data/processed
python run_inference.py              # EXAONE Finance forecasts (~17 min)
python run_inference.py showcase     # full trajectories for 12 series
python run_baselines.py tirex        # baselines on the common subset
python run_baselines.py chronos
python sensitivity_context.py        # context 260 vs 365
python evaluate.py                   # metrics_*.csv
python evaluate_baselines.py         # compare_*.csv
python bootstrap_ci.py               # bootstrap_ci.csv, bootstrap_tier3.csv
python claim_tests.py                # efficiency, gaps, crossing, volatility strata
python fetch_published.py            # LG's published per-cell results, all models -> data/published
python published_analysis.py         # outputs/published_*.csv
python make_plots.py                 # plots/*.png
python make_latex_tables.py          # tables/*.tex (then: cd ..; pdflatex REPORT.tex, twice)
