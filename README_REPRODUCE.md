# Reproducing the EXAONE Finance independent test

(The repository's own `README.md` is the upstream project README and is left untouched.)

**One command:** `bash scripts/reproduce.sh`  (after the install below; ~2 h on an i7 + GTX 1650 4 GB, needs internet)

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e ".[finance]"
bash scripts/reproduce.sh
```

- Result write-up: `REPORT.md`. Claims list: `claims.md`. Model I/O notes: `model_spec.md`. Data provenance: `DATA_SOURCES.md`, `data/processed/TRANSFORMS.md`.
- Outputs: `outputs/` (forecasts, metrics, `bootstrap_ci.csv`, `claim_tests_*.csv`), `plots/` (10 PNGs).
- Live data will not reproduce the reported numbers exactly: Yahoo/FRED/Binance history is re-downloaded, and the reported run ended 2026-11-19.
  `data/raw/manifest.json` records what was fetched; skip `fetch_data.py` to reuse the saved raw files.
- Weights are non-commercial use only (EXAONE); TiRex weights have license "other"; Chronos-Bolt is Apache-2.0.
- Seeds: S&P 50-stock baseline subset seed 0; bootstrap seed 0; gap-test seed 0. GPU kernels may give tiny float differences.
- Fallback to CPU: change `device="cuda:0"` in the scripts if the GPU runs out of memory.
