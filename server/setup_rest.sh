#!/usr/bin/env bash
# Server step 2: LG's scorer environment, LG's FinVerse test data from Hugging Face, the per-series CSVs, and a
# byte-for-byte check against the laptop's copy. Idempotent.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH" UV_CACHE_DIR=/tmp/uv-cache UV_LINK_MODE=copy
P="$HOME/lgfull/Project"
cd "$P"
[ -x finverse_supp/.venv/bin/python ] || uv venv -q -p 3.12 finverse_supp/.venv
SPY=finverse_supp/.venv/bin/python
uv pip install -q -p $SPY -r "$HOME/lgfull/server_finverse_scorer.txt" huggingface_hub
uv pip install -q -p $SPY --no-deps -e finverse_supp/lg/finverse_submission_code_final
$SPY -c "
from huggingface_hub import snapshot_download
snapshot_download('EXAONE-BI/Finverse-Data', repo_type='dataset', allow_patterns=['test_data/*'],
                  revision='01ac73e4f97d14c77581049ed6a0000525699b3c', local_dir='finverse_hf')"
cd top5
[ -d data/finverse ] || ../$SPY generators/finverse_to_csv.py | tail -n 2
../$SPY check_data.py 08f812342e3b88bcd44fd1f05eea6aebef4e8c6d85bcaf02212406dedf0717b2
echo SETUP2_OK
