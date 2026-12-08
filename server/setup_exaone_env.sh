#!/usr/bin/env bash
# Server step 1: uv, LG's EXAONE package at the tested commit, and its environment with a CUDA 12.6 PyTorch
# (the Titan X is Maxwell, compute 5.2, which CUDA 13 builds no longer support). Idempotent.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH" UV_CACHE_DIR=/tmp/uv-cache UV_LINK_MODE=copy
P="$HOME/lgfull/Project"
mkdir -p "$P" && cd "$P"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d EXAONE-Forecast ] || git clone -q https://github.com/LGAI-Research/EXAONE-Forecast.git
git -C EXAONE-Forecast checkout -q 1ef132e6db6636bf518384946b0b966cda2fd396
[ -x EXAONE-Forecast/.venv/bin/python ] || uv venv -q -p 3.12 EXAONE-Forecast/.venv
PY=EXAONE-Forecast/.venv/bin/python
uv pip install -q -p $PY torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
uv pip install -q -p $PY -r "$HOME/lgfull/server_exaone.txt"
uv pip install -q -p $PY --no-deps -e EXAONE-Forecast
$PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.get_arch_list())"
echo SETUP_OK
