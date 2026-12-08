# Toolchain for TiRex's official xLSTM CUDA kernels, built once on first use.
TOP5="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_HOME="$TOP5/.venv/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$TOP5/.venv/bin:$PATH"
export LIBRARY_PATH="$TOP5/ext/culink${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST=8.9
# xlstm emits compute_80 PTX only; native sm_89 code avoids driver-side PTX JIT.
export NVCC_APPEND_FLAGS="-gencode arch=compute_89,code=sm_89"
