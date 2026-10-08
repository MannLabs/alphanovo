#!/usr/bin/env bash
set -euo pipefail

ABLATION_REPOSITORY="${ABLATION_REPOSITORY:-${SLURM_SUBMIT_DIR:?}}"
cd "$ABLATION_REPOSITORY"
export UV_PROJECT_ENVIRONMENT="${ABLATION_ENVIRONMENT:-$ABLATION_REPOSITORY/.venv}"
export PYTHONPATH="$ABLATION_REPOSITORY${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export XDG_CACHE_HOME="${ABLATION_CACHE_ROOT:-$ABLATION_REPOSITORY/logs/ablations/training/massive_deleaked/cache}"
export UV_CACHE_DIR="$XDG_CACHE_HOME/uv"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba"
export WANDB_CACHE_DIR="$XDG_CACHE_HOME/wandb"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export OMP_NUM_THREADS=12
export MKL_NUM_THREADS=12
export OPENBLAS_NUM_THREADS=1
export NUMBA_DISABLE_JIT=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export DDP_TIMEOUT_SECONDS=600
uv run --no-sync python experiments/ablations/run.py check-gpus --devices "${SLURM_NTASKS:?}"
exec uv run --no-sync python -m experiments.ablations.training.massive session "$@"
