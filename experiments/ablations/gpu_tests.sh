#!/usr/bin/env bash
set -euo pipefail

ABLATION_REPOSITORY="${ABLATION_REPOSITORY:-${SLURM_SUBMIT_DIR:?}}"
cd "$ABLATION_REPOSITORY"
export UV_PROJECT_ENVIRONMENT="${ABLATION_ENVIRONMENT:-$ABLATION_REPOSITORY/.venv}"
export PYTHONPATH="$ABLATION_REPOSITORY${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="${ABLATION_CACHE_ROOT:-/dais/fs/scratch/$USER/ablations-cache}"
export UV_CACHE_DIR="$XDG_CACHE_HOME/uv"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba"
export WANDB_CACHE_DIR="$XDG_CACHE_HOME/wandb"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export NUMBA_DISABLE_JIT=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export DDP_TIMEOUT_SECONDS=60
unset SLURM_NTASKS SLURM_PROCID SLURM_LOCALID SLURM_NODEID SLURM_JOB_ID SLURM_STEP_ID
exec uv run --no-sync pytest -n 0 -q \
    tests/unit/test_training_session.py::test_rng_restoration_accepts_rng_tensors_loaded_onto_cuda \
    'tests/unit/test_training_session.py::test_distributed_resume_selects_each_ranks_stream_snapshot[gpu]' \
    tests/unit/test_rope_ablation.py::test_zero_rotary_flash_varlen_matches_padded_model
