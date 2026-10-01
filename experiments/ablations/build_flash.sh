#!/usr/bin/env bash
set -euo pipefail

module load gcc/12 cuda/12.8
ABLATION_REPOSITORY="${ABLATION_REPOSITORY:-${SLURM_SUBMIT_DIR:?}}"
cd "$ABLATION_REPOSITORY"
export UV_PROJECT_ENVIRONMENT="${ABLATION_ENVIRONMENT:-$ABLATION_REPOSITORY/.venv}"
export MAX_JOBS="${SLURM_CPUS_PER_TASK:?}"
export NVCC_THREADS=1
export FLASH_ATTN_CUDA_ARCHS=90
export FLASH_ATTENTION_FORCE_BUILD=TRUE
exec uv run --no-sync --with setuptools --with wheel --with ninja \
    --with torchdata==0.11.0 --with torch==2.10.0 python -c \
    'import os, pathlib, subprocess, sys; import ninja; os.environ["PATH"] = str(pathlib.Path(ninja.BIN_DIR)) + os.pathsep + os.environ["PATH"]; subprocess.run(["uv", "run", "--no-sync", "--no-build-isolation", "--with", "flash-attn==2.8.3", "--with", "torch==2.10.0", "--with", "torchdata==0.11.0", "python", "-c", "import torch, flash_attn; print(torch.__version__, flash_attn.__version__)"], check=True)'
