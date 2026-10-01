#!/usr/bin/env bash
set -euo pipefail

module load gcc/12 cuda/12.8
ABLATION_REPOSITORY="${ABLATION_REPOSITORY:-${SLURM_SUBMIT_DIR:?}}"
cd "$ABLATION_REPOSITORY"
export UV_PROJECT_ENVIRONMENT="${ABLATION_ENVIRONMENT:-$ABLATION_REPOSITORY/.venv}"
export MAX_JOBS="${SLURM_CPUS_PER_TASK:?}"
export NVCC_THREADS=1
export FLASH_ATTN_CUDA_ARCHS="90;100"
export FLASH_ATTENTION_FORCE_BUILD=TRUE
: "${FLASH_SOURCE_DIR:?Set the extracted FlashAttention source directory}"
: "${ABLATION_OUTPUT_DIR:?Set an ignored wheel output directory}"
export FLASH_SOURCE_DIR ABLATION_OUTPUT_DIR
exec uv run --no-sync --with setuptools --with wheel --with ninja python -c \
    'import os, pathlib, subprocess; import ninja; os.environ["PATH"] = str(pathlib.Path(ninja.BIN_DIR)) + os.pathsep + os.environ["PATH"]; subprocess.run(["uv", "build", "--wheel", "--no-build-isolation", os.environ["FLASH_SOURCE_DIR"], "--out-dir", os.environ["ABLATION_OUTPUT_DIR"]], check=True)'
