#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "Usage: sbatch evaluate.sh MANIFEST [INDEX]" >&2
    exit 2
fi
INFERENCE_REPOSITORY="${ABLATION_REPOSITORY:-${SLURM_SUBMIT_DIR:-}}"
if [[ -z "$INFERENCE_REPOSITORY" ]]; then
    INFERENCE_REPOSITORY="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
fi
cd "$INFERENCE_REPOSITORY"
export UV_PROJECT_ENVIRONMENT="${ABLATION_ENVIRONMENT:-$INFERENCE_REPOSITORY/.venv}"
export PYTHONPATH="$INFERENCE_REPOSITORY${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS=1
export NUMBA_DISABLE_JIT=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec uv run --no-sync python experiments/ablations/inference/run.py run \
    --manifest "$1" --index "${SLURM_ARRAY_TASK_ID:-${2:-0}}" --execute
