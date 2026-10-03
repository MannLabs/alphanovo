#!/usr/bin/env bash
set -euo pipefail

FIGURE_REPOSITORY="${ABLATION_REPOSITORY:-${SLURM_SUBMIT_DIR:?}}"
cd "$FIGURE_REPOSITORY"
export UV_PROJECT_ENVIRONMENT="${ABLATION_ENVIRONMENT:-$FIGURE_REPOSITORY/.venv}"
export PYTHONPATH="$FIGURE_REPOSITORY${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$FIGURE_REPOSITORY/logs/ablations/figures/matplotlib"
exec uv run --no-sync python -m experiments.ablations.figures.run refresh "$@"
