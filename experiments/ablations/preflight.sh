#!/usr/bin/env bash
set -euo pipefail

ABLATION_REPOSITORY="${ABLATION_REPOSITORY:-${SLURM_SUBMIT_DIR:?}}"
export ABLATION_REPOSITORY
cd "$ABLATION_REPOSITORY"
bash experiments/ablations/run.sh check-gpus --devices "${SLURM_NTASKS:?}"
bash experiments/ablations/gpu_tests.sh
exec bash experiments/ablations/run.sh smoke --variant baseline --profile quick "$@"
