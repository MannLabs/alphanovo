#!/bin/bash
#SBATCH --job-name=proteobench-complete-dda
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=2
#SBATCH --threads-per-core=2
#SBATCH --mem=32G
#SBATCH --time=01:00:00

set -euo pipefail
repository_root=$1
source_root=$2
cd "$source_root"
export PYTHONPATH="$source_root"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
sha256sum --quiet --check SOURCE.sha256
exec uv run --project "$repository_root" --no-sync --with "$repository_root/outputs/proteobench/references/ProteoBench" \
    python -m experiments.proteobench.complete --settings "$source_root/experiments/proteobench/settings.yaml"
