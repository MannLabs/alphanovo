#!/bin/bash
#SBATCH --job-name=proteobench-comparison-plots
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=2
#SBATCH --threads-per-core=2
#SBATCH --mem=4G
#SBATCH --time=00:05:00

set -euo pipefail
source_root=$1
python_executable=$2
shift 2
cd "$source_root"
export PYTHONPATH="$source_root"
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
sha256sum --quiet --check SOURCE.sha256
exec "$python_executable" -m experiments.proteobench.plots "$@"
