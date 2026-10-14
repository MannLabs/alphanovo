#!/bin/bash
#SBATCH --job-name=proteobench-alphanovo
#SBATCH --partition=p.hpcl91
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00

set -euo pipefail
source_root=$1
python_executable=$2
shift 2
cd "$source_root"
export PYTHONPATH="$source_root"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
sha256sum --quiet --check SOURCE.sha256
exec "$python_executable" -m experiments.proteobench.infer "$@"
