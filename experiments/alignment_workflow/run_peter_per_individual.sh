#!/usr/bin/env bash
#SBATCH --job-name=peter_ind
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=experiments/alignment_workflow/results/peter_per_individual/slurm_%A_%a.log
#SBATCH --array=0-53
set -euo pipefail

cd /fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/mmseqs_workflow

export PATH="/fs/pool/pool-hartout/.software/mmseqs/bin:$PATH"

DATASET=$(uv run python -c "
import sys; sys.path.insert(0, 'experiments/alignment_workflow')
from run_pipeline import expand_peter_per_individual
ds = expand_peter_per_individual()
print(ds[$SLURM_ARRAY_TASK_ID].name)
")

echo "Running dataset: $DATASET (array task $SLURM_ARRAY_TASK_ID)"

uv run python experiments/alignment_workflow/run_pipeline.py \
    --peter-per-individual \
    --output-dir experiments/alignment_workflow/results/peter_per_individual \
    --datasets "$DATASET"
