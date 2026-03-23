#!/usr/bin/env bash
#SBATCH --job-name=peter_ind
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=experiments/alignment_workflow/results/peter_per_individual/slurm_%A_%a.log
#SBATCH --array=0-53
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"

DATASET=$(uv run python -c "
import sys; sys.path.insert(0, 'experiments/alignment_workflow')
from run_pipeline import load_datasets, expand_peter_per_individual
_, peter_query_dir, peter_references = load_datasets()
ds = expand_peter_per_individual(peter_query_dir, peter_references)
print(ds[$SLURM_ARRAY_TASK_ID].name)
")

echo "Running dataset: $DATASET (array task $SLURM_ARRAY_TASK_ID)"

uv run python experiments/alignment_workflow/run_pipeline.py \
    --peter-per-individual \
    --output-dir experiments/alignment_workflow/results/peter_per_individual \
    --datasets "$DATASET"
