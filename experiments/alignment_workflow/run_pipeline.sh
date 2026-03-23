#!/usr/bin/env bash
#SBATCH --job-name=mmseqs_pipeline
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=6:00:00
#SBATCH --output=experiments/alignment_workflow/results/slurm_%A_%a.log
#SBATCH --array=0-7
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"

DATASETS=(
    peter_swissprot
    peter_personal
    peter_hybrid
    pig_on_human
    human_on_pig
    mouse_on_human
    human_on_mouse
    dark_elledge
)

DATASET="${DATASETS[$SLURM_ARRAY_TASK_ID]}"
echo "Running dataset: $DATASET (array task $SLURM_ARRAY_TASK_ID)"

uv run python experiments/alignment_workflow/run_pipeline.py \
    --output-dir experiments/alignment_workflow/results \
    --datasets "$DATASET"
