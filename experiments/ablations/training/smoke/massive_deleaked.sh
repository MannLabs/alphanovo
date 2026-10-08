#!/usr/bin/env bash
#SBATCH --job-name=massive-deleaked-smoke
#SBATCH --partition=gpudev
#SBATCH --gres=gpu:b200:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --output=logs/ablations/training/smoke/massive-deleaked-%j.out

set -euo pipefail

ABLATION_REPOSITORY="${ABLATION_REPOSITORY:-${SLURM_SUBMIT_DIR:?}}"
ABLATION_SMOKE_OUTPUT="${1:?Pass a fresh smoke output directory.}"
shift
export ALPHANOVO_MASSIVE_DATA_ROOT="${ALPHANOVO_MASSIVE_DATA_ROOT:?Set the finalized dataset root.}"
export ALPHANOVO_METAPTCM_EVAL_ROOT="${ALPHANOVO_METAPTCM_EVAL_ROOT:?Set the evaluation root containing dataset_info.json.}"
export ABLATION_CACHE_ROOT="${ABLATION_CACHE_ROOT:-$ABLATION_REPOSITORY/logs/ablations/training/smoke/cache}"
export HF_HOME="$ABLATION_CACHE_ROOT/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"

exec bash "$ABLATION_REPOSITORY/experiments/ablations/run.sh" smoke \
    --variant baseline --profile quick --output-root "$ABLATION_SMOKE_OUTPUT" \
    --override data=massive_metaptcm_deleaked_hf \
    --override data.version=massive_metaptcm_deleaked \
    --override "data.training_data_path=$ALPHANOVO_MASSIVE_DATA_ROOT/train" \
    --override "data.validation_data_path=$ALPHANOVO_METAPTCM_EVAL_ROOT/Monodelphis_domestica" \
    --override data.context_path=null \
    --override model.precursor_encoding.include_rt=false \
    --override compute.devices=1 \
    --override ablation.name=massive_baseline \
    --override "logs.wandb.id=massive-smoke-${SLURM_JOB_ID:?}" \
    "$@"
