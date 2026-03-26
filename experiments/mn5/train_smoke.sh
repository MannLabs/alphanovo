#!/bin/bash
# =============================================================================
# AlphaNovo Smoke Test on MareNostrum 5
# =============================================================================
#
# Single-node (4x H100 64GB) smoke test using acc_debug QoS (2h limit).
#
# Usage:
#   sbatch experiments/mn5/train_smoke.sh +mn5=maskgit_smoke
#
# =============================================================================
#SBATCH --job-name=alphanovo_smoke
#SBATCH --account=ehpc608
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:4
#SBATCH --time=02:00:00
#SBATCH --output=logs/mn5/smoke_%j.out
#SBATCH --error=logs/mn5/smoke_%j.err

set -euo pipefail

# === Configuration ===
PROJECT_DIR="${SLURM_SUBMIT_DIR}"
CONTAINER="/gpfs/projects/ehpc608/containers/python-3.12.sif"
VENV_DIR="/gpfs/projects/ehpc608/${USER}/alphanovo_venv"
DATA_PREFIX="/gpfs/projects/ehpc608/metaptcm"
CHECKPOINT_DIR="/gpfs/projects/ehpc608/${USER}/checkpoints/${SLURM_JOB_ID}"
LOG_DIR="${PROJECT_DIR}/logs/mn5"

# === Pre-flight checks ===
echo "============================================"
echo "Job ${SLURM_JOB_ID} started on $(hostname) at $(date)"
echo "Nodes: ${SLURM_JOB_NODELIST}"
echo "Tasks: ${SLURM_NTASKS} (${SLURM_NTASKS_PER_NODE} per node)"
echo "Container: ${CONTAINER}"
echo "Venv: ${VENV_DIR}"
echo "Checkpoint dir: ${CHECKPOINT_DIR}"
echo "Args: $*"
echo "============================================"

if [[ ! -f "${CONTAINER}" ]]; then
    echo "ERROR: Container not found at ${CONTAINER}"
    exit 1
fi

if [[ ! -d "${VENV_DIR}" ]]; then
    echo "ERROR: Venv not found at ${VENV_DIR}"
    exit 1
fi

if [[ ! -d "${DATA_PREFIX}" ]]; then
    echo "ERROR: Data prefix not found at ${DATA_PREFIX}"
    exit 1
fi

mkdir -p "${LOG_DIR}"
mkdir -p "${CHECKPOINT_DIR}"

# === Load modules ===
module load singularity/3.11.5

# === NCCL configuration ===
export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=0

# === Run training ===
srun singularity exec \
    --nv \
    --bind /gpfs:/gpfs \
    --pwd "${PROJECT_DIR}" \
    --env SINGULARITY_TMPDIR="/tmp/${USER}_singularity" \
    --env TMPDIR="/tmp/${USER}_singularity" \
    --env WANDB_API_KEY="${WANDB_API_KEY:-}" \
    --env WANDB_MODE="${WANDB_MODE:-offline}" \
    --env NCCL_DEBUG="${NCCL_DEBUG}" \
    --env NCCL_IB_DISABLE="${NCCL_IB_DISABLE}" \
    "${CONTAINER}" \
    bash -c "
        mkdir -p /tmp/${USER}_singularity
        source ${VENV_DIR}/bin/activate
        python scripts/train.py \
            training.checkpoint.model_save_folder_path=${CHECKPOINT_DIR} \
            logs.prefix=${LOG_DIR} \
            $*
    "

echo "Job ${SLURM_JOB_ID} finished at $(date)"
