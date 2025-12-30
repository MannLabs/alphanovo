#!/usr/bin/env bash
# Script to submit multiple jobs with custom configurations
# Each experiment is defined as a function - all config_* functions are auto-discovered
# Usage: ./gpu_scaling_exp.sh [additional_args...]
# Example: ./gpu_scaling_exp.sh
# Example: ./gpu_scaling_exp.sh --config-path custom.yaml

set -euo pipefail

# All arguments are passed to BASE_SCRIPT
SCRIPT_ARGS=("$@")

# =============================================================================
# PROJECT DIRECTORY SETUP
# =============================================================================
# Determine project root from this script's location (experiments/multi_gpu/)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# Verify we're in the right place
if [[ ! -f "${PROJECT_DIR}/pyproject.toml" ]]; then
    echo "Error: Cannot find pyproject.toml in ${PROJECT_DIR}"
    echo "Make sure this script is in experiments/multi_gpu/ within the project"
    exit 1
fi

# =============================================================================
# DEFAULTS (can be overridden per-experiment)
# =============================================================================
DEFAULT_GPU_TYPE="h200"
DEFAULT_N_NODES=1
DEFAULT_CPUS_PER_GPU=12
DEFAULT_MEM_PER_GPU="243G"
DEFAULT_TIME="1-00:00:00"

# Base script template (absolute path)
BASE_SCRIPT="${PROJECT_DIR}/scripts/training_run_dais.sh"

# =============================================================================
# EXPERIMENT CONFIGURATIONS
# Define each experiment as a function. All config_* functions are auto-discovered.
# Each function sets:
#     - NAME (required) - experiment name for job naming
#     - NUM_GPUS (required) - GPUs per node
#     - HYDRA_OVERRIDES (array, optional)
#     - N_NODES, GPU_TYPE, CPUS_PER_GPU, MEM_PER_GPU, TIME (optional, uses defaults)
# =============================================================================

config_2g_lr5e4() {
    NAME="2g_baseline"
    NUM_GPUS=2
    TIME="0-01:00:00"
    HYDRA_OVERRIDES=(
        "data=dais_metaptcm"
        "training.accumulate_grad_batches=1"
        "data.limit_loaded_files=20"
        "model=test"
        "loaders.train.batch_size=128"
    )
}

config_1g() {
    NAME="1g_baseline"
    NUM_GPUS=1
    TIME="0-01:00:00"
    HYDRA_OVERRIDES=(
        "data=dais_metaptcm"
        "loaders.train.batch_size=128"
        "data.limit_loaded_files=20"
        "model=test"
        "training.accumulate_grad_batches=8"
    )
}

# =============================================================================
# Auto-discover all config_* functions
# =============================================================================
EXPERIMENT_LIST=($(declare -F | awk '/config_/ {print $3}'))

# =============================================================================
# JOB SUBMISSION LOOP (no changes needed below)
# =============================================================================

for config_func in "${EXPERIMENT_LIST[@]}"; do
    # Reset to defaults before loading config
    NAME=""
    NUM_GPUS=""
    HYDRA_OVERRIDES=()
    N_NODES="${DEFAULT_N_NODES}"
    GPU_TYPE="${DEFAULT_GPU_TYPE}"
    CPUS_PER_GPU="${DEFAULT_CPUS_PER_GPU}"
    MEM_PER_GPU="${DEFAULT_MEM_PER_GPU}"
    TIME="${DEFAULT_TIME}"

    # Load experiment config
    "${config_func}"

    # Validate required fields
    if [[ -z "${NAME}" ]]; then
        echo "Error: NAME not set in ${config_func}"
        exit 1
    fi
    if [[ -z "${NUM_GPUS}" ]]; then
        echo "Error: NUM_GPUS not set in ${config_func}"
        exit 1
    fi

    echo "Submitting job: ${NAME}"
    echo "  Nodes: ${N_NODES}, GPUs/node: ${NUM_GPUS} (${GPU_TYPE})"
    echo "  Hydra: ${HYDRA_OVERRIDES[*]:-none}"

    # Build sbatch args - add --exclusive BEFORE --gres for >4 GPUs
    # Create logs directory if it doesn't exist
    mkdir -p "${PROJECT_DIR}/logs/slurm_logs"

    SBATCH_ARGS=(
        --job-name="anovo_${NAME}"
        --nodes="${N_NODES}"
        --chdir="${PROJECT_DIR}"
        --export="ALL,ALPHANOVO_PROJECT_DIR=${PROJECT_DIR}"
        --output="${PROJECT_DIR}/logs/slurm_logs/%x_%j.out"
        --error="${PROJECT_DIR}/logs/slurm_logs/%x_%j.err"
    )
    if [[ "${NUM_GPUS}" -gt 4 ]]; then
        SBATCH_ARGS+=(--exclusive)
    fi
    SBATCH_ARGS+=(
        --gres="gpu:${GPU_TYPE}:${NUM_GPUS}"
        --ntasks-per-node="${NUM_GPUS}"
        --cpus-per-gpu="${CPUS_PER_GPU}"
        --mem-per-gpu="${MEM_PER_GPU}"
        --time="${TIME}"
        --parsable
    )

    # Submit job
    JOB_ID=$(sbatch "${SBATCH_ARGS[@]}" "${BASE_SCRIPT}" "${HYDRA_OVERRIDES[@]}" "${SCRIPT_ARGS[@]}")

    echo "  Submitted as job ID: ${JOB_ID}"
    echo ""
done

echo "All jobs submitted!"
