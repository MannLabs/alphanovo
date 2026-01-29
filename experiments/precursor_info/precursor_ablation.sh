#!/usr/bin/env bash
# Precursor information ablation experiments
# Usage: ./precursor_ablation.sh [additional_args...]
#
# Compares baseline (precursor mass and charge enabled) vs ablated (zeroed out)

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${PROJECT_DIR}"

# Source reusable training functions
source "${PROJECT_DIR}/scripts/training_functions.sh"

# Detect cluster
HOSTNAME=$(hostname)
case "$HOSTNAME" in
    hpcl*)        DEFAULT_GPU_TYPE="h100"; DEFAULT_PARTITION="p.hpcl94g" ;;
    *dais*|dnode*) DEFAULT_GPU_TYPE="h200"; DEFAULT_PARTITION="" ;;
    *raven*|r*)   DEFAULT_GPU_TYPE="a100"; DEFAULT_PARTITION="" ;;
    *)            DEFAULT_GPU_TYPE=""; DEFAULT_PARTITION="" ;;
esac

# =============================================================================
# EXPERIMENT CONFIGURATIONS
# =============================================================================

### ================================================
### Baseline - precursor mass and charge enabled
### ================================================

config_precursor_baseline() {
    NAME="precursor_baseline"
    NUM_GPUS=8
    NUM_NODES=1
    TIME="23:30:00"
    HYDRA_OVERRIDES=(
        "data=dais_metaptcm"
        "model.dim_model=768"
        "model.context_conditioning.enabled=false"
        "model.precursor_encoding.include_mass=true"
        "model.precursor_encoding.include_charge=true"
        "model.precursor_encoding.include_rt=false"
        "model.precursor_encoding.mode=concat"
        "loaders.train.batch_size=120"
        "training.accumulate_grad_batches=1"
        "training.schedule_type=cosine"
        "training.validate_before_training=false"
        "training.max_epochs=10"
    )
}

### ================================================
### Ablated - precursor mass and charge disabled
### ================================================

config_precursor_ablated() {
    NAME="precursor_ablated"
    NUM_GPUS=8
    NUM_NODES=1
    TIME="23:30:00"
    HYDRA_OVERRIDES=(
        "data=dais_metaptcm"
        "model.dim_model=768"
        "model.context_conditioning.enabled=false"
        "model.precursor_encoding.include_mass=false"
        "model.precursor_encoding.include_charge=false"
        "model.precursor_encoding.include_rt=false"
        "model.precursor_encoding.mode=concat"
        "loaders.train.batch_size=120"
        "training.accumulate_grad_batches=1"
        "training.schedule_type=cosine"
        "training.validate_before_training=false"
        "training.max_epochs=10"
    )
}


# =============================================================================
# MAIN LOOP
# =============================================================================

# Auto-discover config functions
EXPERIMENT_LIST=($(declare -F | awk '/config_/ {print $3}'))

# Pass additional args to all experiments
SCRIPT_ARGS=("$@")

for config_func in "${EXPERIMENT_LIST[@]}"; do
    (
        # Reset defaults
        NAME=""
        NUM_GPUS=8
        NUM_NODES=1
        TIME="23:30:00"
        HYDRA_OVERRIDES=()
        GPU_TYPE="${DEFAULT_GPU_TYPE}"
        PARTITION="${DEFAULT_PARTITION}"

        # Load config
        "${config_func}"

        if [[ -z "${NAME}" ]]; then
            echo "Error: NAME not set in ${config_func}"
            exit 1
        fi

        # Setup experiment state (ID, directories, etc.)
        setup_experiment "${NAME}"

        echo "----------------------------------------------------------------"
        echo "Submitting: ${NAME}"
        echo "  GPUs: ${NUM_GPUS} (${GPU_TYPE})"
        echo "  Experiment ID: ${EXPERIMENT_ID}"
        echo "----------------------------------------------------------------"

        # Build sbatch command
        SBATCH_ARGS=(
            --job-name="anovo_${NAME}"
            --nodes="${NUM_NODES}"
            --ntasks-per-node="${NUM_GPUS}"
            --cpus-per-gpu=12
            --mem-per-gpu=243G
            --time="${TIME}"
            --output="logs/slurm_logs/%j_%x.out"
            --error="logs/slurm_logs/%j_%x.err"
            --export="ALL,CHECKPOINT_DIR=${CHECKPOINT_DIR}"
            # Requeueing support
            $(get_requeue_sbatch_args)
        )
        [[ -n "${GPU_TYPE}" ]] && SBATCH_ARGS+=(--gres="gpu:${GPU_TYPE}:${NUM_GPUS}")
        [[ -n "${PARTITION}" ]] && SBATCH_ARGS+=(--partition="${PARTITION}")
        [[ "${NUM_GPUS}" -gt 4 ]] && SBATCH_ARGS+=(--exclusive)

        # Build Hydra
        HYDRA_ARGS=(
            "${HYDRA_OVERRIDES[@]}"
            "compute.devices=${NUM_GPUS}"
            "compute.num_nodes=${NUM_NODES}"
            # Experiment tracking and checkpoint resumption
            $(get_experiment_hydra_args "${NAME}")
        )

        sbatch "${SBATCH_ARGS[@]}" scripts/train_slurm.sh "${HYDRA_ARGS[@]}" "${SCRIPT_ARGS[@]}"

        print_resume_instructions "$0"
        echo ""
    )
done

echo "All experiments submitted."
