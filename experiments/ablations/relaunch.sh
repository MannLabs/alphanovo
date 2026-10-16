#!/usr/bin/env bash
set -euo pipefail

case "${1:-help}" in
    smoke|training|inference|figures|all) stage="$1" ;;
    help|-h|--help)
        echo "Usage: bash experiments/ablations/relaunch.sh smoke|training|inference|figures|all"
        echo "Set ABLATION_RUN_ROOT to a fresh absolute directory under this checkout's logs/."
        echo "Inference: ABLATION_INFERENCE_INPUTS (YAML), ABLATION_INFERENCE_STUDIES (space-separated)."
        echo "Figures: ABLATION_FIGURE_STUDY (JSON); optionally ABLATION_BEAM_SPEC (JSON)."
        echo "MASSIVE: ABLATION_INCLUDE_MASSIVE=1, ALPHANOVO_MASSIVE_DATA_ROOT, ALPHANOVO_METAPTCM_EVAL_ROOT."
        echo "MASSIVE inference also requires ABLATION_MASSIVE_INPUTS (YAML)."
        exit 0 ;;
    *) echo "Unknown stage: $1" >&2; exit 2 ;;
esac

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export ABLATION_RUN_ROOT="${ABLATION_RUN_ROOT:?Set an absolute, fresh run root under logs/.}"
[[ "$ABLATION_RUN_ROOT" = /* ]] || { echo "ABLATION_RUN_ROOT must be absolute." >&2; exit 2; }
ABLATION_RUN_ROOT="$(realpath -m -- "$ABLATION_RUN_ROOT")"
case "$ABLATION_RUN_ROOT" in
    "$(pwd -P)/logs/"*) ;;
    *) echo "ABLATION_RUN_ROOT must resolve beneath this checkout's logs/." >&2; exit 2 ;;
esac
variants=(baseline rope_off pseudo_none rope_off_pseudo_none loss_ce_only direction_c_to_n_train bootstrap_none)
variant_sweep="$(IFS=,; echo "${variants[*]}")"
include_massive="${ABLATION_INCLUDE_MASSIVE:-0}"
[[ "$include_massive" = 0 || "$include_massive" = 1 ]]
if [[ "$include_massive" = 1 ]]; then
    : "${ALPHANOVO_MASSIVE_DATA_ROOT:?Set the finalized MASSIVE corpus root.}"
    : "${ALPHANOVO_METAPTCM_EVAL_ROOT:?Set the evaluation root containing Monodelphis_domestica.}"
fi
if [[ "$stage" = inference || "$stage" = all ]]; then
    : "${ABLATION_INFERENCE_INPUTS:?Set an existing checkpoint/dataset YAML.}"
    : "${ABLATION_INFERENCE_STUDIES:?Set space-separated inference study names.}"
    [[ -f "$ABLATION_INFERENCE_INPUTS" ]]
    if [[ "$include_massive" = 1 ]]; then
        : "${ABLATION_MASSIVE_INPUTS:?Set a baseline-architecture inputs YAML for the MASSIVE checkpoint.}"
        [[ -f "$ABLATION_MASSIVE_INPUTS" ]]
    fi
fi
if [[ "$stage" = figures || "$stage" = all ]]; then
    : "${ABLATION_FIGURE_STUDY:?Set an existing figure study JSON with explicit cohorts and bootstrap settings.}"
    [[ -f "$ABLATION_FIGURE_STUDY" ]]
    [[ -z "${ABLATION_BEAM_SPEC:-}" || -f "$ABLATION_BEAM_SPEC" ]]
fi
if [[ "$stage" = inference || "$stage" = all ]]; then
    read -r -a studies <<< "$ABLATION_INFERENCE_STUDIES"
    uv run --no-sync python - "$ABLATION_RUN_ROOT" "$stage" "$include_massive" "$ABLATION_INFERENCE_INPUTS" "${ABLATION_MASSIVE_INPUTS:-}" "$variant_sweep" "${ABLATION_FIGURE_STUDY:-}" "${ABLATION_BEAM_SPEC:-}" "${studies[@]}" <<'PY'
import json
import sys
from pathlib import Path
from experiments.ablations.figures.run import read_study
from experiments.ablations.inference.run import PROFILES, dataset_provenance, load_inputs

root = Path(sys.argv[1])
studies = sys.argv[9:]
if not studies or len(studies) != len(set(studies)) or set(studies) - set(PROFILES):
    raise ValueError(f"Choose unique, nonempty inference studies from {sorted(PROFILES)}.")
expected = {name: str(root / "training" / name / "checkpoints/last.ckpt") for name in sys.argv[6].split(",")}
panels = [(sys.argv[4], studies, expected)]
if sys.argv[3] == "1":
    panels.append((sys.argv[5], ["holdouts"], {"baseline": str(root / "massive-training/massive_baseline/checkpoints/last.ckpt")}))
for path, selected, checkpoints in panels:
    inputs = load_inputs(Path(path), selected)
    for dataset in inputs["datasets"]:
        dataset_provenance(dataset, require_windows="metadata" in selected)
    if sys.argv[2] == "all" and inputs["checkpoints"] != checkpoints:
        raise ValueError(f"The all stage requires checkpoints from this run's training outputs: {path}")
if sys.argv[2] == "all":
    figure = read_study(Path(sys.argv[7]))
    selections = list(figure["models"].values())
    if "direction_comparison" in figure:
        selections.append(figure["direction_comparison"])
    if sys.argv[8]:
        selections.extend(json.loads(Path(sys.argv[8]).read_text())["sources"])
    for selection in selections:
        for key in ("validation_manifest", "test_manifest"):
            if not Path(selection[key]).resolve().is_relative_to(root):
                raise ValueError(f"The all stage requires figure manifests from this run: {selection[key]}")
PY
fi

smoke() {
    [[ ! -e "$ABLATION_RUN_ROOT/smoke" ]]
    uv run --no-sync python -m scripts.train --multirun \
        "+ablations/training=$variant_sweep" +ablations/training/smoke=quick \
        "hydra.sweep.dir=$ABLATION_RUN_ROOT/smoke" 'hydra.sweep.subdir=${ablation.name}'
    for variant in "${variants[@]}"; do
        uv run --no-sync python -m experiments.ablations.run verify-smoke \
            --output-root "$ABLATION_RUN_ROOT/smoke/$variant"
    done
    if [[ "$include_massive" = 1 ]]; then
        [[ ! -e "$ABLATION_RUN_ROOT/massive-smoke" ]]
        uv run --no-sync python -m scripts.train --multirun \
            +ablations/training=baseline +ablations/training/production=massive \
            +ablations/training/smoke=quick \
            "hydra.sweep.dir=$ABLATION_RUN_ROOT/massive-smoke" 'hydra.sweep.subdir=${ablation.name}'
        uv run --no-sync python -m experiments.ablations.run verify-smoke \
            --output-root "$ABLATION_RUN_ROOT/massive-smoke/massive_baseline"
    fi
}

verify_training() {
    uv run --no-sync python - "$@" <<'PY'
import sys
from pathlib import Path
from experiments.ablations.run import TARGET_STEPS, checkpoint_progress

for output in sys.argv[1:]:
    if checkpoint_progress(Path(output)) != TARGET_STEPS:
        raise RuntimeError(f"Incomplete optimizer budget: {output}")
PY
}

training() {
    local runs=()
    for variant in "${variants[@]}"; do
        [[ -f "$ABLATION_RUN_ROOT/smoke/$variant/smoke-report.json" ]]
        runs+=("$ABLATION_RUN_ROOT/training/$variant")
    done
    [[ ! -e "$ABLATION_RUN_ROOT/training" ]]
    uv run --no-sync python -m scripts.train --multirun \
        "+ablations/training=$variant_sweep" +ablations/training/production=reference \
        "hydra.sweep.dir=$ABLATION_RUN_ROOT/training" 'hydra.sweep.subdir=${ablation.name}'
    verify_training "${runs[@]}"
    if [[ "$include_massive" = 1 ]]; then
        [[ -f "$ABLATION_RUN_ROOT/massive-smoke/massive_baseline/smoke-report.json" ]]
        [[ ! -e "$ABLATION_RUN_ROOT/massive-training" ]]
        uv run --no-sync python -m scripts.train --multirun \
            +ablations/training=baseline +ablations/training/production=massive \
            "hydra.sweep.dir=$ABLATION_RUN_ROOT/massive-training" 'hydra.sweep.subdir=${ablation.name}'
        verify_training "$ABLATION_RUN_ROOT/massive-training/massive_baseline"
    fi
}

evaluate_plan() {
    local manifest="$1" phase="$2" count
    local launcher_overrides=()
    if [[ "$phase" = smoke ]]; then
        launcher_overrides=(hydra.launcher.partition=gpudev hydra.launcher.timeout_min=15
            hydra.launcher.additional_parameters.gres=gpu:b200:1)
    fi
    count="$(uv run --no-sync python -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["jobs"]))' "$manifest")"
    uv run --no-sync python -m experiments.ablations.launch --multirun \
        task=inference "task.manifest=$manifest" "task.index=range(0,$count)" \
        "${launcher_overrides[@]}" \
        "hydra.sweep.dir=${manifest%/*}/launcher"
    uv run --no-sync python - "$manifest" "$phase" <<'PY'
import json
import sys
from pathlib import Path
from experiments.ablations.inference.run import validate_smoke_results

for job in json.loads(Path(sys.argv[1]).read_text())["jobs"]:
    execution = json.loads((Path(job["destination"]) / "execution.json").read_text())
    if execution["returncode"] != 0:
        raise RuntimeError(f"Failed inference: {job['destination']}")
    if sys.argv[2] == "smoke":
        print(validate_smoke_results(job))
PY
}

inference_studies() {
    local inputs="$1" destination="$2" study
    shift 2
    uv run --no-sync python - "$inputs" "$destination" "$@" <<'PY'
import sys
from pathlib import Path
from experiments.ablations.figures.evaluate import validate_checkpoint
from experiments.ablations.inference import run

inputs = run.load_inputs(Path(sys.argv[1]), sys.argv[3:])
for checkpoint in inputs["checkpoints"].values():
    validate_checkpoint(Path(checkpoint))
for study in sys.argv[3:]:
    selected = inputs
    if study == "holdouts" and "beam_search" in sys.argv[3:]:
        selected = {**inputs, "checkpoints": {name: path for name, path in inputs["checkpoints"].items() if name != "baseline"}}
    if not selected["checkpoints"]:
        continue
    root = Path(sys.argv[2]) / study
    run.write_plan(run.smoke_plan(selected, root / "smoke", [study]))
    run.write_plan(run.build_plan(selected, root / "full", [study]))
PY
    for study in "$@"; do
        [[ -f "$destination/$study/full/manifest.json" ]] || continue
        evaluate_plan "$destination/$study/smoke/manifest.json" smoke
        evaluate_plan "$destination/$study/full/manifest.json" full
    done
}

inference() {
    local studies
    read -r -a studies <<< "$ABLATION_INFERENCE_STUDIES"
    inference_studies "$ABLATION_INFERENCE_INPUTS" "$ABLATION_RUN_ROOT/inference" "${studies[@]}"
    if [[ "$include_massive" = 1 ]]; then
        inference_studies "$ABLATION_MASSIVE_INPUTS" "$ABLATION_RUN_ROOT/massive-inference" holdouts
    fi
}

figures() {
    local study_digest species_panel
    study_digest="$(sha256sum "$ABLATION_FIGURE_STUDY")"
    uv run --no-sync python -m experiments.ablations.launch --multirun \
        task=figure_refresh hydra/launcher=ablation_dais_cpu_small \
        "task.study=$ABLATION_FIGURE_STUDY" "task.study_sha256=${study_digest%% *}" \
        "task.output_root=$ABLATION_RUN_ROOT/figures" "hydra.sweep.dir=$ABLATION_RUN_ROOT/figures-launcher"
    [[ -f "$ABLATION_RUN_ROOT/figures/panels/coverage.json" ]]
    species_panel="$(uv run --no-sync python -c 'import json,sys; from experiments.ablations.figures.regimes import TEST_REGIMES; study=json.load(open(sys.argv[1])); print(study["validation_dataset"] == "Monodelphis_domestica" and set(study["test_datasets"]) == set(TEST_REGIMES))' "$ABLATION_FIGURE_STUDY")"
    if [[ "$species_panel" = True ]]; then
        uv run --no-sync python -m experiments.ablations.launch --multirun \
            task=figure_regimes hydra/launcher=ablation_dais_cpu_small \
            "task.study=$ABLATION_FIGURE_STUDY" "task.study_sha256=${study_digest%% *}" \
            "task.analysis=$ABLATION_RUN_ROOT/figures/statistics/analysis.json" \
            "task.output_root=$ABLATION_RUN_ROOT/figures-species" "hydra.sweep.dir=$ABLATION_RUN_ROOT/figures-species-launcher"
        [[ -f "$ABLATION_RUN_ROOT/figures-species/by_species/layout.json" ]]
    fi
    if [[ -n "${ABLATION_BEAM_SPEC:-}" ]]; then
        uv run --no-sync python -m experiments.ablations.launch --multirun \
            task=figure_beam_curve hydra/launcher=ablation_dais_cpu_small \
            "task.spec=$ABLATION_BEAM_SPEC" "task.output_root=$ABLATION_RUN_ROOT/beam-curve" \
            "hydra.sweep.dir=$ABLATION_RUN_ROOT/beam-curve-launcher"
        [[ -f "$ABLATION_RUN_ROOT/beam-curve/figures/layout.json" ]]
    fi
}

if [[ "$stage" = all ]]; then
    smoke
    training
    inference
    figures
else
    "$stage"
fi
