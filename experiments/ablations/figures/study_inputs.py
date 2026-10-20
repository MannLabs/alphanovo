"""Load ablation study sources and select aligned training and inference panels."""

import json
from pathlib import Path

from experiments.ablations.figures.inference_results import InferenceSelection, PairedSpectrumCorrectness
from experiments.ablations.inference.validation import training_variants

LABELS = {
    "baseline": "Baseline",
    "rope_off": "No RoPE",
    "pseudo_none": "No precursor pseudo peaks",
    "rope_off_pseudo_none": "No RoPE or precursor pseudo peaks",
    "loss_ce_only": "No auxiliary losses",
    "direction_c_to_n_train": "C-to-N training only (10 beams)",
    "bootstrap_none": "No training-data expansion",
    "peaks_200": "200 peaks per spectrum",
    "massive_deleaked": "MassiveKB",
    "direction_n_to_c": "N-to-C only (10 beams)",
    "direction_c_to_n": "C-to-N only (10 beams)",
    "pooled": "Pooled baseline (5 + 5 beams)",
    "no_beam_search": "No beam search (constrained greedy)",
}


def read_study(path: Path) -> dict:
    """Read explicit evaluation sources and bootstrap settings without selecting replacements."""
    study = json.loads(path.read_text())
    required = training_variants()
    supplied = set(study["models"])
    if not required <= supplied or supplied - required - {"massive_deleaked", "peaks_200"}:
        raise ValueError("The study must declare every training variant and only supported additional comparisons.")
    if not 1000 <= study["bootstrap"]["replicates"] <= 10000:
        raise ValueError("Choose between 1,000 and 10,000 bootstrap replicates.")
    if len(set(study["test_datasets"])) != len(study["test_datasets"]) or not study["test_datasets"]:
        raise ValueError("Declare a nonempty, unique test dataset cohort.")
    for model in study["models"].values():
        if "prediction_variant" in model and model["prediction_variant"] not in required:
            raise ValueError("Prediction variants must identify an existing training architecture.")
        for split in ("validation", "test"):
            if not Path(model[f"{split}_manifest"]).is_absolute():
                raise ValueError("Evaluation manifests must have absolute paths.")
    if "direction_comparison" in study:
        _validate_direction_comparison(study["direction_comparison"])
    return study


def _validate_direction_comparison(comparison: dict) -> None:
    if comparison["total_beams"] != 20:
        raise ValueError("The common joint baseline requires twenty total direction beams.")
    for split in ("validation", "test"):
        if not Path(comparison[f"{split}_manifest"]).is_absolute():
            raise ValueError("Direction evaluation manifests must have absolute paths.")


def study_labels(study: dict) -> dict[str, str]:
    """Label the declared direction comparison with its actual beam budget."""
    labels = dict(LABELS)
    if "direction_comparison" in study:
        labels.update(
            pooled="Pooled baseline (10 + 10 beams)",
            direction_n_to_c="N-to-C only (20 beams)",
            direction_c_to_n="C-to-N only (20 beams)",
        )
    return labels


def validate_direction_budget(panel: PairedSpectrumCorrectness, family: str, study: dict) -> None:
    """Reject mislabeled common-baseline predictions using completed-job settings."""
    if family != "inference/directions" or "direction_comparison" not in study:
        return
    for dataset, settings in panel.metadata.items():
        for alias, values in settings.items():
            directions = ["n_to_c", "c_to_n"] if alias == "pooled" else [alias.removeprefix("direction_")]
            if values["total_beams"] != 20 or set(values["decoder_directions"]) != set(directions):
                raise ValueError(f"Direction beam budget differs from the common baseline: {dataset}/{alias}.")


def validate_inference_checkpoints(panel: PairedSpectrumCorrectness, family: str) -> None:
    """Require inference comparisons to reuse their reference checkpoint identity."""
    if not family.startswith("inference/"):
        return
    for dataset, settings in panel.metadata.items():
        checkpoint = settings[panel.reference]["manifest_checkpoint"]
        for alias, values in settings.items():
            if values["manifest_checkpoint"] != checkpoint:
                raise ValueError(f"Inference checkpoint differs from the reference: {dataset}/{alias}.")


def panel_groups(study: dict) -> list[tuple[str, str, list[str], dict, str]]:
    """Select training ablations, matched-beam directions, and beam-search settings."""
    panels = [
        (f"Validation: {study['validation_dataset'].replace('_', ' ')}", "validation", [study["validation_dataset"]])
    ]
    panels.append(("Test: all four species", "test", study["test_datasets"]))
    panels.extend((f"Test: {name.replace('_', ' ')}", "test", [name]) for name in study["test_datasets"])
    groups = []
    for name, split, datasets in panels:
        training = {
            variant: InferenceSelection(
                Path(sources[f"{split}_manifest"]),
                variant=sources.get("prediction_variant", variant),
                profile="holdouts",
            )
            for variant, sources in study["models"].items()
        }
        groups.append(("training", name, datasets, training, "baseline"))
        baseline = Path(study["models"]["baseline"][f"{split}_manifest"])
        directions = {
            alias: InferenceSelection(baseline, variant="baseline", profile=profile)
            for alias, profile in (
                ("pooled", "direction_pooled"),
                ("direction_n_to_c", "direction_n_to_c"),
                ("direction_c_to_n", "direction_c_to_n"),
            )
        }
        if "direction_comparison" in study:
            comparison = study["direction_comparison"]
            directions = {
                "pooled": InferenceSelection(baseline, variant="baseline", profile="holdouts"),
                **{
                    alias: InferenceSelection(
                        Path(comparison[f"{split}_manifest"]), variant="baseline", profile=f"{alias}_20"
                    )
                    for alias in ("direction_n_to_c", "direction_c_to_n")
                },
            }
        groups.append(("inference/directions", name, datasets, directions, "pooled"))
        search = {
            "baseline": InferenceSelection(baseline, variant="baseline", profile="holdouts"),
            "no_beam_search": InferenceSelection(
                Path(study["models"]["baseline"]["validation_manifest"]),
                variant="baseline",
                profile="no_beam_search",
            ),
        }
        groups.append(("inference/beam_search", name, datasets, search, "baseline"))
    return groups


def selection_ready(selection: InferenceSelection, datasets: list[str]) -> bool:
    """Allow a labelled preview to omit pending work while keeping failures visible."""
    if not selection.manifest.exists():
        return False
    record = json.loads(selection.manifest.read_text())
    jobs = [
        job
        for job in record["jobs"]
        if job["variant"] == selection.variant and job["profile"] == selection.profile and job["dataset"] in datasets
    ]
    if sorted(job["dataset"] for job in jobs) != sorted(datasets):
        raise ValueError(f"The selected manifest does not cover the declared panel: {selection.manifest}")
    return all((Path(job["destination"]) / "execution.json").exists() for job in jobs)
