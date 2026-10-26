"""Load ablation study sources and select aligned training and inference panels."""

from pathlib import Path

from experiments.ablations.figures.inference_results import InferenceSelection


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
        groups.append(("decoder_direction", name, datasets, directions, "pooled"))
        search = {
            "baseline": InferenceSelection(baseline, variant="baseline", profile="holdouts"),
            "no_beam_search": InferenceSelection(
                baseline,
                variant="baseline",
                profile="no_beam_search",
            ),
        }
        groups.append(("beam_search", name, datasets, search, "baseline"))
    return groups
