"""Prepare Hydra configurations and an index for paired inference analyses."""

import json
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from pyprojroot import find_root

import alphanovo.utils.resolvers  # noqa: F401
from experiments.ablations.inference.validation import dataset_inputs, validate_output_root

REPOSITORY = find_root("pyproject.toml", start=Path(__file__).resolve())
PROFILES = {
    "metadata": ("metadata_window", "metadata_ppm"),
    "directions": ("direction_n_to_c", "direction_c_to_n", "direction_pooled"),
    "directions_20": ("direction_n_to_c_20", "direction_c_to_n_20"),
    "beam_count": ("joint_beams_2", "joint_beams_20"),
    "holdouts": ("holdouts",),
    "beam_search": ("holdouts", "no_beam_search"),
}


def compose_job(variant: str, profile: str, dataset: dict, checkpoint: str, destination: Path) -> str:
    """Compose the training architecture with the selected inference profile.

    Parameters
    ----------
    variant, profile : str
        Training variant and inference configuration names.
    dataset : dict
        Validated input path, loader type and preprocessing state.
    checkpoint : str
        Explicit checkpoint path.
    destination : pathlib.Path
        Directory for this evaluation's configuration, logs and results.

    Returns
    -------
    str
        Resolved Hydra configuration as YAML.
    """
    overrides = [
        f"+ablations/training={variant}",
        f"+ablations/inference={profile}",
        f"inference.model.checkpoint={json.dumps(checkpoint)}",
        f"inference.peak_path={json.dumps(dataset['path'])}",
        f"inference.output_path={json.dumps(str(destination / 'results'))}",
        f"data.dataset_type={dataset['dataset_type']}",
        f"loaders.is_preprocessed={str(dataset['is_preprocessed']).lower()}",
        f"logs.path={json.dumps(str(destination))}",
    ]
    with initialize_config_dir(version_base="1.3", config_dir=str(REPOSITORY / "config")):
        config = compose(config_name="inference", overrides=overrides)
    return OmegaConf.to_yaml(config, resolve=True)


def build_plan(inputs: dict, output_root: Path, studies: list[str]) -> dict:
    """Prepare matched evaluations without executing or submitting them.

    Parameters
    ----------
    inputs : dict
        Validated checkpoint mapping and dataset descriptions.
    output_root : pathlib.Path
        Fresh directory outside the source data.
    studies : list of str
        Unique comparison names from ``PROFILES``.

    Returns
    -------
    dict
        Analysis index with in-memory configuration YAML for each evaluation.
    """
    if not studies or set(studies) - set(PROFILES) or len(studies) != len(set(studies)):
        raise ValueError(f"Choose unique studies from {sorted(PROFILES)}.")
    output_root = validate_output_root(output_root, inputs["datasets"])
    datasets = [dataset_inputs(dataset, require_windows="metadata" in studies) for dataset in inputs["datasets"]]
    jobs = []
    for study in studies:
        variants = sorted(inputs["checkpoints"]) if study == "holdouts" else ["baseline"]
        for variant in variants:
            for profile in PROFILES[study]:
                for dataset in datasets:
                    destination = output_root / study / variant / profile / dataset["name"]
                    config_yaml = compose_job(variant, profile, dataset, inputs["checkpoints"][variant], destination)
                    jobs.append(
                        {
                            "variant": variant,
                            "profile": profile,
                            "dataset": dataset["name"],
                            "destination": str(destination),
                            "config_yaml": config_yaml,
                        }
                    )
    return {
        "output_root": str(output_root),
        "checkpoints": inputs["checkpoints"],
        "datasets": datasets,
        "jobs": jobs,
    }


def write_plan(record: dict) -> Path:
    """Save each Hydra configuration and a small analysis index.

    Parameters
    ----------
    record : dict
        Prepared evaluations with a fresh output directory.

    Returns
    -------
    pathlib.Path
        Analysis manifest path; execution uses each saved ``config.yaml``.
    """
    root = Path(record["output_root"])
    root.mkdir(parents=True, exist_ok=False)
    jobs = []
    for job in record["jobs"]:
        directory = Path(job["destination"])
        directory.mkdir(parents=True)
        text = job["config_yaml"]
        (directory / "config.yaml").write_text(text)
        jobs.append({key: value for key, value in job.items() if key != "config_yaml"})
    path = root / "manifest.json"
    path.write_text(
        json.dumps({"checkpoints": record["checkpoints"], "datasets": record["datasets"], "jobs": jobs}, indent=2)
        + "\n"
    )
    return path
