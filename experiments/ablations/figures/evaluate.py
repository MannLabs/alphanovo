"""Smoke sparse figure evaluations while reusing completed checkpoints read-only."""

import json
import os
from pathlib import Path
from typing import Annotated

import typer
from loguru import logger

from alphanovo.utils.logging import configure_logging
from experiments.ablations.inference.executors import execute_inference
from experiments.ablations.inference.planning import build_plan, smoke_plan, validate_smoke_results, write_plan
from experiments.ablations.inference.validation import load_inputs, validate_output_root

app = typer.Typer(no_args_is_help=True)


def select_jobs(record: dict, selectors: list[dict] | None) -> dict:
    """Keep exactly the requested profile and dataset pairs.

    Parameters
    ----------
    record : dict
        Inference runner plan containing all candidate jobs.
    selectors : list of dict | None
        Unique ``profile`` and ``dataset`` pairs, or None to retain every job.

    Returns
    -------
    dict
        The plan with only explicitly selected evaluations.
    """
    if selectors is not None:
        pairs = [(selector["profile"], selector["dataset"]) for selector in selectors]
        if not pairs or len(set(pairs)) != len(pairs):
            raise ValueError("Selectors must be nonempty and contain unique profile/dataset pairs.")
        selected = [job for job in record["jobs"] if (job["profile"], job["dataset"]) in set(pairs)]
        for pair in pairs:
            if sum((job["profile"], job["dataset"]) == pair for job in selected) != 1:
                raise ValueError(f"Selector must match exactly one planned evaluation: {pair}")
        record["jobs"] = selected
    return record


def load_specification(spec: Path) -> tuple[dict, dict, Path, Path]:
    """Validate paths, explicit architecture, and a fresh owned output root.

    Parameters
    ----------
    spec : pathlib.Path
        JSON pilot specification.

    Returns
    -------
    tuple
        Settings, validated inputs, checkpoint path, and output root.
    """
    settings = json.loads(spec.read_text())
    for key in ("checkpoint", "output_root", "inputs"):
        if not Path(settings[key]).is_absolute():
            raise ValueError(f"Specification {key} must be an absolute path.")
    checkpoint = Path(settings["checkpoint"]).resolve()
    if checkpoint.suffix != ".ckpt" or not checkpoint.is_file():
        raise FileNotFoundError(f"Provide an exact existing .ckpt file: {checkpoint}")
    inputs = load_inputs(Path(settings["inputs"]), settings["studies"])
    if len(inputs["checkpoints"]) != 1 or set(inputs["checkpoints"].values()) != {str(checkpoint)}:
        raise ValueError("Inputs must declare exactly one checkpoint architecture and the exact specification file.")
    output_root = validate_output_root(Path(settings["output_root"]), inputs["datasets"])
    if output_root.is_relative_to(checkpoint.parent):
        raise ValueError("Inference output must be outside the reused checkpoint directory.")
    if output_root.exists():
        raise FileExistsError(output_root)
    return settings, inputs, checkpoint, output_root


@app.command()
def pilot(spec: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    """Prepare sparse full evaluations and smoke each profile on one batch.

    Parameters
    ----------
    spec : pathlib.Path
        Specification with exact inputs, studies, and optional task selectors.
    """
    spec = Path(spec)
    if "SLURM_JOB_ID" not in os.environ or int(os.environ.get("SLURM_NTASKS", "1")) != 1:
        raise RuntimeError("Run the figure pilot with sbatch using one SLURM task and one GPU.")
    settings, inputs, checkpoint, output_root = load_specification(spec)
    full = select_jobs(build_plan(inputs, output_root / "full", settings["studies"]), settings.get("selectors"))
    profiles = {job["profile"] for job in full["jobs"]}
    smoke = smoke_plan(inputs, output_root / "smoke", settings["studies"])
    smoke = select_jobs(
        smoke, [{"profile": profile, "dataset": inputs["datasets"][0]["name"]} for profile in sorted(profiles)]
    )
    output_root.mkdir(parents=True, exist_ok=False)
    configure_logging(output_root / "pilot.log")
    full_manifest = write_plan(full)
    write_plan(smoke)
    results = []
    for job in smoke["jobs"]:
        execute_inference(Path(job["destination"]) / "config.yaml")
        results.append(validate_smoke_results(job))
    (output_root / "pilot.json").write_text(
        json.dumps(
            {
                "checkpoint": str(checkpoint),
                "manifest": str(full_manifest),
                "smoke": results,
                "slurm_job_id": os.environ["SLURM_JOB_ID"],
            },
            indent=2,
        )
        + "\n"
    )
    logger.info(
        "Figure inference smoke passed for {} profiles; full plan has {} tasks.", len(results), len(full["jobs"])
    )


if __name__ == "__main__":
    app()
