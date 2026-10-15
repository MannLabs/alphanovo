"""Plan and smoke paired inference on unlabelled application spectra."""

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Annotated

import typer
from loguru import logger
from omegaconf import OmegaConf

from alphanovo.utils.logging import configure_logging
from experiments.ablations.inference import deferred
from experiments.ablations.inference import run as inference_runner
from experiments.ablations.isolation_window.application_provenance import acquisition_membership
from experiments.ablations.isolation_window.pilot import checkpoint_identity, digest, producer_identity

app = typer.Typer(no_args_is_help=True)


def application_plan(inputs: dict, output_root: Path) -> dict:
    """Retain the metadata comparison settings and disable unavailable truth metrics.

    Parameters
    ----------
    inputs : dict
        Explicit checkpoint and application HDF input identities.
    output_root : pathlib.Path
        Fresh directory for all resolved configurations and results.

    Returns
    -------
    dict
        Manifest consumed by the existing inference runner.
    """
    record = inference_runner.build_plan(inputs, output_root, ["metadata"])
    for job in record["jobs"]:
        config = OmegaConf.create(job["config_yaml"])
        config.inference.compute_metrics = False
        job["config_yaml"] = OmegaConf.to_yaml(config, resolve=True)
        job["config_sha256"] = hashlib.sha256(job["config_yaml"].encode()).hexdigest()
    return record


@app.command()
def plan(spec: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    """Verify the selected weights and prepare paired application evaluations.

    Parameters
    ----------
    spec : pathlib.Path
        Explicit input paths, checkpoint digest, alphabet and fresh output root.
    """
    settings = json.loads(spec.read_text())
    inputs = inference_runner.load_inputs(Path(settings["inputs"]), ["metadata"])
    if inputs["checkpoints"] != {"baseline": str(Path(settings["checkpoint"]).resolve())}:
        raise ValueError("Application inputs must use the explicitly selected checkpoint.")
    audit_identities = {
        name: {"path": str(Path(path).resolve()), "sha256": digest(Path(path))}
        for name, path in settings["input_audits"].items()
    }
    membership = acquisition_membership(inputs["datasets"], settings["input_audits"], audit_identities)
    for dataset in inputs["datasets"]:
        source = Path(dataset["path"])
        audited = dataset["audit_hdf"]
        if source.resolve() != Path(audited["path"]).resolve() or digest(source) != audited["sha256"]:
            raise ValueError(f"Application HDF differs from its acquisition audit: {source}")
        if not dataset["application"] or not dataset["smoke_group"]:
            raise ValueError("Every application dataset needs explicit application and smoke groups.")
    identity = checkpoint_identity(
        Path(settings["checkpoint"]), settings["checkpoint_sha256"], Path(settings["alphabet"])
    )
    root = inference_runner.validate_output_root(Path(settings["output_root"]), inputs["datasets"])
    if root.exists():
        raise FileExistsError(root)
    record = application_plan(inputs, root)
    manifest = deferred.write_plan(record)
    receipt = {
        "checkpoint": identity,
        "selection": settings["checkpoint_selection"],
        "producers": producer_identity(),
        "input_audits": settings["input_audits"],
        "input_audit_identities": audit_identities,
        "dataset_acquisition_membership": membership,
    }
    (root / "provenance.json").write_text(json.dumps(receipt, indent=2) + "\n")
    logger.info("Prepared {} paired application tasks: {}", len(record["jobs"]), manifest)


@app.command()
def smoke(
    manifest: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output_root: Annotated[Path, typer.Option()],
) -> None:
    """Smoke both modes on the first sample of each declared input group.

    Parameters
    ----------
    manifest : pathlib.Path
        Full application manifest.
    output_root : pathlib.Path
        Fresh directory containing smoke configurations and outputs.
    """
    manifest, output_root = Path(manifest), Path(output_root)
    if "SLURM_JOB_ID" not in os.environ:
        raise RuntimeError("Submit the application smoke with sbatch.")
    full = json.loads(manifest.read_text())
    root = inference_runner.validate_output_root(output_root, full["datasets"])
    first = {}
    for dataset in full["datasets"]:
        first.setdefault(dataset["smoke_group"], dataset)
    inputs = {
        "checkpoints": {key: value["path"] for key, value in full["checkpoints"].items()},
        "datasets": list(first.values()),
    }
    record = application_plan(inputs, root)
    for job in record["jobs"]:
        config = OmegaConf.create(job["config_yaml"])
        config.loaders.val_batch_size = 8
        config.debug.enable = True
        config.debug.limit_predict_batches = 1
        job["config_yaml"] = OmegaConf.to_yaml(config, resolve=True)
        job["config_sha256"] = hashlib.sha256(job["config_yaml"].encode()).hexdigest()
    smoke_manifest = deferred.write_plan(record)
    configure_logging(root / "smoke.log")
    completed = []
    for job in record["jobs"]:
        inference_runner.run(smoke_manifest, job["index"], execute=True)
        files = list((Path(job["destination"]) / "results").glob("*_predictions.csv"))
        if len(files) != 1:
            raise ValueError(f"Expected one smoke prediction CSV: {job['destination']}")
        with files[0].open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != 8 or len({row["spec_idx"] for row in rows}) != 8:
            raise ValueError(f"Expected distinct smoke spectra: {job['destination']}")
        completed.append({"dataset": job["dataset"], "profile": job["profile"], "rows": len(rows)})
    (root / "smoke.json").write_text(
        json.dumps({"full_manifest": str(manifest), "completed": completed}, indent=2) + "\n"
    )


if __name__ == "__main__":
    app()
