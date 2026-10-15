"""Smoke a paired metadata study with an explicitly selected checkpoint."""

import hashlib
import json
import os
import subprocess
from importlib.metadata import version
from pathlib import Path
from typing import Annotated

import torch
import typer
from loguru import logger

from alphanovo.tokenizers.tokenizers import Alphabet
from alphanovo.utils.logging import configure_logging
from experiments.ablations.figures.evaluate import load_specification, verify_checkpoint_identity
from experiments.ablations.inference import deferred
from experiments.ablations.inference import run as inference_runner

app = typer.Typer(no_args_is_help=True)


def digest(path: Path) -> str:
    """Return the SHA-256 digest of an explicitly selected input file."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def checkpoint_identity(path: Path, expected_sha256: str, alphabet_path: Path) -> dict:
    """Verify checkpoint contents and its persisted inference alphabet.

    Parameters
    ----------
    path : pathlib.Path
        Exact checkpoint selected for this comparison.
    expected_sha256 : str
        Digest recorded when the checkpoint was copied from its source.
    alphabet_path : pathlib.Path
        Persisted token vocabulary used with the selected checkpoint.

    Returns
    -------
    dict
        Verified file identity, training progress and alphabet provenance.
    """
    identity = inference_runner.file_provenance(path)
    if digest(path) != expected_sha256:
        raise ValueError(f"Checkpoint digest differs from the selected input: {path}")
    alphabet = Alphabet()
    recorded = json.loads(alphabet_path.read_text())
    if alphabet.tokens != recorded["tokens"]:
        raise ValueError("The checkpoint alphabet differs from this inference checkout.")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if tuple(checkpoint["alphanovo_decoder_directions"]) != ("n_to_c", "c_to_n"):
        raise ValueError("The metadata comparison requires both trained decoder directions.")
    for direction in ("n_to_c", "c_to_n"):
        saved = checkpoint["state_dict"][f"decoders.{direction}.token_masses"]
        if not torch.equal(saved, alphabet.token_masses):
            raise ValueError(f"Checkpoint token masses differ for {direction}.")
    result = {
        "source": identity,
        "sha256": expected_sha256,
        "global_step": checkpoint["global_step"],
        "epoch": checkpoint["epoch"],
        "alphabet": {"path": str(alphabet_path), "sha256": digest(alphabet_path), "tokens": alphabet.tokens},
    }
    verify_checkpoint_identity(path, identity)
    return result


def producer_identity() -> dict:
    """Record the checkout and content digests of the inference producers."""
    root = inference_runner.REPOSITORY
    paths = [root / "scripts/inference.py", root / "pyproject.toml", root / "uv.lock"]
    for directory in ("alphanovo", "config", "experiments/ablations"):
        paths.extend(path for path in (root / directory).rglob("*") if path.suffix in {".py", ".yaml", ".sh"})
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()  # noqa: S607
    return {
        "revision": revision,
        "files": {str(path.relative_to(root)): digest(path) for path in sorted(paths)},
        "packages": {name: version(name) for name in ("torch", "flash-attn", "lightning", "numpy", "alphabase")},
    }


@app.command()
def pilot(spec: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    """Freeze the paired plan and smoke both profiles using a selected checkpoint.

    Parameters
    ----------
    spec : pathlib.Path
        Pilot JSON including checkpoint SHA-256, alphabet and selection provenance.
    """
    if "SLURM_JOB_ID" not in os.environ or int(os.environ.get("SLURM_NTASKS", "1")) != 1:
        raise RuntimeError("Submit the pilot with sbatch, one task and one GPU.")
    settings, inputs, checkpoint, output_root = load_specification(spec)
    if settings["studies"] != ["metadata"]:
        raise ValueError("This pilot is restricted to the paired metadata comparison.")
    provenance = checkpoint_identity(checkpoint, settings["checkpoint_sha256"], Path(settings["alphabet"]))
    full = inference_runner.build_plan(inputs, output_root / "full", settings["studies"])
    smoke = deferred.smoke_plan(inputs, output_root / "smoke", settings["studies"])
    output_root.mkdir(parents=True, exist_ok=False)
    configure_logging(output_root / "pilot.log")
    full_manifest = deferred.write_plan(full)
    smoke_manifest = deferred.write_plan(smoke)
    receipt = {
        "checkpoint": provenance,
        "selection": settings["checkpoint_selection"],
        "producers": producer_identity(),
        "manifest": str(full_manifest),
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
    }
    (output_root / "provenance.json").write_text(json.dumps(receipt, indent=2) + "\n")
    results = []
    for job in smoke["jobs"]:
        inference_runner.run(manifest=smoke_manifest, index=job["index"], execute=True)
        results.append(deferred.validate_smoke_results(job))
    verify_checkpoint_identity(checkpoint, provenance["source"])
    (output_root / "pilot.json").write_text(json.dumps({**receipt, "smoke": results}, indent=2) + "\n")
    logger.info("Both metadata smokes passed; full manifest: {}", full_manifest)


if __name__ == "__main__":
    app()
