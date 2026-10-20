"""Shared completion-proof and interrupted-workspace guards for reinjection stages."""

import json
import os
import subprocess
from pathlib import Path
from uuid import uuid4

from experiments.metaproteomics_explorations import file_relations as files
from experiments.metaproteomics_explorations import reinjection_screen
from experiments.metaproteomics_explorations.validation import require as _require


def validate_screen_proof(root: Path) -> str:
    """Require completed numerical chemistry and native digestion validation."""
    path = root / "provenance" / "SCREEN_VALIDATION.json"
    proof = json.loads(path.read_text())
    _require(proof["status"] == "complete", "Screen scientific validation is not complete")
    _require(
        isinstance(proof["package_boundary"], dict) and proof["package_boundary"],
        "Missing package scientific behavior boundary",
    )
    definitions = json.loads(Path(proof["scientific_definitions"]).read_text())
    _require(
        definitions == reinjection_screen.current_scientific_definitions(),
        "Current package numerical chemistry differs from validated definitions",
    )
    for field in ("native_digest", "native_digest_export"):
        if field not in proof:
            raise ValueError(f"Scientific validation omits required native digestion evidence: {field}")
    native_digest = json.loads(Path(proof["native_digest"]).read_text())
    reinjection_screen.validate_native_digest(native_digest, reinjection_screen.ScreenSettings())
    exported = json.loads(Path(proof["native_digest_export"]).read_text())
    _require(
        exported["status"] == "complete"
        and not set(exported["only_computational_parameter_changes"]) - {"database_name", "num_threads"},
        "Native digestion export is incomplete or changed scientific search parameters",
    )
    comparison = proof["direct_comparison"]
    _require(
        comparison["passed"] is True and comparison["cases"] > 0,
        "Missing successful direct complete-reference comparison",
    )
    _require(bool(proof.get("evidence")), "Scientific validation has no execution evidence")
    return str(path.resolve())


def start_workspace(stage: Path, root: Path, binding: dict, *, resume: bool = False) -> None:
    """Restart only provenance-compatible incomplete work, retaining every prior byte.

    The archive is failed execution evidence, not another scientific output generation.
    Nothing from an interrupted attempt is accepted as a completed checkpoint.
    """
    stage = stage.resolve()
    root = root.resolve()
    relative = stage.relative_to(root)
    if stage.exists():
        if not resume:
            raise FileExistsError(f"{stage}: use --resume for binding-checked interrupted work")
        _require(not (stage / "COMPLETE.json").exists(), "Refuse to restart or overwrite a completed scientific stage")
        marker = next(
            (stage / name for name in ("STARTED.json", "PARTIAL.json", "SUBMITTED.json") if (stage / name).is_file()),
            None,
        )
        _require(marker is not None, "Interrupted directory has no binding proof; refusing guessed reuse")
        previous = json.loads(marker.read_text())
        _require(previous["binding"] == binding, "Interrupted stage binding differs; refusing incompatible resume")
        for execution_file in ("STARTED.json", "LAUNCH.json", "SUBMITTED.json"):
            if not (stage / execution_file).is_file():
                continue
            execution = json.loads((stage / execution_file).read_text())
            job_id = execution.get("slurm_job_id") or execution.get("job_id")
            if job_id:
                result = subprocess.run(  # noqa: S603 -- fixed executable and explicit argv; shell is disabled
                    ["sacct", "-X", "-n", "-j", str(job_id), "--format=State%30", "--parsable2"],  # noqa: S607 -- cluster SLURM tools resolve from PATH
                    check=True,
                    capture_output=True,
                    text=True,
                )
                states = {line.split("|")[0].strip().split()[0] for line in result.stdout.splitlines() if line.strip()}
                terminal = {
                    "COMPLETED",
                    "FAILED",
                    "CANCELLED",
                    "TIMEOUT",
                    "OUT_OF_MEMORY",
                    "NODE_FAIL",
                    "PREEMPTED",
                    "BOOT_FAIL",
                    "DEADLINE",
                    "REVOKED",
                }
                if not states or not states.issubset(terminal):
                    raise ValueError(f"Refuse to restart a live or unknown SLURM execution: {job_id}")
        archive = root / "interrupted" / relative / uuid4().hex
        archive.parent.mkdir(parents=True, exist_ok=True)
        stage.rename(archive)
    stage.mkdir(parents=True)
    files.atomic_complete(
        stage / "STARTED.json", {"binding": binding, "slurm_job_id": os.environ.get("SLURM_JOB_ID")}, exclusive=True
    )
