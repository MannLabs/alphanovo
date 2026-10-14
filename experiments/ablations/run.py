"""Submit smoke-only jobs and verify independent-process checkpoint restarts."""

import csv
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import typer
from loguru import logger

from alphanovo.utils.logging import configure_logging

DIRECTORY = Path(__file__).resolve().parent
REPOSITORY = DIRECTORY.parents[1]
app = typer.Typer(no_args_is_help=True)
Overrides = Annotated[list[str] | None, typer.Option("--override", help="Additional Hydra override; repeat as needed.")]


def variant_names() -> list[str]:
    """Return the stable sorted list of named scientific configurations."""
    return sorted(path.stem for path in (DIRECTORY / "training").glob("*.yaml") if path.stem != "base")


def variant_from_index(index: int) -> str:
    """Select an array task, rejecting invalid indices."""
    names = variant_names()
    if not 0 <= index < len(names):
        raise ValueError(f"Invalid smoke index {index}; expected 0..{len(names) - 1}.")
    return names[index]


def validate_output_root(path: Path) -> Path:
    """Keep experiment writes outside the colleague-owned dataset tree."""
    resolved = path.resolve()
    if resolved.is_relative_to(Path("/dais/fs/scratch/mleb")):
        raise ValueError(f"Shared source data is read-only: {resolved}")
    return resolved


def source_digest() -> str:
    """Fingerprint the implementation and configurations used by smoke jobs."""
    digest = hashlib.sha256()
    paths = [REPOSITORY / "scripts/train.py", REPOSITORY / "pyproject.toml", REPOSITORY / "uv.lock"]
    paths.extend(DIRECTORY.rglob("*.py"))
    paths.extend(DIRECTORY.glob("*.sh"))
    paths.extend((REPOSITORY / "alphanovo").rglob("*.py"))
    paths.extend((REPOSITORY / "config").rglob("*.yaml"))
    paths.extend(DIRECTORY.rglob("*.yaml"))
    for path in sorted(paths):
        digest.update(str(path.relative_to(REPOSITORY)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def verify_proof(path: Path) -> dict:
    """Require restored training state and progress across two fresh processes."""
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    starts = [record for record in records if record["event"] == "train_start"]
    ends = [record for record in records if record["event"] == "train_end"]
    if len(starts) != 2 or len(ends) != 2:
        raise RuntimeError("Smoke resume requires two completed training sessions.")
    if starts[0]["resumed"] or starts[0]["global_step"] != 0:
        raise RuntimeError("Smoke resume requires a fresh first session starting at optimizer step zero.")
    if not starts[1]["resumed"] or not starts[1]["restoration_verified"]:
        raise RuntimeError("Smoke resume did not verify restored training state.")
    saved = ends[0]["global_step"]
    if saved <= 0 or starts[1]["global_step"] != saved or ends[1]["global_step"] <= saved:
        raise RuntimeError("Smoke resume did not continue and advance the saved optimizer step.")
    return {"restored_step": saved, "final_step": ends[1]["global_step"], "sessions": records}


def training_command(overrides: list[str]) -> list[str]:
    """Use one external SLURM process per GPU when a multi-task job is allocated."""
    return distributed_command([sys.executable, str(REPOSITORY / "scripts/train.py"), *overrides])


def distributed_command(command: list[str]) -> list[str]:
    """Expose every allocated node GPU to Lightning's local-rank device selection."""
    tasks = int(os.environ.get("SLURM_NTASKS", "1"))
    if tasks > 1:
        command = [
            "srun",
            f"--ntasks={tasks}",
            "--gpu-bind=none",
            "--gres-flags=allow-task-sharing",
            "--kill-on-bad-exit=1",
            *command,
        ]
    return command


@app.command()
def check_gpus(devices: Annotated[int, typer.Option()]) -> None:
    """Check every external rank before model or data initialization."""
    subprocess.run(  # noqa: S603
        distributed_command([sys.executable, str(DIRECTORY / "gpu_visibility.py"), "--devices", str(devices)]),
        cwd=REPOSITORY,
        check=True,
    )


def validation_proof(destination: Path) -> list[dict]:
    """Require finite training and decoded Monodelphis metrics in both sessions."""
    metrics = sorted(destination.glob("csv/csv_logs/version_*/metrics.csv"))
    if len(metrics) != 2:
        raise RuntimeError("Smoke requires CSV validation evidence from both training sessions.")
    evidence = []
    for path in metrics:
        with path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        losses = [
            float(row["train/train_teacher_forcing_loss"]) for row in rows if row["train/train_teacher_forcing_loss"]
        ]
        validation = [row for row in rows if row["val/valid_greedy_loss"] and row["val/pep_recall"]]
        if not losses or not all(math.isfinite(loss) for loss in losses) or not validation:
            raise RuntimeError("Smoke training or decoded validation did not produce finite metrics.")
        for row in validation:
            values = {name: float(row[name]) for name in ("val/valid_greedy_loss", "val/pep_recall")}
            if not all(math.isfinite(value) for value in values.values()):
                raise RuntimeError("Smoke decoded validation contains nonfinite metrics.")
        last = validation[-1]
        evidence.append({"file": str(path), "step": int(last["step"]), **values})
    return evidence


def train_session(shared: list[str], *, resumed: bool) -> None:
    """Launch one bounded session, propagating any failed distributed rank."""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join([str(REPOSITORY), environment.get("PYTHONPATH", "")])
    subprocess.run(  # noqa: S603
        training_command(
            [
                *shared,
                f"training.session.require_resume={str(resumed).lower()}",
                f"training.resume_from_checkpoint={'auto' if resumed else 'none'}",
            ]
        ),
        cwd=REPOSITORY,
        env=environment,
        check=True,
    )


def write_report(destination: Path, manifest: dict) -> None:
    """Emit success only after restart and validation checks pass."""
    report = {**manifest, **verify_proof(destination / "resume.jsonl"), "validation": validation_proof(destination)}
    (destination / "smoke-report.json").write_text(json.dumps(report, indent=2) + "\n")
    logger.info("Smoke passed: resumed at {} and advanced to {}", report["restored_step"], report["final_step"])


def run_smoke(variant: str, profile: str, output_root: Path, overrides: list[str]) -> None:
    """Train, restart in a new process, then validate the saved restoration proof.

    Parameters
    ----------
    variant : str
        Named ablation configuration.
    profile : str
        Bounded smoke profile, not a scientific production launch.
    output_root : Path
        Fresh ignored artifact directory.
    overrides : list[str]
        Additional Hydra settings shared by both sessions.
    """
    if variant not in variant_names() or profile not in {"quick", "resume_short"}:
        raise ValueError(f"Unknown smoke variant/profile: {variant}/{profile}")
    output_root = validate_output_root(output_root)
    destination = output_root / variant
    if destination.exists():
        raise FileExistsError(f"Smoke requires a fresh output directory: {destination}")
    destination.mkdir(parents=True)
    configure_logging(destination / "smoke.log")
    fingerprint = source_digest()
    shared = [
        f"+ablations/training={variant}",
        f"+ablations/training/smoke={profile}",
        *overrides,
        f"logs.path={destination}",
    ]
    for resumed in (False, True):
        logger.info("Starting {} session for {}", "resumed" if resumed else "fresh", variant)
        train_session(shared, resumed=resumed)
    write_report(
        destination, {"variant": variant, "profile": profile, "source_digest": fingerprint, "overrides": shared}
    )


def run_resume_session(session_index: int, output_root: Path, overrides: list[str]) -> None:
    """Resume the baseline across two separate short SLURM allocations.

    Parameters
    ----------
    session_index : int
        Zero starts fresh; one requires the completed first allocation.
    output_root : Path
        Shared ignored artifact directory for both allocations.
    overrides : list[str]
        Identical Hydra overrides in both allocations.
    """
    if session_index not in (0, 1):
        raise ValueError("Resume session index must be zero or one.")
    destination = validate_output_root(output_root) / "baseline"
    manifest_path = destination / "session-manifest.json"
    shared = [
        "+ablations/training=baseline",
        "+ablations/training/smoke=resume_short",
        *overrides,
        f"logs.path={destination}",
    ]
    manifest = {"variant": "baseline", "profile": "resume_short", "source_digest": source_digest(), "overrides": shared}
    if session_index == 0:
        destination.mkdir(parents=True, exist_ok=False)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    else:
        recorded = json.loads(manifest_path.read_text())
        if any(recorded[key] != manifest[key] for key in ("variant", "profile", "overrides")):
            raise RuntimeError("Resume allocation configuration differs from the first session.")
        manifest = recorded
    configure_logging(destination / "smoke.log")
    train_session(shared, resumed=session_index == 1)
    if session_index == 1:
        write_report(destination, manifest)


@app.command()
def smoke(
    variant: Annotated[str, typer.Option()] = "baseline",
    profile: Annotated[str, typer.Option()] = "quick",
    output_root: Annotated[Path, typer.Option()] = Path("logs/ablations/training/smoke/quick"),
    override: Overrides = None,
) -> None:
    """Smoke one named ablation in two separate training processes."""
    run_smoke(variant, profile, output_root, override or [])


@app.command()
def smoke_matrix(
    index: Annotated[int | None, typer.Option()] = None,
    output_root: Annotated[Path, typer.Option()] = Path("logs/ablations/training/smoke/quick"),
    override: Overrides = None,
) -> None:
    """Smoke one array task; omitted index reads SLURM_ARRAY_TASK_ID."""
    if index is None:
        index = int(os.environ["SLURM_ARRAY_TASK_ID"])
    run_smoke(variant_from_index(index), "quick", output_root, override or [])


@app.command()
def resume_smoke(
    output_root: Annotated[Path, typer.Option()] = Path("logs/ablations/training/smoke/resume_short"),
    override: Overrides = None,
) -> None:
    """Run two short baseline sessions within one suitable allocation."""
    run_smoke("baseline", "resume_short", output_root, override or [])


@app.command()
def resume_session(
    session_index: Annotated[int, typer.Option()],
    output_root: Annotated[Path, typer.Option()] = Path("logs/ablations/training/smoke/resume_short"),
    override: Overrides = None,
) -> None:
    """Run one of two baseline sessions in a separate development allocation."""
    run_resume_session(session_index, output_root, override or [])


@app.command()
def submit_smoke(
    output_root: Annotated[Path, typer.Option()] = Path("logs/ablations/training/smoke"),
    environment: Annotated[Path, typer.Option()] = REPOSITORY / ".venv",
    partition: Annotated[str, typer.Option()] = "gpudev",
    gres: Annotated[str, typer.Option()] = "gpu:b200:4",
) -> None:
    """Submit four-GPU development smoke checks, keeping one job active at a time."""
    output_root = validate_output_root(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    if (output_root / "jobs.json").exists():
        raise FileExistsError("Choose a fresh submission directory to preserve existing smoke job records.")
    if not (environment / "bin/python").is_file():
        raise FileNotFoundError(f"No uv environment at {environment}; run uv sync --extra dev first.")
    subprocess.run(  # noqa: S603
        [str(environment / "bin/python"), "-c", "import flash_attn, torchdata"],
        cwd=REPOSITORY,
        check=True,
    )
    configure_logging(output_root / "submission.log")
    names = variant_names()
    (output_root / "matrix.json").write_text(json.dumps(names, indent=2) + "\n")
    common = [
        "sbatch",
        "--parsable",
        f"--partition={partition}",
        f"--gres={gres}",
        "--nodes=1",
        "--ntasks-per-node=4",
        "--cpus-per-task=12",
        "--mem=64G",
        f"--chdir={REPOSITORY}",
        f"--export=ALL,ABLATION_ENVIRONMENT={environment.resolve()}",
    ]
    jobs = {}
    previous = None
    for name, array, command in (
        (
            "resume-0",
            [],
            ["resume-session", "--session-index", "0", "--output-root", str(output_root / "resume_short")],
        ),
        (
            "resume-1",
            [],
            ["resume-session", "--session-index", "1", "--output-root", str(output_root / "resume_short")],
        ),
        (
            "matrix",
            [f"--array=0-{len(names) - 1}%1"],
            ["smoke-matrix", "--output-root", str(output_root / "quick")],
        ),
    ):
        result = subprocess.run(  # noqa: S603
            [
                *common,
                f"--job-name=ablation-{name}",
                "--time=00:15:00",
                f"--output={output_root}/slurm-%A_%a.out",
                *([f"--dependency=afterok:{previous}"] if previous is not None else []),
                *array,
                str(DIRECTORY / "run.sh"),
                *command,
            ],
            cwd=REPOSITORY,
            check=True,
            text=True,
            capture_output=True,
        )
        jobs[name] = result.stdout.strip().split(";")[0]
        (output_root / "jobs.json").write_text(json.dumps(jobs, indent=2) + "\n")
        previous = jobs[name]
        logger.info("Submitted smoke {} job {}", name, jobs[name])


if __name__ == "__main__":
    app()
