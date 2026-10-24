"""Run DDA discovery through inference, FASTA extension, MSFragger and analysis.

Inference and FASTA filtering helpers are shared with DIA. The
DDA search stage uses the entrapment FragPipe settings, digests reference proteins
normally and searches added AlphaNovo targets and decoys as complete peptides.
Source assignments are corrected before MSBooster and Percolator estimate
confidence. Experiments can also call the prepared-search worker directly.
"""

import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from enum import StrEnum
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, cast

import submitit
import typer
from loguru import logger
from omegaconf import DictConfig, ListConfig, OmegaConf
from pyprojroot import find_root

from alphanovo.cli.extend_fasta import resolve_prediction_paths
from alphanovo.cli.search import inference_inputs, run_extend_fasta_job, run_inference_job
from alphanovo.utils.entrapment import ACCEPT_PROBABILITY
from alphanovo.utils.peptides import normalize_peptide_sequence
from scripts.dda_search import fragpipe, peptide_inputs, protein_assignments
from scripts.dda_search.fragpipe import (
    FragPipeRuntime,
    fragpipe_command,
    fragpipe_environment,
    prepare_acquisitions,
    read_fragpipe_manifest,
)

app = typer.Typer(add_completion=False, no_args_is_help=True)
WORKFLOW_REQUIREMENTS = {
    "database.decoy-tag": "rev_",
    "msfragger.calibrate_mass": "0",
    "msfragger.num_enzyme_termini": "2",
    "msfragger.search_enzyme_name_1": "stricttrypsin",
    "msfragger.search_enzyme_cut_1": "KR",
    "msfragger.search_enzyme_nocut_1": "",
    "msfragger.search_enzyme_sense_1": "C",
    "msfragger.search_enzyme_name_2": "null",
    "msfragger.labile_search_mode": "off",
}
DATABASE_LINE = re.compile(r"^([ \t]*database\.db-path[ \t]*=)[^\r\n]*", re.MULTILINE)
INPUT_PATHS = ("target_decoy_fasta", "fragpipe_workflow", "fragpipe_manifest")
TOOL_PATHS = ("fragpipe", "tools_folder", "java_home", "msfragger")


def _workflow_fields(path: Path) -> tuple[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        contents = handle.read()
    fields = {}
    for line in contents.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key, separator, value = line.partition("=")
        if not separator or key.strip() in fields:
            raise ValueError(f"Invalid or repeated FragPipe workflow field: {line}")
        fields[key.strip()] = value.strip()
    required = {
        *WORKFLOW_REQUIREMENTS,
        "database.db-path",
        "msfragger.run-msfragger",
        "msfragger.misc.slice-db",
        "msfragger.table.fix-mods",
        "msfragger.table.var-mods",
    }
    if required - fields.keys():
        raise ValueError(f"Frozen workflow lacks required fields: {sorted(required - fields.keys())}")
    for key, expected in WORKFLOW_REQUIREMENTS.items():
        if fields[key] != expected:
            raise ValueError(f"Intact DDA input requires {key}={expected}")
    if fields["msfragger.run-msfragger"] not in {"true", "false"}:
        raise ValueError("Frozen workflow must explicitly enable or disable MSFragger")
    if int(fields["msfragger.misc.slice-db"]) < 1:
        raise ValueError("Frozen workflow must request a positive database shard count")
    _validate_boundary_modifications(fields)
    return contents, fields


def _validate_boundary_modifications(fields: dict[str, str]) -> None:
    for name in ("fix", "var"):
        for entry in fields[f"msfragger.table.{name}-mods"].split(";"):
            if not entry.strip():
                continue
            mass, site, enabled, _ = (part.strip() for part in entry.split(","))
            if enabled not in {"true", "false"}:
                raise ValueError("Frozen modification table has an invalid enabled flag")
            if enabled == "false":
                continue
            if not math.isfinite(float(mass)):
                raise ValueError("Frozen modification table contains a nonfinite mass")
            if name == "var" and "]" in site:
                raise ValueError("Intact DDA input does not support protein C-terminal variable modifications")
            if name == "fix" and site in {"C-Term Protein", "X"} and float(mass) != 0:
                raise ValueError("Intact DDA input requires inert X and no protein C-terminal fixed modification")


def _validate_search_workflow(path: Path) -> None:
    _, fields = _workflow_fields(path)
    if fields["msfragger.run-msfragger"] != "true":
        raise ValueError("Fresh intact DDA inputs require msfragger.run-msfragger=true")


def _search_resources(config: DictConfig) -> tuple[int, int]:
    parameters = config.workflow.stages.search
    cpus = parameters.cpus_per_task
    memory = parameters.mem_gb
    ram_gb = config.msfragger.ram_gb
    if isinstance(cpus, bool) or not isinstance(cpus, int) or cpus < 1:
        raise ValueError("workflow.stages.search.cpus_per_task must be a positive integer")
    if isinstance(memory, bool) or not isinstance(memory, (float, int)) or not math.isfinite(memory) or memory < 1:
        raise ValueError("workflow.stages.search.mem_gb must provide at least one GB")
    if isinstance(ram_gb, bool) or not isinstance(ram_gb, int) or ram_gb < 1 or ram_gb >= memory:
        raise ValueError("msfragger.ram_gb must be a positive integer below workflow.stages.search.mem_gb")
    if parameters.nodes != 1 or parameters.tasks_per_node != 1:
        raise ValueError("DDA search runs as one CPU task on one node")
    for key, value in parameters.items():
        if key in {"gpus_per_node", "slurm_gpus_per_task", "slurm_gres"} and value not in {None, 0, ""}:
            raise ValueError("DDA search requires CPU resources")
    if parameters.timeout_min <= 0 or config.workflow.executor.slurm_max_num_timeout < 0:
        raise ValueError("DDA search time limits are invalid")
    return ram_gb, cpus


def validate_dda_search_inputs(config: DictConfig, *, scratch_root: Path | None = None) -> DictConfig:
    """Read the configured files and check the search's digestion and resources.

    Parameters
    ----------
    config : DictConfig
        Prepared FASTA, FragPipe workflow, acquisition manifest and search resources.
    scratch_root : Path or None
        Temporary directory used by the worker, when supplied.

    Returns
    -------
    DictConfig
        Configuration with resolved paths.
    """
    resolved = cast("DictConfig", OmegaConf.create(OmegaConf.to_container(config, resolve=True, throw_on_missing=True)))
    for name in (*INPUT_PATHS, "output_dir"):
        resolved.paths[name] = str(Path(resolved.paths[name]).expanduser().resolve())
    for name in TOOL_PATHS:
        resolved.tools[name] = str(Path(resolved.tools[name]).expanduser().resolve())
    required_files = [
        *(Path(resolved.paths[name]) for name in INPUT_PATHS),
        Path(resolved.tools.fragpipe),
        Path(resolved.tools.msfragger),
        *(Path(resolved.tools.java_home) / "bin" / name for name in ("java", "javac", "jar")),
    ]
    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(f"Required DDA search file is missing: {path}")
    if Path(resolved.paths.output_dir).exists():
        raise FileExistsError(f"Search output directory already exists: {resolved.paths.output_dir}")
    parameters = resolved.workflow.stages.search
    _search_resources(resolved)
    protein_assignments.validate_inventory_resources(
        workers=resolved.native_inventory.workers,
        heap_gb=resolved.native_inventory.heap_gb,
        native_threads=resolved.native_inventory.native_threads,
        cpus=parameters.cpus_per_task,
        memory_gb=parameters.mem_gb,
    )
    _validate_search_workflow(Path(resolved.paths.fragpipe_workflow))
    read_fragpipe_manifest(Path(resolved.paths.fragpipe_manifest))
    return resolved


def _input_paths(config: DictConfig) -> dict[str, Path]:
    paths = {name: Path(config.paths[name]) for name in INPUT_PATHS}
    paths.update(fragpipe=Path(config.tools.fragpipe), msfragger=Path(config.tools.msfragger))
    paths.update({name: Path(config.tools.java_home) / "bin" / name for name in ("java", "javac", "jar")})
    paths.update(
        {
            f"acquisition_{number}": path
            for number, path in enumerate(read_fragpipe_manifest(Path(config.paths.fragpipe_manifest)))
        }
    )
    return paths


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


@contextmanager
def _search_logging(stage: Path) -> Iterator[None]:
    sinks = [logger.add(sys.stdout), logger.add(stage / "dda_search.log", mode="x")]
    try:
        yield
    except Exception:
        logger.exception("DDA search failed: {}", stage)
        raise
    finally:
        for sink in sinks:
            logger.remove(sink)


def _prepare_search(config: DictConfig, stage: Path, manifest: Path) -> tuple[list[str], str, Path, Path]:
    ram_gb, threads_configured = _search_resources(config)
    threads = len(os.sched_getaffinity(0)) if "SLURM_JOB_ID" in os.environ else threads_configured
    runtime = FragPipeRuntime(
        Path(config.tools.fragpipe), Path(config.tools.tools_folder), Path(config.tools.java_home), ram_gb, threads
    )
    database = peptide_inputs.prepare_database(
        Path(config.paths.target_decoy_fasta), stage / "database/target_decoy.faa"
    )
    adapter = peptide_inputs.build_adapter(runtime.java_home, Path(config.tools.msfragger), stage / "intact_adapter")
    contents, _ = _workflow_fields(Path(config.paths.fragpipe_workflow))
    rewritten, count = DATABASE_LINE.subn(lambda match: match[1] + database, contents)
    if count != 1:
        raise ValueError("FragPipe workflow must contain one database.db-path line")
    workflow = stage / "search.workflow"
    with workflow.open("x", newline="", encoding="utf-8") as handle:
        handle.write(rewritten)
    return fragpipe_command(runtime, adapter, workflow, manifest, stage), database, adapter, workflow


def _run_fragpipe_phases(
    phases: list[dict], config: DictConfig, adapter: Path, environment: dict[str, str], execution_inputs: dict[str, str]
) -> dict:
    stage = Path(config.paths.output_dir)
    raw_files = [Path(path) for path in execution_inputs.values()]
    assignments = {}
    with (stage / "fragpipe.log").open("x", encoding="utf-8") as log:
        for phase in phases:
            subprocess.run(  # noqa: S603
                phase["command"], cwd=stage, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True
            )
            if phase["phase"] == "native_search":
                logger.info("Correcting peptide-source assignments before confidence estimation")
                assignments = protein_assignments.normalize_native_outputs(
                    stage / "fragger.params",
                    adapter,
                    Path(environment["JAVA_HOME"]),
                    stage,
                    raw_files=raw_files,
                    temporary_root=Path(environment["TMPDIR"]).parent,
                    inventory_workers=config.native_inventory.workers,
                    inventory_heap_gb=config.native_inventory.heap_gb,
                    inventory_native_threads=config.native_inventory.native_threads,
                    memory_gb=config.workflow.stages.search.mem_gb
                    - config.native_inventory.workers * config.native_inventory.heap_gb,
                )
    return assignments


def _execute_search(config: DictConfig, *, scratch_root: Path | None = None) -> dict:
    stage = Path(config.paths.output_dir)
    if scratch_root is not None and not scratch_root.is_dir():
        raise NotADirectoryError(f"DDA scratch root is unavailable: {scratch_root}")
    stage.mkdir(parents=True, exist_ok=False)
    directory_context = (
        nullcontext(str(stage))
        if scratch_root is None
        else TemporaryDirectory(prefix=f"alphanovo-dda-{stage.name}-", dir=scratch_root)
    )
    with _search_logging(stage), directory_context as directory:
        execution_root = Path(directory)
        manifest, execution_inputs = prepare_acquisitions(
            Path(config.paths.fragpipe_manifest), stage, acquisition_dir=execution_root / "inputs"
        )
        command, database, adapter, workflow = _prepare_search(config, stage, Path(manifest))
        phases = fragpipe.execution_phases(command, workflow, stage)
        environment = fragpipe_environment(Path(config.tools.java_home), stage, temporary_root=execution_root)
        assignments = _run_fragpipe_phases(phases, config, adapter, environment, execution_inputs)
        outputs = {
            "search_manifest": str(stage / "search.fp-manifest"),
            "search_database": database,
            "adapter": str(adapter),
            "workflow": str(workflow),
            "search_workflow": phases[0]["workflow"],
            "parameters": str(stage / "fragger.params"),
        }
        if len(phases) == 2:
            outputs["confidence_workflow"] = phases[1]["workflow"]
        completed = {
            "status": "complete",
            "inputs": {name: str(path) for name, path in _input_paths(config).items()},
            "execution_inputs": execution_inputs,
            "execution_inputs_retained": scratch_root is None,
            "outputs": outputs,
            "command": phases[0]["command"],
            "phases": phases,
            "assignments": assignments,
        }
        _write_json(stage / "COMPLETE.json", completed)
        return completed


def run_dda_search(config: DictConfig, *, scratch_root: Path | None = None) -> dict:
    """Search a prepared database, correct source assignments, then estimate confidence.

    Parameters
    ----------
    config : DictConfig
        Target/decoy FASTA, FragPipe workflow, acquisition manifest, tools and resources.
    scratch_root : Path or None
        Existing directory for temporary acquisition copies and working files.

    Returns
    -------
    dict
        Configured input paths, calculated assignment counts and search output paths.
    """
    resolved = validate_dda_search_inputs(config, scratch_root=scratch_root)
    scratch_root = None if scratch_root is None else scratch_root.expanduser().resolve()
    return _execute_search(resolved, scratch_root=scratch_root)


class DDASearchStep(StrEnum):
    """Stages of the DDA discovery workflow."""

    INFERENCE = "inference"
    EXTEND_FASTA = "extend_fasta"
    SEARCH = "search"
    ANALYSIS = "analysis"


DDA_SEARCH_STEPS = tuple(DDASearchStep)


def select_steps(config: DictConfig) -> tuple[DDASearchStep, ...]:
    """Select one stage or all stages from the configured starting point.

    Parameters
    ----------
    config : DictConfig
        Workflow selectors ``from_stage`` and ``only_stage``.

    Returns
    -------
    tuple of DDASearchStep
        Selected stages in execution order.
    """
    first = DDASearchStep(config.workflow.from_stage)
    selected = config.workflow.only_stage
    if selected is not None:
        if first != DDASearchStep.INFERENCE:
            raise ValueError("workflow.from_stage and workflow.only_stage cannot both select stages")
        return (DDASearchStep(selected),)
    return DDA_SEARCH_STEPS[DDA_SEARCH_STEPS.index(first) :]


def read_dda_files(config: DictConfig) -> list[Path]:
    """Read DDA acquisitions from a direct list or a two-column CSV file.

    Parameters
    ----------
    config : DictConfig
        ``paths.dda_files`` contains acquisition paths or a CSV with a header
        followed by sample names and acquisition paths.

    Returns
    -------
    list of Path
        Acquisitions in the configured order.
    """
    source = config.paths.dda_files
    if isinstance(source, (list, ListConfig)):
        acquisitions = [Path(path) for path in source]
    else:
        with Path(source).open(newline="", encoding="utf-8") as stream:
            records = csv.reader(stream)
            next(records)
            acquisitions = [Path(record[1]) for record in records]
    if not acquisitions:
        raise ValueError("paths.dda_files must contain at least one acquisition")
    if len({path.stem for path in acquisitions}) != len(acquisitions):
        raise ValueError("DDA acquisition stems must be unique for MSFragger output files")
    return acquisitions


def _extension_stage_inputs(config: DictConfig, steps: tuple[DDASearchStep, ...]) -> list[Path]:
    if not config.paths.reference_fastas:
        raise ValueError("paths.reference_fastas is required for FASTA extension")
    required = list(map(Path, config.paths.reference_fastas))
    if DDASearchStep.INFERENCE not in steps:
        predictions = resolve_prediction_paths(config.paths.predictions)
        if not predictions:
            raise FileNotFoundError("No prediction CSV files match paths.predictions")
        required.extend(predictions)
    return required


def _search_stage_inputs(config: DictConfig, steps: tuple[DDASearchStep, ...]) -> tuple[list[Path], list[Path]]:
    acquisitions = read_dda_files(config)
    required = [*acquisitions, *(Path(config.tools[name]) for name in ("fragpipe", "msfragger", "philosopher"))]
    required.append(Path(config.msfragger.workflow_template))
    _search_resources(config)
    if DDASearchStep.EXTEND_FASTA not in steps:
        required.append(Path(config.paths.output_dir) / "extended.fasta")
    return required, acquisitions


def validate_selected_steps(config: DictConfig, steps: tuple[DDASearchStep, ...]) -> tuple[list[Path], list[Path]]:
    """Check inputs that the selected earlier stages will not produce.

    Parameters
    ----------
    config : DictConfig
        Paths, tools, filtering settings and per-stage launchers.
    steps : tuple of DDASearchStep
        Stages selected for submission.

    Returns
    -------
    tuple of lists of Path
        Inference HDF files and DDA acquisitions.
    """
    required = []
    hdf_files, acquisitions = [], []
    output = Path(config.paths.output_dir)
    if DDASearchStep.INFERENCE in steps:
        if config.paths.checkpoint is None:
            raise ValueError("paths.checkpoint is required for inference")
        required.append(Path(config.paths.checkpoint))
        hdf_files = inference_inputs(config)
        required.extend(hdf_files)
    if DDASearchStep.EXTEND_FASTA in steps:
        required.extend(_extension_stage_inputs(config, steps))
    if DDASearchStep.SEARCH in steps:
        search_inputs, acquisitions = _search_stage_inputs(config, steps)
        required.extend(search_inputs)
    elif DDASearchStep.ANALYSIS in steps:
        _psm_reports(output / "search")
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Required DDA workflow input is missing: {path}")
    return hdf_files, acquisitions


def prepare_target_decoys(
    source: Path, destination: Path, philosopher: Path, *, scratch_root: Path | None = None
) -> None:
    """Generate reference and added-peptide decoys before intact encoding.

    Parameters
    ----------
    source : Path
        Target FASTA with reference proteins and complete AlphaNovo peptides.
    destination : Path
        Target/decoy FASTA to create.
    philosopher : Path
        Philosopher executable.
    scratch_root : Path or None
        Parent directory for the temporary Philosopher workspace.
    """
    with TemporaryDirectory(prefix="dda-decoys-", dir=scratch_root) as temporary:
        workspace = Path(temporary)
        staged = workspace / "targets.faa"
        shutil.copyfile(source, staged)
        for arguments in (("workspace", "--init"), ("database", "--custom", str(staged), "--prefix", "rev_")):
            subprocess.run([str(philosopher), *arguments], cwd=workspace, check=True)  # noqa: S603
        products = list(workspace.glob("*-decoys-targets.faa.fas"))
        if len(products) != 1:
            raise ValueError("Philosopher did not produce one target/decoy FASTA")
        shutil.move(products[0], destination)


def prepare_fragpipe_workflow(config: DictConfig, database: Path, workflow: Path) -> dict[str, str]:
    """Write the entrapment search settings with this batch's database and slice count.

    Parameters
    ----------
    config : DictConfig
        MSFragger template path, workflow overrides and database slice count.
    database : Path
        Target/decoy FASTA for this search batch.
    workflow : Path
        FragPipe workflow to create.

    Returns
    -------
    dict of str to str
        Scientific and reporting settings written to the workflow.
    """
    settings = {}
    for line in Path(config.msfragger.workflow_template).read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            settings[key.strip()] = value.strip()
    settings.update({key: str(value) for key, value in config.msfragger.workflow_overrides.items()})
    settings.update(
        {"database.db-path": str(database), "msfragger.misc.slice-db": str(config.msfragger.database_slices)}
    )
    workflow.write_text("".join(f"{key}={value}\n" for key, value in settings.items()))
    return settings


def prepare_search_inputs(config: DictConfig, acquisitions: list[Path]) -> DictConfig:
    """Prepare decoys, workflow and acquisition manifest for the search stage.

    Parameters
    ----------
    config : DictConfig
        Extended FASTA location, entrapment-style FragPipe defaults and tools.
    acquisitions : list of Path
        DDA files belonging to this independent search batch.

    Returns
    -------
    DictConfig
        Search configuration with explicit prepared input paths.
    """
    root = Path(config.paths.output_dir)
    directory = root / "search_inputs"
    directory.mkdir(parents=True, exist_ok=False)
    database = directory / "target_decoy.faa"
    prepare_target_decoys(root / "extended.fasta", database, Path(config.tools.philosopher))
    workflow = directory / "search.workflow"
    prepare_fragpipe_workflow(config, database, workflow)
    manifest = directory / "search.fp-manifest"
    manifest.write_text("".join(f"{path.resolve()}\t{config.msfragger.experiment}\t\tDDA\n" for path in acquisitions))
    prepared = cast("DictConfig", OmegaConf.create(OmegaConf.to_container(config, resolve=True)))
    prepared.paths.target_decoy_fasta = str(database.resolve())
    prepared.paths.fragpipe_workflow = str(workflow.resolve())
    prepared.paths.fragpipe_manifest = str(manifest.resolve())
    prepared.paths.output_dir = str((root / "search").resolve())
    return prepared


def _run_search_job(config: DictConfig, acquisitions: list[Path]) -> None:
    prepared = prepare_search_inputs(config, acquisitions)
    scratch_root = None if config.paths.scratch_root is None else Path(config.paths.scratch_root)
    run_dda_search(prepared, scratch_root=scratch_root)


def _psm_reports(search_dir: Path) -> list[Path]:
    reports = sorted(search_dir.rglob("psm.tsv"))
    if not reports:
        raise FileNotFoundError(f"No peptide-spectrum match report under {search_dir}")
    return reports


def analyze_dda_reports(search_dir: Path, output_path: Path) -> None:
    """Count accepted target PSMs and AlphaNovo assignments in filtered reports.

    Parameters
    ----------
    search_dir : Path
        Search output containing Philosopher ``psm.tsv`` reports.
    output_path : Path
        Destination for a short text summary. Counts use reported probability
        at least 0.99 and distinguish PSMs from I/L-equivalent peptide sequences.
    """
    reports = _psm_reports(search_dir)
    psm_count = alphanovo_psm_count = 0
    peptides, alphanovo_peptides = set(), set()
    for report in reports:
        with report.open(newline="") as stream:
            for match in csv.DictReader(stream, delimiter="\t"):
                probability = float(match["Probability"])
                proteins = set(re.split(r"[;,]", match["Protein"] + ";" + match["Mapped Proteins"]))
                targets = {
                    protein.strip()
                    for protein in proteins
                    if protein.strip() and not protein.strip().startswith("rev_")
                }
                if not math.isfinite(probability) or probability < ACCEPT_PROBABILITY or not targets:
                    continue
                sequence = normalize_peptide_sequence(match["Peptide"])
                psm_count += 1
                peptides.add(sequence)
                if any(protein.startswith("a|alphanovo") for protein in targets):
                    alphanovo_psm_count += 1
                    alphanovo_peptides.add(sequence)
    output_path.write_text(
        "\n".join(
            (
                "DDA Search Report",
                f"Search directory: {search_dir}",
                f"Accepted target PSMs (reported probability >= {ACCEPT_PROBABILITY}): {psm_count:,}",
                f"Distinct peptide sequences (I/L equivalent): {len(peptides):,}",
                f"AlphaNovo-assigned PSMs (including shared reference assignments): {alphanovo_psm_count:,}",
                f"Distinct AlphaNovo-assigned peptide sequences (I/L equivalent): {len(alphanovo_peptides):,}",
            )
        )
        + "\n"
    )


def _run_analysis_job(config: DictConfig, repository_root: Path) -> None:
    output = Path(config.paths.output_dir)
    analyze_dda_reports(output / "search", output / "dda_search_report.txt")


def _write_submission(
    config: DictConfig, steps: tuple[DDASearchStep, ...], job_ids: dict[str, str], status: str
) -> None:
    output = Path(config.paths.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    _write_json(
        output / "dda_search_submission.json",
        {"status": status, "selected_stages": [step.value for step in steps], "job_ids": job_ids},
    )


def submit_dda_search_pipeline(config: DictConfig, repository_root: Path) -> dict[str, str]:
    """Submit the selected DDA stages with per-stage resources and dependencies.

    Parameters
    ----------
    config : DictConfig
        Dataset paths, filtering settings, MSFragger setup and stage resources.
    repository_root : Path
        Working directory for inference and shared FASTA preparation.

    Returns
    -------
    dict of str to str
        Submitted stage names and SLURM job identifiers.
    """
    steps = select_steps(config)
    hdf_files, acquisitions = validate_selected_steps(config, steps)
    resolved = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
    if DDASearchStep.INFERENCE in steps:
        resolved.paths.predictions = [str(Path(resolved.paths.output_dir) / "predictions/*_predictions.csv")]
    job_ids = {}
    previous_job_id = None
    _write_submission(resolved, steps, job_ids, "submitting")
    try:
        for step in steps:
            executor = submitit.AutoExecutor(**OmegaConf.to_container(resolved.workflow.executor))
            executor.update_parameters(**OmegaConf.to_container(resolved.workflow.stages[step.value]))
            if previous_job_id is not None:
                executor.update_parameters(slurm_dependency=f"afterok:{previous_job_id}")
            if step == DDASearchStep.INFERENCE:
                jobs = executor.map_array(
                    run_inference_job, [resolved] * len(hdf_files), [repository_root] * len(hdf_files), hdf_files
                )
                job_id = str(jobs[0].job_id).split("_", 1)[0]
            elif step == DDASearchStep.SEARCH:
                job_id = str(executor.submit(_run_search_job, resolved, acquisitions).job_id).split("_", 1)[0]
            else:
                runner = run_extend_fasta_job if step == DDASearchStep.EXTEND_FASTA else _run_analysis_job
                job_id = str(executor.submit(runner, resolved, repository_root).job_id).split("_", 1)[0]
            job_ids[step.value] = job_id
            previous_job_id = job_id
            _write_submission(resolved, steps, job_ids, "submitting")
    except Exception:
        _write_submission(resolved, steps, job_ids, "partial" if job_ids else "failed")
        raise
    _write_submission(resolved, steps, job_ids, "submitted")
    return job_ids


@app.command("run")
def run_cli(
    config: Annotated[Path, typer.Option("--config", exists=True, dir_okay=False)],
    scratch_root: Annotated[Path | None, typer.Option("--scratch-root", file_okay=False)] = None,
) -> None:
    """Run one already prepared search inside the current allocation."""
    run_dda_search(OmegaConf.load(config), scratch_root=scratch_root)


@app.command("submit")
def submit_cli(config: Annotated[Path, typer.Option("--config", exists=True, dir_okay=False)]) -> None:
    """Submit a staged DDA workflow from a YAML configuration."""
    repository = find_root("pyproject.toml", start=Path(__file__).resolve().parent)
    typer.echo(submit_dda_search_pipeline(OmegaConf.load(config), repository))


if __name__ == "__main__":
    app()
