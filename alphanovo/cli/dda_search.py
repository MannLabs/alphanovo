"""Run DDA discovery through inference, FASTA extension, MSFragger and analysis.

Inference, FASTA filtering and SLURM submission helpers are shared with DIA. The
DDA search stage runs stock FragPipe: MSFragger digests every database entry,
appended AlphaNovo peptides included, with the digestion and modification
settings of the DIA searches. Reference proteins get whole-sequence decoys and
appended peptides get decoys reversed except for their C-terminal residue.
Experiments can also call the prepared-search worker directly.
"""

import csv
import json
import math
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from enum import StrEnum
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

from loguru import logger
from omegaconf import DictConfig, OmegaConf
from pyteomics import fasta

from alphanovo.cli import search
from alphanovo.constants.search import ACCEPT_PROBABILITY, APPENDED_PREFIX, DECOY_PREFIX
from alphanovo.utils.entrapment import appended_only, passes_percolator_probability, target_proteins
from alphanovo.utils.fragpipe import (
    FragPipeRuntime,
    fragpipe_command,
    fragpipe_environment,
    prepare_acquisitions,
    read_fragpipe_manifest,
)
from alphanovo.utils.peptides import normalize_peptide_sequence

DATABASE_LINE = re.compile(r"^([ \t]*database\.db-path[ \t]*=)[^\r\n]*", re.MULTILINE)
INPUT_PATHS = ("target_decoy_fasta", "fragpipe_workflow", "fragpipe_manifest")
TOOL_PATHS = ("fragpipe", "tools_folder", "java_home")
# FragPipe passes its thread count to Percolator, which rejects more than 128.
PERCOLATOR_MAX_THREADS = 128


def _workflow_fields(contents: str) -> dict[str, str]:
    fields = {}
    for line in contents.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key, separator, value = line.partition("=")
        if not separator or key.strip() in fields:
            raise ValueError(f"Invalid or repeated FragPipe workflow field: {line}")
        fields[key.strip()] = value.strip()
    return fields


def _check_workflow_fields(fields: dict[str, str]) -> None:
    if fields.get("database.decoy-tag") != DECOY_PREFIX:
        raise ValueError(f"FragPipe workflow must set database.decoy-tag={DECOY_PREFIX}")
    if fields.get("msfragger.run-msfragger") != "true":
        raise ValueError("FragPipe workflow must set msfragger.run-msfragger=true")


def _read_workflow(path: Path) -> str:
    with path.open(newline="", encoding="utf-8") as handle:
        contents = handle.read()
    _check_workflow_fields(_workflow_fields(contents))
    return contents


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


def validate_dda_search_inputs(config: DictConfig) -> DictConfig:
    """Read the configured files and check the search workflow and resources.

    Parameters
    ----------
    config : DictConfig
        Prepared FASTA, FragPipe workflow, acquisition manifest and search resources.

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
        Path(resolved.tools.java_home) / "bin" / "java",
    ]
    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(f"Required DDA search file is missing: {path}")
    if Path(resolved.paths.output_dir).exists():
        raise FileExistsError(f"Search output directory already exists: {resolved.paths.output_dir}")
    _search_resources(resolved)
    _read_workflow(Path(resolved.paths.fragpipe_workflow))
    read_fragpipe_manifest(Path(resolved.paths.fragpipe_manifest))
    return resolved


def _input_paths(config: DictConfig) -> dict[str, Path]:
    paths = {name: Path(config.paths[name]) for name in INPUT_PATHS}
    paths.update(fragpipe=Path(config.tools.fragpipe), java=Path(config.tools.java_home) / "bin" / "java")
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


def _search_workflow(config: DictConfig, stage: Path) -> Path:
    contents = _read_workflow(Path(config.paths.fragpipe_workflow))
    # MSFragger writes its peptide index next to the database, so every search reads a private link.
    database = stage / "database" / Path(config.paths.target_decoy_fasta).name
    database.parent.mkdir()
    database.symlink_to(Path(config.paths.target_decoy_fasta).resolve())
    rewritten, count = DATABASE_LINE.subn(lambda match: match[1] + str(database), contents)
    if count != 1:
        raise ValueError("FragPipe workflow must contain one database.db-path line")
    workflow = stage / "search.workflow"
    with workflow.open("x", newline="", encoding="utf-8") as handle:
        handle.write(rewritten)
    return workflow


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
            Path(config.paths.fragpipe_manifest),
            stage,
            acquisition_dir=execution_root / "inputs",
            copy=scratch_root is not None,
        )
        ram_gb, threads_configured = _search_resources(config)
        threads = min(
            len(os.sched_getaffinity(0)) if "SLURM_JOB_ID" in os.environ else threads_configured,
            PERCOLATOR_MAX_THREADS,
        )
        runtime = FragPipeRuntime(
            Path(config.tools.fragpipe), Path(config.tools.tools_folder), Path(config.tools.java_home), ram_gb, threads
        )
        workflow = _search_workflow(config, stage)
        command = fragpipe_command(runtime, workflow, Path(manifest), stage)
        environment = fragpipe_environment(Path(config.tools.java_home), stage, temporary_root=execution_root)
        with (stage / "fragpipe.log").open("x", encoding="utf-8") as log:
            subprocess.run(command, cwd=stage, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)  # noqa: S603
        completed = {
            "status": "complete",
            "inputs": {name: str(path) for name, path in _input_paths(config).items()},
            "execution_inputs": execution_inputs,
            "execution_inputs_retained": scratch_root is None,
            "outputs": {
                "search_manifest": str(stage / "search.fp-manifest"),
                "workflow": str(workflow),
                "parameters": str(stage / "fragger.params"),
            },
            "command": command,
        }
        _write_json(stage / "COMPLETE.json", completed)
        return completed


def run_dda_search(config: DictConfig, *, scratch_root: Path | None = None) -> dict:
    """Run one prepared FragPipe search on private acquisition copies or links.

    Parameters
    ----------
    config : DictConfig
        Target/decoy FASTA, FragPipe workflow, acquisition manifest, tools and resources.
    scratch_root : Path or None
        Existing directory for temporary acquisition copies and working files.
        Without it, the search links to the acquisitions from its output directory.

    Returns
    -------
    dict
        Configured input paths and search output paths.
    """
    resolved = validate_dda_search_inputs(config)
    scratch_root = None if scratch_root is None else scratch_root.expanduser().resolve()
    return _execute_search(resolved, scratch_root=scratch_root)


class DDASearchStep(StrEnum):
    """Stages of the DDA discovery workflow."""

    INFERENCE = "inference"
    EXTEND_FASTA = "extend_fasta"
    SEARCH = "search"
    ANALYSIS = "analysis"


DDA_SEARCH_STEPS = tuple(DDASearchStep)
SEARCH_STAGE_DIRECTORIES = ("search_inputs", "search")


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
    return search.select_steps(config, DDA_SEARCH_STEPS)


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
    acquisitions = search.read_acquisition_files(config.paths.dda_files)
    if len({path.stem for path in acquisitions}) != len(acquisitions):
        raise ValueError("DDA acquisition stems must be unique for MSFragger output files")
    return acquisitions


def _search_stage_inputs(config: DictConfig, steps: tuple[DDASearchStep, ...]) -> list[Path]:
    output = Path(config.paths.output_dir)
    for name in SEARCH_STAGE_DIRECTORIES:
        if (output / name).exists():
            raise FileExistsError(f"Search stage directory already exists: {output / name}")
    acquisitions = read_dda_files(config)
    _search_resources(config)
    template = Path(config.msfragger.workflow_template)
    required = [
        *(("DDA acquisition", path) for path in acquisitions),
        ("FragPipe executable", Path(config.tools.fragpipe)),
        ("FragPipe workflow template", template),
    ]
    if DDASearchStep.EXTEND_FASTA not in steps:
        required.append(("extended FASTA", output / "extended.fasta"))
    search.require_files(required)
    _check_workflow_fields(fragpipe_workflow_settings(config, output / "search_inputs" / "target_decoy.faa"))
    return acquisitions


def validate_selected_steps(config: DictConfig, steps: tuple[DDASearchStep, ...]) -> tuple[list[Path], list[Path]]:
    """Check inputs that the selected earlier stages will not produce.

    The search stage also checks its FragPipe workflow and refuses existing
    stage directories, so a bad template or a rerun fails before submission.

    Parameters
    ----------
    config : DictConfig
        Paths, tools, filtering settings, executor and per-stage SLURM parameters.
    steps : tuple of DDASearchStep
        Stages selected for submission.

    Returns
    -------
    tuple of lists of Path
        Inference HDF files and DDA acquisitions.
    """
    required, hdf_files = search.shared_stage_inputs(config, steps)
    search.require_files(required)
    acquisitions = []
    if DDASearchStep.SEARCH in steps:
        acquisitions = _search_stage_inputs(config, steps)
    elif DDASearchStep.ANALYSIS in steps:
        _psm_reports(Path(config.paths.output_dir) / "search")
    return hdf_files, acquisitions


def prepare_target_decoys(source: Path, destination: Path) -> None:
    """Write every target followed by its decoy.

    Reference proteins are reversed whole. Appended AlphaNovo peptides are reversed
    except for their C-terminal residue: whole reversal would move a tryptic peptide's
    K or R to the N terminus, so its decoy would no longer look like a tryptic target.
    A peptide decoy that is I/L-equivalent to an appended target is dropped.

    Parameters
    ----------
    source : Path
        Target FASTA with reference proteins and appended ``a|`` peptides.
    destination : Path
        Target/decoy FASTA to create, with ``rev_`` decoy accessions.

    Example
    -------
    >>> import tempfile
    >>> from pathlib import Path
    >>> from alphanovo.cli.dda_search import prepare_target_decoys
    >>> directory = Path(tempfile.mkdtemp())
    >>> _ = (directory / "targets.faa").write_text(">sp|P1|ONE\\nMPEPTIDEK\\n>a|alphanovo_1\\nACDEK\\n")
    >>> prepare_target_decoys(directory / "targets.faa", directory / "target_decoy.faa")
    >>> print((directory / "target_decoy.faa").read_text(), end="")
    >sp|P1|ONE
    MPEPTIDEK
    >rev_sp|P1|ONE
    KEDITPEPM
    >a|alphanovo_1
    ACDEK
    >rev_a|alphanovo_1
    EDCAK
    """
    appended = {
        normalize_peptide_sequence(sequence)
        for header, sequence in fasta.read(str(source))
        if header.startswith(APPENDED_PREFIX)
    }
    with destination.open("x", encoding="utf-8") as handle:
        for header, sequence in fasta.read(str(source)):
            handle.write(f">{header}\n{sequence}\n")
            is_appended = header.startswith(APPENDED_PREFIX)
            decoy = fasta.reverse(sequence, keep_cterm=is_appended)
            if not (is_appended and normalize_peptide_sequence(decoy) in appended):
                handle.write(f">{DECOY_PREFIX}{header}\n{decoy}\n")


def fragpipe_workflow_settings(config: DictConfig, database: Path) -> dict[str, str]:
    """Combine the FragPipe workflow template, overrides, database and slice count.

    Parameters
    ----------
    config : DictConfig
        MSFragger template path, workflow overrides and database slice count.
    database : Path
        Target/decoy FASTA for this search batch.

    Returns
    -------
    dict of str to str
        Workflow fields in template order, overridden fields replaced.
    """
    settings = _workflow_fields(Path(config.msfragger.workflow_template).read_text(encoding="utf-8"))
    settings.update({key: str(value) for key, value in config.msfragger.workflow_overrides.items()})
    settings.update(
        {"database.db-path": str(database), "msfragger.misc.slice-db": str(config.msfragger.database_slices)}
    )
    return settings


def prepare_fragpipe_workflow(config: DictConfig, database: Path, workflow: Path) -> dict[str, str]:
    """Write the search settings with this batch's database and slice count.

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
    settings = fragpipe_workflow_settings(config, database)
    _check_workflow_fields(settings)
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
    prepare_target_decoys(root / "extended.fasta", database)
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
    """Count accepted target PSMs and those assigned only to appended AlphaNovo entries.

    Parameters
    ----------
    search_dir : Path
        Search output containing Philosopher ``psm.tsv`` reports.
    output_path : Path
        Destination for a short text summary. Counts use reported probability
        at least 0.99 and distinguish PSMs from I/L-equivalent peptide sequences.

    Raises
    ------
    ValueError
        If a reported probability is missing, nonfinite or outside [0, 1].
    """
    reports = _psm_reports(search_dir)
    psm_count = alphanovo_psm_count = 0
    peptides, alphanovo_peptides = set(), set()
    for report in reports:
        with report.open(newline="") as stream:
            for match in csv.DictReader(stream, delimiter="\t"):
                accepted = passes_percolator_probability(match["Probability"])
                targets = target_proteins(match)
                if not accepted or not targets:
                    continue
                sequence = normalize_peptide_sequence(match["Peptide"])
                psm_count += 1
                peptides.add(sequence)
                if appended_only(targets):
                    alphanovo_psm_count += 1
                    alphanovo_peptides.add(sequence)
    output_path.write_text(
        "\n".join(
            (
                "DDA Search Report",
                f"Search directory: {search_dir}",
                f"Accepted target PSMs (reported probability >= {ACCEPT_PROBABILITY}): {psm_count:,}",
                f"Distinct peptide sequences (I/L equivalent): {len(peptides):,}",
                f"AlphaNovo-only PSMs (every target protein appended): {alphanovo_psm_count:,}",
                f"Distinct AlphaNovo-only peptide sequences (I/L equivalent): {len(alphanovo_peptides):,}",
            )
        )
        + "\n"
    )


def _run_analysis_job(config: DictConfig) -> None:
    output = Path(config.paths.output_dir)
    analyze_dda_reports(output / "search", output / "dda_search_report.txt")


def submit_dda_search_pipeline(config: DictConfig, repository_root: Path) -> dict[str, str]:
    """Submit the selected DDA stages with per-stage resources and dependencies.

    Parameters
    ----------
    config : DictConfig
        Dataset paths, filtering settings, MSFragger setup and stage resources.
    repository_root : Path
        Working directory for inference.

    Returns
    -------
    dict of str to str
        Submitted stage names and SLURM job identifiers.
    """
    steps = select_steps(config)
    hdf_files, acquisitions = validate_selected_steps(config, steps)
    stage_calls = {
        DDASearchStep.INFERENCE: (search.run_inference_job, (repository_root, hdf_files)),
        DDASearchStep.EXTEND_FASTA: (search.run_extend_fasta_job, ()),
        DDASearchStep.SEARCH: (_run_search_job, (acquisitions,)),
        DDASearchStep.ANALYSIS: (_run_analysis_job, ()),
    }
    return search.submit_stages(config, steps, stage_calls, "dda_search_submission.json")
