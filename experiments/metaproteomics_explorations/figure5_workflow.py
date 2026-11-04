"""Build Figure 5 from saved predictions, measured spectra and protein references.

The configured steps select discovery peptides, run reference-only and expanded
searches, count accepted matches, assign taxonomy, check held-out recovery and
UHGP-90 clustering omissions, then draw the main figure and supplement. Large steps
run inside SLURM jobs; the same configuration supplies their paths and resources.

Run from the repository root::

    uv run python -m experiments.metaproteomics_explorations.figure5_workflow --help

``submit`` sends one stage to SLURM and prints its job ID; ``--after`` makes the
job wait for earlier jobs to succeed, so the stages can be chained in one go.
"""

import os
import shlex
import subprocess
from enum import StrEnum
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import typer
from loguru import logger
from pyprojroot import find_root

from experiments.metaproteomics_explorations import figure5_clustering as clustering
from experiments.metaproteomics_explorations import figure5_inputs as inputs
from experiments.metaproteomics_explorations import figure5_render as rendering
from experiments.metaproteomics_explorations import figure5_screening as screening
from experiments.metaproteomics_explorations import figure5_search_results as reporting
from experiments.metaproteomics_explorations import figure5_taxonomy as taxonomy
from experiments.metaproteomics_explorations import figure5_validation as validation

app = typer.Typer(add_completion=False, no_args_is_help=True)


class Stage(StrEnum):
    """Processing steps that can run in separate SLURM jobs."""

    ALL = "all"
    INPUTS = "inputs"
    CANDIDATES = "candidates"
    PREPARE = "prepare"
    SEARCH = "search"
    REPORT = "report"
    TAXONOMY = "taxonomy"
    VALIDATION = "validation"
    RENDER = "render"


def allocation(config: dict) -> None:
    """Check that the requested CPUs and memory fit the current SLURM job.

    Parameters
    ----------
    config : dict
        Resolved Figure 5 configuration from ``figure5_inputs.load_config``.

    Raises
    ------
    ValueError
        If no SLURM job is active or the configured resources exceed it.
    """
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("Run scientific stages inside SLURM; use the submit command from a login node")
    resources = config["resources"]
    cpus = len(os.sched_getaffinity(0))
    if resources["cpus"] > cpus:
        raise ValueError(f"Configured CPUs exceed this task's affinity ({cpus})")
    memory = os.environ.get("SLURM_MEM_PER_NODE")
    if memory is not None and resources["memory_gb"] * 1024 > int(memory):
        raise ValueError("Configured memory exceeds this SLURM allocation")
    inputs.validate_resources(resources)


def _raw(config: dict) -> dict:
    return inputs.read_json(Path(config["output_root"]) / "inputs" / "COMPLETE.json")


def prepare_inputs(config: dict) -> None:
    """Save eligible predictions with their acquisition and prediction file paths.

    Parameters
    ----------
    config : dict
        Resolved Figure 5 configuration from ``figure5_inputs.load_config``.
    """
    inputs.prepare_inputs(config)


def _sequence_preparation(config: dict) -> dict:
    return {**config, "output_root": str(Path(config["output_root"]) / "sequence_preparation")}


def candidates(config: dict, scope: str | None = None) -> None:
    """Select discovery peptides for one or every discovery set.

    Parameters
    ----------
    config : dict
        Resolved Figure 5 configuration from ``figure5_inputs.load_config``.
    scope : str or None, optional
        Discovery set from ``figure5_screening.discovery_scopes``; None runs every set.
    """
    raw = _raw(config)
    scopes = list(screening.discovery_scopes(raw))
    if scope is not None:
        if scope not in scopes:
            raise ValueError(f"Unknown discovery set: {scope}")
        scopes = [scope]
    for selected in scopes:
        logger.info("Discovery set: {}", selected)
        screening.prepare_scope(_sequence_preparation(config), raw, selected)


def prepare(config: dict) -> None:
    """Combine the discovery sets and prepare the searches.

    Parameters
    ----------
    config : dict
        Resolved Figure 5 configuration from ``figure5_inputs.load_config``.
    """
    raw = _raw(config)
    populations = screening.combine_candidates(_sequence_preparation(config), raw)
    inputs.prepare_searches(config, raw, populations)


def search(config: dict, name: str | None = None) -> None:
    """Run each selected database search and its confidence estimation.

    Parameters
    ----------
    config : dict
        Resolved Figure 5 configuration from ``figure5_inputs.load_config``.
    name : str or None, optional
        Search listed in ``PREPARED.json``; None runs every search.
    """
    prepared = inputs.read_json(Path(config["output_root"]) / "PREPARED.json")
    names = [row["name"] for row in prepared["searches"]]
    if name is not None:
        if name not in names:
            raise ValueError(f"Unknown search population: {name}")
        names = [name]
    for selected in names:
        logger.info("Native search: {}", selected)
        inputs.search_one(config, selected)


def report(config: dict) -> None:
    """Count target peptide-spectrum matches with reported Probability >= 0.99.

    Parameters
    ----------
    config : dict
        Resolved Figure 5 configuration from ``figure5_inputs.load_config``.
    """
    root = Path(config["output_root"])
    prepared = inputs.read_json(root / "PREPARED.json")
    for row in prepared["searches"]:
        reporting.prepare_search(root, row["name"], output=root / "reporting" / "searches" / row["name"])
    reporting.aggregate_results(root, output=root / "reporting" / "summary", workers=config["resources"]["workers"])


def map_taxonomy(config: dict) -> None:
    """Map accepted peptide matches to the configured protein references and taxa.

    Parameters
    ----------
    config : dict
        Resolved Figure 5 configuration from ``figure5_inputs.load_config``.
    """
    root = Path(config["output_root"])
    resources = config["resources"]
    output = root / "taxonomy"
    taxonomy.prepare(
        root,
        output=output,
        inputs=root / "inputs" / "COMPLETE.json",
        workers=resources["workers"],
    )
    taxonomy.map_queries(root, output=output, workers=resources["workers"])
    taxonomy.reduce(
        root,
        output=output,
        scratch_root=Path(config["scratch_root"]),
        threads=resources["cpus"],
        food_catalogue=Path(config["food_catalogue"]),
    )


def validate(config: dict) -> None:
    """Check held-out peptide recovery and UHGP-90 clustering omissions for AlphaNovo matches.

    Parameters
    ----------
    config : dict
        Resolved Figure 5 configuration from ``figure5_inputs.load_config``.
    """
    root = Path(config["output_root"])
    validation.run_reinjection(root, root / "validation" / "reinjection")
    clustering.run(config, _raw(config), output=root / "validation" / "pooled")


def render(config: dict) -> None:
    """Draw the main figure and supplement from the completed result tables.

    Parameters
    ----------
    config : dict
        Resolved Figure 5 configuration from ``figure5_inputs.load_config``.
    """
    root = Path(config["output_root"])
    rendering.render(
        results_root=root / "reporting" / "summary",
        taxonomy_root=root / "taxonomy",
        reinjection_root=root / "validation" / "reinjection",
        clustering_root=root / "validation" / "pooled",
        example_data=root / "validation" / "pooled" / "summary" / "example_data.json",
        cohort=root / "inputs" / "cohort.csv",
        inputs_record=root / "inputs" / "COMPLETE.json",
        output=root / "artwork",
        family="all",
        layout=rendering.DEFAULT_LAYOUT,
        food_catalogue=root / "taxonomy" / "data" / "food_counts.csv",
    )


def execute(config: dict, stage: Stage, *, search_name: str | None = None, scope: str | None = None) -> None:
    """Run the selected processing steps in the current allocation.

    Rendering alone runs without a SLURM allocation or scratch directory.

    Parameters
    ----------
    config : dict
        Resolved Figure 5 configuration from ``figure5_inputs.load_config``.
    stage : Stage
        Step to run, or ``Stage.ALL`` for every step in order.
    search_name : str or None, optional
        Single search for ``Stage.SEARCH``.
    scope : str or None, optional
        Single discovery set for ``Stage.CANDIDATES``.
    """
    if search_name is not None and stage != Stage.SEARCH:
        raise ValueError("--search-name is valid only for --stage search")
    if scope is not None and stage != Stage.CANDIDATES:
        raise ValueError("--scope is valid only for --stage candidates")
    if stage == Stage.RENDER:
        render(config)
        return
    allocation(config)
    functions = {
        Stage.INPUTS: prepare_inputs,
        Stage.CANDIDATES: candidates,
        Stage.PREPARE: prepare,
        Stage.SEARCH: search,
        Stage.REPORT: report,
        Stage.TAXONOMY: map_taxonomy,
        Stage.VALIDATION: validate,
        Stage.RENDER: render,
    }
    stages = list(functions) if stage == Stage.ALL else [stage]
    scratch = Path(config["scratch_root"])
    scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="figure5-", dir=scratch) as temporary:
        configuration = {**config, "scratch_root": temporary}
        for selected in stages:
            logger.info("Figure 5 stage: {}", selected)
            if selected == Stage.SEARCH:
                search(configuration, search_name)
            elif selected == Stage.CANDIDATES:
                candidates(configuration, scope)
            else:
                functions[selected](configuration)


@app.command("run")
def run_cli(  # noqa: PLR0913
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    stage: Annotated[Stage, typer.Option()] = Stage.ALL,
    search_name: Annotated[str | None, typer.Option()] = None,
    search_index: Annotated[int | None, typer.Option(min=0, max=10, hidden=True)] = None,
    scope: Annotated[str | None, typer.Option()] = None,
    scope_index: Annotated[int | None, typer.Option(min=0, hidden=True)] = None,
) -> None:
    """Run the analysis or one selected processing step."""
    configuration = inputs.load_config(config)
    if scope_index is not None:
        if stage != Stage.CANDIDATES or scope is not None:
            raise ValueError("An array scope index requires stage candidates without --scope")
        scope = list(screening.discovery_scopes(_raw(configuration)))[scope_index]
    if search_index is not None:
        if stage != Stage.SEARCH or search_name is not None:
            raise ValueError("An array search index requires stage search without --search-name")
        prepared = inputs.read_json(Path(configuration["output_root"]) / "PREPARED.json")
        search_name = prepared["searches"][search_index]["name"]
    execute(configuration, stage, search_name=search_name, scope=scope)


@app.command("check")
def check_cli(config: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    """Check configured input paths, acquisition splits and requested resources."""
    configuration = inputs.load_config(config)
    populations = inputs.search_populations(inputs.read_cohort(Path(configuration["cohort"])), configuration["folds"])
    for population in populations:
        typer.echo(
            f"{population['name']}: {len(population['run_stems'])} acquisitions; candidates={population['candidates']}"
        )


@app.command("submit")
def submit_cli(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    stage: Annotated[Stage, typer.Option()] = Stage.ALL,
    search_name: Annotated[str | None, typer.Option()] = None,
    array_parallelism: Annotated[int, typer.Option(min=1, help="Array tasks running at once")] = 1,
    after: Annotated[list[str] | None, typer.Option(help="Job ID that must succeed first; repeatable")] = None,
) -> None:
    """Submit the selected processing steps as a CPU SLURM job and print its job ID."""
    configuration = inputs.load_config(config)
    if search_name is not None and stage != Stage.SEARCH:
        raise ValueError("--search-name is valid only for --stage search")
    array = stage == Stage.CANDIDATES or (stage == Stage.SEARCH and search_name is None)
    if array_parallelism != 1 and not array:
        raise ValueError("--array-parallelism requires stage candidates, or stage search without --search-name")
    resources = configuration["resources"]
    logs = Path(configuration["output_root"]) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    command = [
        "uv",
        "run",
        "--no-sync",
        "python",
        "-m",
        "experiments.metaproteomics_explorations.figure5_workflow",
        "run",
        "--config",
        str(config.resolve()),
        "--stage",
        stage.value,
    ]
    if search_name is not None:
        command.extend(["--search-name", search_name])
    thread_environment = ",".join(
        f"{name}={resources['native_threads']}"
        for name in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMBA_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        )
    )
    arguments = [
        "sbatch",
        "--parsable",
        "--nodes=1",
        "--ntasks=1",
        f"--cpus-per-task={resources['cpus']}",
        f"--mem={resources['memory_gb']}G",
        f"--time={resources['timeout_minutes']}",
        f"--partition={configuration['slurm']['partition']}",
        f"--threads-per-core={configuration['slurm']['threads_per_core']}",
        f"--export=ALL,SLURM_CPU_BIND=none,{thread_environment}",
        f"--output={logs / '%j.log'}",
        f"--chdir={find_root('pyproject.toml', start=Path(__file__).resolve().parent)}",
        "--job-name=figure5",
    ]
    if configuration["slurm"]["account"] is not None:
        arguments.append(f"--account={configuration['slurm']['account']}")
    if after:
        arguments.append(f"--dependency=afterok:{':'.join(after)}")
    wrapped = shlex.join(command)
    if array:
        rows = inputs.read_cohort(Path(configuration["cohort"]))
        if stage == Stage.SEARCH:
            tasks = len(inputs.search_populations(rows, configuration["folds"]))
            wrapped += ' --search-index "$SLURM_ARRAY_TASK_ID"'
        else:
            raw = {"runs": rows, "folds": inputs.cohort_folds(rows, configuration["folds"])}
            tasks = len(screening.discovery_scopes(raw))
            wrapped += ' --scope-index "$SLURM_ARRAY_TASK_ID"'
        arguments.append(f"--array=0-{tasks - 1}%{array_parallelism}")
    arguments.extend(["--wrap", wrapped])
    result = subprocess.run(arguments, check=True, capture_output=True, text=True)  # noqa: S603
    typer.echo(result.stdout.strip())


if __name__ == "__main__":
    app()
