"""Run the Figure 5 raw-input analysis and its main figure and consolidated supplement."""

import os
import shlex
import subprocess
import sys
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
from loguru import logger

from experiments.metaproteomics_explorations import figure5_clustering as clustering
from experiments.metaproteomics_explorations import figure5_inputs as inputs
from experiments.metaproteomics_explorations import figure5_render as rendering
from experiments.metaproteomics_explorations import figure5_screening as screening
from experiments.metaproteomics_explorations import figure5_search_results as reporting
from experiments.metaproteomics_explorations import figure5_taxonomy as taxonomy
from experiments.metaproteomics_explorations import figure5_validation as validation

app = typer.Typer(add_completion=False, no_args_is_help=True)


class Stage(StrEnum):
    """Explicit execution boundaries for scoped retries in a fresh generation."""

    ALL = "all"
    PREPARE = "prepare"
    SEARCH = "search"
    REPORT = "report"
    TAXONOMY = "taxonomy"
    VALIDATION = "validation"
    RENDER = "render"


def allocation(config: dict) -> None:
    """Reject heavy work outside an allocation or above its CPU/memory bounds."""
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


def prepare(config: dict) -> None:
    """Extract raw owners, screen complete references and prepare eleven batches."""
    raw = inputs.read_json(inputs.prepare_inputs(config))
    root = Path(config["output_root"])
    output = root / "sequence_preparation"
    screening.prepare_candidates({**config, "output_root": str(output)}, raw)
    candidates = inputs.read_json(output / "candidates" / "COMPLETE.json")["populations"]
    inputs.prepare_searches(config, raw, candidates)


def search(config: dict, name: str | None = None) -> None:
    """Run separate complete native search/rescoring populations sequentially."""
    inputs.validate_search_resources(config, name)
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
    """Apply inclusive reported Probability >= 0.99 before report aggregation."""
    root = Path(config["output_root"])
    prepared = inputs.read_json(root / "PREPARED.json")
    for row in prepared["searches"]:
        reporting.prepare_search(root, row["name"], output=root / "reporting" / "searches" / row["name"])
    reporting.aggregate_results(root, output=root / "reporting" / "summary", workers=config["resources"]["workers"])


def map_taxonomy(config: dict) -> None:
    """Annotate qualifying owners and map every configured reference record."""
    root = Path(config["output_root"])
    resources = config["resources"]
    output = root / "taxonomy"
    taxonomy.prepare(
        root,
        output=output,
        inputs=root / "inputs" / "COMPLETE.json",
        workers=resources["workers"],
        memory_gb=resources["memory_gb"],
    )
    taxonomy.map_queries(root, output=output, workers=resources["workers"], memory_gb=resources["memory_gb"])
    taxonomy.reduce(
        root,
        output=output,
        scratch_root=Path(config["scratch_root"]),
        threads=resources["cpus"],
        memory_gb=resources["memory_gb"],
        food_catalogue=Path(config["food_catalogue"]),
    )


def validate(config: dict) -> None:
    """Recompute held-out recovery and pooled reference-clustering assessments."""
    root = Path(config["output_root"])
    validation.run_reinjection(config, root, output=root / "validation" / "reinjection")
    clustering.run(config, _raw(config), output=root / "validation" / "pooled")


def render(config: dict) -> None:
    """Render the main figure and consolidated supplement."""
    root = Path(config["output_root"])
    rendering.render(
        results_root=root / "reporting" / "summary",
        taxonomy_root=root / "taxonomy",
        reinjection_root=root / "validation" / "reinjection",
        clustering_root=root / "validation" / "pooled",
        example_data=root / "validation" / "pooled" / "summary" / "example_data.json",
        svg_renderer=Path(config["tools"]["svg_renderer"]),
        cohort=root / "inputs" / "cohort.csv",
        output=root / "artwork",
        family="all",
        layout=rendering.DEFAULT_LAYOUT,
        food_catalogue=root / "taxonomy" / "data" / "food_counts.csv",
    )


def execute(config: dict, stage: Stage, *, search_name: str | None = None) -> None:
    """Execute the explicit stage sequence with one bounded allocation."""
    if stage != Stage.RENDER:
        allocation(config)
    inputs.private_scratch(config)
    if search_name is not None and stage != Stage.SEARCH:
        raise ValueError("--search-name is valid only for --stage search")
    functions = {
        Stage.PREPARE: prepare,
        Stage.SEARCH: search,
        Stage.REPORT: report,
        Stage.TAXONOMY: map_taxonomy,
        Stage.VALIDATION: validate,
        Stage.RENDER: render,
    }
    stages = list(functions) if stage == Stage.ALL else [stage]
    for selected in stages:
        logger.info("Figure 5 stage: {}", selected)
        if selected == Stage.SEARCH:
            search(config, search_name)
        else:
            functions[selected](config)


@app.command("run")
def run_cli(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    stage: Annotated[Stage, typer.Option()] = Stage.ALL,
    search_name: Annotated[str | None, typer.Option()] = None,
    search_index: Annotated[int | None, typer.Option(min=0, max=10, hidden=True)] = None,
) -> None:
    """Run raw inputs through finished figures, or one explicit retry boundary."""
    configuration = inputs.load_config(config)
    if search_index is not None:
        if stage != Stage.SEARCH or search_name is not None:
            raise ValueError("An array search index requires stage search without --search-name")
        prepared = inputs.read_json(Path(configuration["output_root"]) / "PREPARED.json")
        search_name = prepared["searches"][search_index]["name"]
    execute(configuration, stage, search_name=search_name)


@app.command("check")
def check_cli(config: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    """Check raw paths, cohort ownership and resource limits without computation."""
    configuration = inputs.load_config(config)
    populations = inputs.search_populations(inputs.read_cohort(Path(configuration["cohort"])))
    for population in populations:
        typer.echo(
            f"{population['name']}: {len(population['run_stems'])} acquisitions; candidates={population['candidates']}"
        )


@app.command("submit")
def submit_cli(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    stage: Annotated[Stage, typer.Option()] = Stage.ALL,
    search_name: Annotated[str | None, typer.Option()] = None,
    search_parallelism: Annotated[int, typer.Option(min=1, max=11)] = 1,
) -> None:
    """Submit one CPU allocation running the same explicit local stage sequence."""
    configuration = inputs.load_config(config)
    if search_name is not None and stage != Stage.SEARCH:
        raise ValueError("--search-name is valid only for --stage search")
    if search_parallelism != 1 and (stage != Stage.SEARCH or search_name is not None):
        raise ValueError("--search-parallelism requires stage search without --search-name")
    if stage == Stage.SEARCH:
        inputs.validate_search_resources(configuration, search_name)
    resources = configuration["resources"]
    logs = Path(configuration["output_root"]) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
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
    arguments = [
        "sbatch",
        "--parsable",
        "--nodes=1",
        "--ntasks=1",
        f"--cpus-per-task={resources['cpus']}",
        f"--mem={resources['memory_gb']}G",
        f"--time={resources['timeout_minutes']}",
        f"--partition={configuration['slurm']['partition']}",
        f"--output={logs / '%j.log'}",
        f"--chdir={Path(__file__).resolve().parents[2]}",
        "--job-name=figure5",
    ]
    if configuration["slurm"]["account"] is not None:
        arguments.append(f"--account={configuration['slurm']['account']}")
    wrapped = shlex.join(command)
    if stage == Stage.SEARCH and search_name is None:
        prepared = inputs.read_json(Path(configuration["output_root"]) / "PREPARED.json")
        if len(prepared["searches"]) != 11:
            raise ValueError("Require all eleven prepared independent search populations")
        arguments.append(f"--array=0-10%{search_parallelism}")
        wrapped += ' --search-index "$SLURM_ARRAY_TASK_ID"'
    arguments.extend(["--wrap", wrapped])
    result = subprocess.run(arguments, check=True, capture_output=True, text=True)  # noqa: S603
    typer.echo(result.stdout.strip())


if __name__ == "__main__":
    app()
