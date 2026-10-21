"""Combine reference matches into peptide taxonomy using allocated CPU threads.

Inputs are prepared peptide searches, their protein matches and a CPU/memory
budget. This entry point assigns the requested CPUs and runs the shared reducer.
Outputs contain each spectrum's mapping result, distinct-peptide taxonomy and
per-acquisition peptide memberships.
"""

import os
from pathlib import Path

import typer

from alphanovo.utils.logging import configure_logging
from experiments.metaproteomics_explorations import package_mapping_reduce as serial
from experiments.metaproteomics_explorations import package_mapping_scan as scanner

app = typer.Typer(add_completion=False, no_args_is_help=True)
OUTPUT_NAMES = ("owner_outcomes.parquet", "peptide_maps.parquet", "memberships.parquet")
_ingest = serial._ingest
_factor = serial._factor
_write_outputs = serial._write_outputs
_execute = serial._execute
GROUP_SCHEMA = serial.GROUP_SCHEMA


def reduce(
    prepared: Path,
    scan_output: Path,
    output: Path,
    resources: dict,
    progress_seconds: float = 60,
) -> dict:
    """Run peptide-match reduction with the requested CPU and memory budget.

    Parameters
    ----------
    prepared : Path
        Query preparation JSON or its directory.
    scan_output : Path
        Completed reference-search JSON or its directory.
    output : Path
        Output directory for spectrum and peptide results.
    resources : dict
        Explicit ``memory_gb``, ``threads`` and ``scratch_root`` settings.
    progress_seconds : float
        Time between progress messages.

    Returns
    -------
    dict
        Result paths, spectrum/peptide counts and search completion states.
    """
    topology = scanner._topology(resources["threads"])
    old_affinity = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0, set(topology["worker_cpus"]))
        return serial.reduce(
            prepared,
            scan_output,
            output,
            resources,
            progress_seconds,
        )
    finally:
        os.sched_setaffinity(0, old_affinity)


@app.command()
def main(  # noqa: PLR0913 -- explicit bounded scientific stages
    prepared: Path = typer.Option(...),
    scan_output: Path = typer.Option(...),
    output: Path = typer.Option(...),
    scratch_root: Path = typer.Option(...),
    threads: int = typer.Option(..., min=1),
    memory_gb: int = typer.Option(..., min=1),
    progress_seconds: float = typer.Option(60, min=1),
) -> None:
    """Combine reference matches into spectrum and peptide result files."""
    configure_logging(output.parent / f"{output.name}.reduce.log")
    reduce(
        prepared,
        scan_output,
        output,
        {"memory_gb": memory_gb, "scratch_root": scratch_root, "threads": threads},
        progress_seconds=progress_seconds,
    )


if __name__ == "__main__":
    app()
