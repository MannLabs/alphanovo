"""Evaluate the pooled gut search with paired shuffled entrapment controls.

Run from the repository root::

    uv run python -m experiments.metaproteomics_explorations.entrapment submit

The command submits preparation, one pooled FragPipe search, a Philosopher
threshold sweep and rendering through the configured login host. Existing
searches are read as inputs. All new outputs and temporary files use the
configured output root. Use ``run --stage prepare|search|analyze|render`` to
run an individual stage inside its SLURM allocation.
"""

import os
import shlex
import shutil
import subprocess
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import typer
from loguru import logger
from omegaconf import OmegaConf
from pyprojroot import find_root

from alphanovo.cli import dda_search
from alphanovo.utils.entrapment import target_proteins
from alphanovo.utils.figures import layout
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import apply_panel_style
from alphanovo.utils.figures.units import PT_PER_INCH, PT_PER_MM
from alphanovo.utils.logging import configure_logging
from experiments.entrapment import calibration, dda
from experiments.entrapment.estimators import flag_entrapment_hits
from experiments.metaproteomics_explorations.entrapment_controls import prepare_controls, write_interleaved_database
from experiments.metaproteomics_explorations.figure5_inputs import read_json, write_json

DEFAULT_CONFIG = Path(__file__).with_suffix(".yaml")
app = typer.Typer(add_completion=False, no_args_is_help=True)


class Stage(StrEnum):
    """Dependent steps of the pooled shuffled-control experiment."""

    PREPARE = "prepare"
    SEARCH = "search"
    ANALYZE = "analyze"
    RENDER = "render"


def _load_config(path: Path) -> dict:
    return OmegaConf.to_container(OmegaConf.load(path), resolve=True, throw_on_missing=True)


def _environment(config: dict) -> dict[str, str]:
    root = Path(config["output_root"])
    folders = {
        "TMPDIR": Path(config["scratch_root"]),
        "UV_CACHE_DIR": root / "cache" / "uv",
        "XDG_CACHE_HOME": root / "cache",
        "MPLCONFIGDIR": root / "cache" / "matplotlib",
        "NUMBA_CACHE_DIR": root / "cache" / "numba",
    }
    for path in folders.values():
        path.mkdir(parents=True, exist_ok=True)
    return {
        **{key: str(path) for key, path in folders.items()},
        "PYTHONDONTWRITEBYTECODE": "1",
        "SLURM_CPU_BIND": "none",
        **dict.fromkeys(
            ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS"),
            "1",
        ),
    }


def _prepare(config: dict) -> None:
    root = Path(config["output_root"])
    inputs = root / "inputs"
    inputs.mkdir(exist_ok=False)
    prepared = read_json(Path(config["source_root"]) / "PREPARED.json")
    receipt = prepare_controls(config, prepared)
    original = next(row for row in prepared["searches"] if row["name"] == "pooled_augmented")
    standard = next(row for row in prepared["searches"] if row["name"] == "pooled_standard")
    database = inputs / "pooled_shuffled.faa"
    write_interleaved_database(
        Path(receipt["inputs"]["targets"]), Path(standard["database"]), receipt["pairs"], database
    )
    search_config = OmegaConf.load(original["config"])
    workflow = inputs / "pooled_shuffled.workflow"
    manifest = inputs / "pooled_shuffled.fp-manifest"
    shutil.copyfile(search_config.paths.fragpipe_manifest, manifest)
    contents = dda_search._read_workflow(Path(search_config.paths.fragpipe_workflow))
    contents, replacements = dda_search.DATABASE_LINE.subn(lambda match: match[1] + str(database), contents)
    if replacements != 1:
        raise ValueError("The saved workflow must have exactly one database path")
    workflow.write_text(contents)
    search_config.paths.target_decoy_fasta = str(database)
    search_config.paths.fragpipe_workflow = str(workflow)
    search_config.paths.fragpipe_manifest = str(manifest)
    search_config.paths.output_dir = str(root / "search")
    search_config.paths.scratch_root = config["scratch_root"]
    resources = config["resources"]["search"]
    search_config.workflow.stages.search.cpus_per_task = resources["cpus"]
    search_config.workflow.stages.search.mem_gb = resources["memory_gb"]
    search_config.workflow.stages.search.timeout_min = resources["minutes"]
    search_config.workflow.stages.search.slurm_partition = config["slurm"]["partition"]
    search_config.workflow.executor.folder = str(root / "logs" / "%j")
    OmegaConf.save(search_config, inputs / "search.yaml", resolve=True)
    write_json(
        root / "PREPARED.json",
        {"source": original["config"], "config": str(inputs / "search.yaml"), "runs": original["run_stems"]},
    )


def _search(config: dict) -> None:
    root = Path(config["output_root"])
    search_config = OmegaConf.load(read_json(root / "PREPARED.json")["config"])
    dda_search.run_dda_search(search_config, scratch_root=Path(config["scratch_root"]))


def load_hits(path: Path, runs: set[str]) -> pd.DataFrame:
    """Read pooled PSMs while excluding search decoys and reference assignments.

    Parameters
    ----------
    path : pathlib.Path
        Philosopher PSM report after pooled threshold filtering.
    runs : set of str
        Acquisition names from the unchanged pooled manifest.

    Returns
    -------
    pandas.DataFrame
        Candidate/control PSMs with normalized peptides and acquisition names.
    """
    frame = pd.read_csv(path, sep="\t", usecols=[*dda.PSM_COLUMNS, "Spectrum"], keep_default_na=False)
    proteins = frame[["Protein", "Mapped Proteins"]].apply(lambda row: target_proteins(row.to_dict()), axis=1)
    frame = frame.loc[proteins.map(bool)].copy()
    frame["run"] = frame["Spectrum"].str.rsplit(".", n=3).str[0]
    if set(frame["run"]) - runs:
        raise ValueError(f"Unexpected acquisitions in {path}")
    ids = proteins.loc[frame.index].map(";".join)
    return flag_entrapment_hits(frame, ids, frame["Peptide"], dda.MIN_LENGTH)


def estimate_populations(
    receipt: dict, hits: pd.DataFrame, level: float, runs: list[str], max_length: int
) -> tuple[list[dict], list[dict]]:
    """Count pooled peptides and each acquisition without refitting confidence.

    Parameters
    ----------
    receipt : dict
        Frozen candidate/control pairs.
    hits : pandas.DataFrame
        Pooled-filtered rows from ``load_hits``.
    level : float
        Philosopher PSM, ion and peptide FDR threshold.
    runs : list of str
        All acquisitions, including any with no accepted panel peptides.
    max_length : int
        Upper searchable length from the saved MSFragger workflow.

    Returns
    -------
    tuple of lists
        Pooled and acquisition-specific estimates before/after the probability filter.
    """
    pooled = dda.sweep_rows(receipt, {level: hits}, max_length=max_length)
    by_run = []
    for run in runs:
        rows = dda.sweep_rows(receipt, {level: hits.loc[hits.run == run]}, max_length=max_length)
        by_run.extend({**row, "run": run} for row in rows)
    return pooled, by_run


def _analyze(config: dict) -> None:
    root = Path(config["output_root"])
    prepared = read_json(root / "PREPARED.json")
    search_config = OmegaConf.load(prepared["config"])
    settings = dda_search._workflow_fields(Path(search_config.paths.fragpipe_workflow).read_text())
    max_length = int(settings["msfragger.digest_max_length"])
    receipt = read_json(root / "entrapment_sets.json")
    executable = Path(search_config.tools.tools_folder) / "Philosopher" / "philosopher-v5.1.1"
    pooled, by_run = [], []
    for level in dda.FDR_LEVELS:
        dda._filter_level(
            root / "search",
            Path(search_config.paths.target_decoy_fasta),
            level,
            search_config.msfragger.experiment,
            executable,
        )
        hits = load_hits(dda._sweep_psm(root / "search", level), set(prepared["runs"]))
        combined, individual = estimate_populations(receipt, hits, level, prepared["runs"], max_length)
        pooled.extend(combined)
        by_run.extend(individual)
        logger.info("FDR {}: {}", level, combined)
    pd.DataFrame(pooled).to_csv(root / "dda_qsweep.csv", index=False)
    pd.DataFrame(by_run).to_csv(root / "dda_qsweep_per_run.csv", index=False)
    working = [row for row in pooled if row["fdr_level"] == calibration.WORKING_LEVEL]
    before, after = working
    write_json(
        root / "entrapment_summary.json",
        {
            "counting_unit": "distinct I/L-equivalent complete candidate and shuffled-control sequences",
            "denominator": "accepted candidate plus entrapment peptides, excluding reference-shared assignments",
            "min_length": dda.MIN_LENGTH,
            "max_length": max_length,
            "working_level": calibration.WORKING_LEVEL,
            "estimates": working,
            "retained_candidates_fraction": after["N_T"] / before["N_T"] if before["N_T"] else None,
        },
    )


def render_calibration(root: Path) -> None:
    """Draw the two pooled shuffled-control comparisons using Figure 3 styling.

    Parameters
    ----------
    root : pathlib.Path
        Directory containing ``dda_qsweep.csv`` and receiving PDF/PNG artwork.
    """
    sweep = pd.read_csv(root / "dda_qsweep.csv")
    apply_panel_style()
    width = plot_settings.preset_sizes["single"] * PT_PER_MM
    fig = plt.figure(figsize=(width / PT_PER_INCH, width / PT_PER_INCH), dpi=plot_settings.export["dpi"])
    axes = [fig.add_axes([0, 0, 0.1, 0.1]) for _ in range(2)]
    for ax, evidence in zip(axes, ("none", "accept_list"), strict=True):
        calibration.calibration_tile(
            ax, sweep, "shuffled", list(calibration.ESTIMATOR_STYLE), evidence, "fdr_level", annotation_format=".4f"
        )
        ax.set_title(calibration.tile_title("shuffled", evidence, "PSM probability ≥ 0.99", wrap=True))
    legend = calibration.estimator_legend(fig)
    note = fig.text(
        0,
        0,
        "denominator: accepted candidate + entrapment peptides",
        ha="center",
        va="top",
        fontsize=plot_settings.font_sizes["small"],
    )

    def place() -> list[float]:
        left, right = [layout.decorations_pt(ax) for ax in axes]
        middle = left[2] + layout.TILE_GAP_PT + right[0]
        side = (width - left[0] - middle - right[2]) / 2
        top = layout.letter_lead(fig) + max(left[1], right[1])
        legend_extent = layout.extent_pt(fig, [legend])
        legend_height = legend_extent[3] - legend_extent[1]
        legend_top = top + side + max(left[3], right[3]) + layout.LEGEND_GAP_PT
        note_top = legend_top + legend_height + layout.LEGEND_GAP_PT
        note_extent = layout.extent_pt(fig, [note])
        height = note_top + note_extent[3] - note_extent[1]
        fig.set_size_inches(width / PT_PER_INCH, height / PT_PER_INCH)
        positions = (left[0], left[0] + side + middle)
        for ax, x in zip(axes, positions, strict=True):
            ax.set_position(layout.page_rect(fig, x, top, side, side))
        legend.set_bbox_to_anchor(
            layout.page_point(fig, width / 2, legend_top + legend_height / 2), transform=fig.transFigure
        )
        note.set_position(layout.page_point(fig, width / 2, note_top))
        return [height, side, top, *positions]

    layout.settle_layout(fig, place)
    for ax, letter in zip(axes, "ab", strict=True):
        left = ax.get_position().x0 * width - layout.decorations_pt(ax)[0]
        layout.panel_letter(fig, left, layout.title_baseline_pt(ax), letter)
    layout.save_artwork(fig, root / "entrapment_calibration.pdf")
    plt.close(fig)


@app.command("run")
def run(
    stage: Annotated[Stage, typer.Option()],
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = DEFAULT_CONFIG,
) -> None:
    """Execute one experiment stage inside its SLURM allocation."""
    configuration = _load_config(config)
    os.environ.update(_environment(configuration))
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("Run processing stages with submit or inside a SLURM allocation")
    resources = configuration["resources"][stage.value]
    if resources["cpus"] > len(os.sched_getaffinity(0)):
        raise ValueError("Stage CPUs exceed the allocation")
    root = Path(configuration["output_root"])
    configure_logging(root / f"{stage.value}.log")
    if stage == Stage.RENDER:
        render_calibration(root)
    else:
        {Stage.PREPARE: _prepare, Stage.SEARCH: _search, Stage.ANALYZE: _analyze}[stage](configuration)


@app.command("submit")
def submit(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = DEFAULT_CONFIG,
    after: Annotated[
        str | None, typer.Option(help="Wait for the control-recovery job before preparing the search.")
    ] = None,
) -> None:
    """Submit the dependent experiment stages through the configured login host."""
    configuration = _load_config(config)
    root = Path(configuration["output_root"])
    if any((root / name).exists() for name in ("submitted_jobs.json", "submitted_jobs.yaml", "inputs")):
        raise FileExistsError("This experiment was already submitted or prepared; use a fresh output directory")
    environment = _environment(configuration)
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    saved_config = root / "entrapment.yaml"
    OmegaConf.save(OmegaConf.create(configuration), saved_config)
    repository = find_root("pyproject.toml", start=Path(__file__).resolve().parent)
    jobs = {"recovery": after} if after is not None else {}
    for stage in Stage:
        resources = configuration["resources"][stage.value]
        command = [
            "uv",
            "run",
            "--no-sync",
            "python",
            "-m",
            "experiments.metaproteomics_explorations.entrapment",
            "run",
            "--stage",
            stage.value,
            "--config",
            str(saved_config),
        ]
        arguments = [
            "sbatch",
            "--parsable",
            "--nodes=1",
            "--ntasks=1",
            f"--cpus-per-task={resources['cpus']}",
            f"--mem={resources['memory_gb']}G",
            f"--time={resources['minutes']}",
            f"--partition={configuration['slurm']['partition']}",
            f"--qos={configuration['slurm']['qos']}",
            "--threads-per-core=2",
            f"--job-name=figure5-entrapment-{stage.value}",
            f"--chdir={repository}",
            f"--output={logs / '%j.log'}",
            "--export=ALL," + ",".join(f"{key}={value}" for key, value in environment.items()),
        ]
        if jobs:
            arguments.append(f"--dependency=afterok:{next(reversed(jobs.values()))}")
        arguments.extend(["--wrap", shlex.join(command)])
        remote = [
            "ssh",
            "-F",
            "/dev/null",
            "-o",
            "BatchMode=yes",
            configuration["slurm"]["login_host"],
            shlex.join(arguments),
        ]
        result = subprocess.run(  # noqa: S603 - configured login host and shell-quoted sbatch arguments
            remote,
            check=True,
            capture_output=True,
            text=True,
        )
        jobs[stage.value] = result.stdout.strip().split(";")[0]
        OmegaConf.save(OmegaConf.create(jobs), root / "submitted_jobs.yaml")
        typer.echo(f"{stage.value}={jobs[stage.value]}")
    write_json(root / "submitted_jobs.json", jobs)


if __name__ == "__main__":
    app()
