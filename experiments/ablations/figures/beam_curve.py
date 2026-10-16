"""Compare explicit beam budgets with paired backbone-bootstrap recall intervals."""

import csv
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import typer
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.path import Path as MarkerPath
from matplotlib.ticker import MaxNLocator, NullLocator, ScalarFormatter

from alphanovo.utils.figures.defaults import plot_settings
from experiments.ablations.figures.data import InferenceSelection, _completed_job, _selection_jobs, load_aligned_panel
from experiments.ablations.figures.regimes import SPECIES_COHORTS, TEST_REGIMES, validate_regimes
from experiments.ablations.figures.run import read_study
from experiments.ablations.figures.shared import panel_style
from experiments.ablations.figures.statistics import absolute_bootstrap
from experiments.ablations.run import validate_output_root

app = typer.Typer(no_args_is_help=True)


def read_spec(path: Path) -> dict:
    """Read explicit beam sources and reject ambiguous or duplicate budgets.

    Parameters
    ----------
    path : pathlib.Path
        JSON with an absolute study path, bootstrap settings, and sources.

    Returns
    -------
    dict
        Validated specification sorted by beams per decoder.
    """
    spec = json.loads(path.read_text())
    if not Path(spec["study"]).is_absolute():
        raise ValueError("Declare an absolute original-study path.")
    counts = [source["beams_per_decoder"] for source in spec["sources"]]
    if (
        len(counts) < 2
        or any(type(count) is not int or count < 1 for count in counts)
        or len(set(counts)) != len(counts)
    ):
        raise ValueError("Declare at least two unique positive integer beam budgets.")
    for source in spec["sources"]:
        for split in ("validation", "test"):
            if not Path(source[f"{split}_manifest"]).is_absolute():
                raise ValueError("Beam evaluation manifests must have absolute paths.")
        if not source["profile"]:
            raise ValueError("Select an explicit inference profile.")
    spec["sources"].sort(key=lambda source: source["beams_per_decoder"])
    return spec


def _scientific_settings(config: dict) -> dict:
    result = {key: deepcopy(config[key]) for key in ("model", "inference", "preprocessing", "augmentation", "loaders")}
    result["model"].pop("n_beams")
    for key in ("peak_path", "output_path", "decoder_directions"):
        result["inference"].pop(key)
    return result


def validate_sources(
    selections: dict[str, InferenceSelection], datasets: list[str], beams: dict[str, int], checkpoint: dict
) -> None:
    """Require the same checkpoint and scientific settings across both directions.

    Parameters
    ----------
    selections : dict
        Beam aliases mapped to explicitly selected completed evaluations.
    datasets : list of str
        Exact cohort dataset names.
    beams : dict
        Declared beam width for each alias.
    checkpoint : dict
        Original baseline checkpoint provenance from the frozen study.
    """
    settings = {}
    for alias, selection in selections.items():
        record, jobs = _selection_jobs(selection)
        if record["checkpoints"][selection.variant] != checkpoint:
            raise ValueError("Beam comparisons must use the original baseline checkpoint.")
        for dataset in datasets:
            config = _completed_job(record, jobs[dataset])
            directions = config["inference"]["decoder_directions"] or config["model"]["decoder_directions"]
            if sorted(directions) != ["c_to_n", "n_to_c"] or config["model"]["n_beams"] != beams[alias]:
                raise ValueError("Actual decoder directions or beam budget differ from the declared curve.")
            current = _scientific_settings(config)
            if dataset in settings and current != settings[dataset]:
                raise ValueError("Beam-width comparisons must keep all other scientific settings identical.")
            settings[dataset] = current


def analyze(spec_path: Path, output_root: Path) -> dict:
    """Compute and save absolute recall, paired draws, and exact source provenance.

    Parameters
    ----------
    spec_path : pathlib.Path
        Explicit source specification.
    output_root : pathlib.Path
        Fresh ignored output directory.

    Returns
    -------
    dict
        Interval rows and source metadata for validation and individual test species.
    """
    spec_digest = hashlib.sha256(spec_path.read_bytes()).hexdigest()
    spec = read_spec(spec_path)
    study_path = Path(spec["study"])
    study_digest = hashlib.sha256(study_path.read_bytes()).hexdigest()
    study = read_study(study_path)
    validate_regimes(study)
    if spec["bootstrap"] != study["bootstrap"]:
        raise ValueError("Retain the original study's bootstrap settings.")
    expected = {}
    for split in ("validation", "test"):
        manifest = json.loads(Path(study["models"]["baseline"][f"{split}_manifest"]).read_text())
        expected[split] = manifest["checkpoints"]["baseline"]
    if expected["validation"] != expected["test"]:
        raise ValueError("The original study must use one baseline checkpoint across cohorts.")
    rows, metadata, draws = [], [], {}
    cohorts = ([study["validation_dataset"]], *([dataset] for dataset in TEST_REGIMES))
    for index, ((name, _), datasets) in enumerate(zip(SPECIES_COHORTS, cohorts, strict=True)):
        split = "validation" if index == 0 else "test"
        selections = {
            f"beams_{source['beams_per_decoder']}": InferenceSelection(
                Path(source[f"{split}_manifest"]), "baseline", source["profile"]
            )
            for source in spec["sources"]
        }
        beams = {alias: source["beams_per_decoder"] for alias, source in zip(selections, spec["sources"], strict=True)}
        validate_sources(selections, datasets, beams, expected[split])
        panel = load_aligned_panel(selections, name=name, datasets=datasets, reference=next(iter(selections)))
        result = absolute_bootstrap(panel, **spec["bootstrap"])
        for row in result.rows:
            row.update(beams_per_decoder=beams[row["variant"]], total_beams=2 * beams[row["variant"]])
        rows.extend(result.rows)
        metadata.append({"panel": name, **result.metadata})
        draws[f"panel_{index}"] = result.replicates
    if (
        hashlib.sha256(spec_path.read_bytes()).hexdigest() != spec_digest
        or hashlib.sha256(study_path.read_bytes()).hexdigest() != study_digest
    ):
        raise ValueError("Scientific source specification changed during analysis.")
    report = {
        "spec": spec,
        "spec_sha256": spec_digest,
        "study_sha256": study_digest,
        "bootstrap": spec["bootstrap"],
        "rows": rows,
        "sources": metadata,
        "training_seed_uncertainty": "not_estimated_one_checkpoint",
    }
    _write_analysis(report, draws, output_root)
    return report


def _write_analysis(report: dict, draws: dict[str, np.ndarray], output_root: Path) -> None:
    output_root = validate_output_root(output_root)
    output_root.mkdir(parents=True, exist_ok=False)
    (output_root / "analysis.json").write_text(json.dumps(report, indent=2) + "\n")
    with (output_root / "intervals.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report["rows"][0]))
        writer.writeheader()
        writer.writerows(report["rows"])
    np.savez_compressed(output_root / "paired_replicates.npz", **draws)


def _compact_axes(fig: Figure) -> None:
    for _ in range(4):
        fig.canvas.draw()
        bounds = fig.get_tightbbox(fig.canvas.get_renderer())
        width, height = fig.get_size_inches()
        pad = 1 / 72
        positions = [ax.get_position() for ax in fig.axes]
        fig.subplots_adjust(
            left=min(position.x0 for position in positions) + (pad - bounds.x0) / width,
            right=max(position.x1 for position in positions) + (width - pad - bounds.x1) / width,
            bottom=min(position.y0 for position in positions) + (pad - bounds.y0) / height,
            top=max(position.y1 for position in positions) + (height - pad - bounds.y1) / height,
        )


def _species_rows(report: dict) -> dict[str, list[dict]]:
    rows = {
        panel: sorted(
            (row for row in report["rows"] if row["panel"] == panel), key=lambda row: row["beams_per_decoder"]
        )
        for panel, _ in SPECIES_COHORTS
    }
    budgets = [source["beams_per_decoder"] for source in report["spec"]["sources"]]
    for panel, values in rows.items():
        if [row["beams_per_decoder"] for row in values] != budgets:
            raise ValueError(f"Each species needs every declared beam budget: {panel}")
        if len({row["n_spectra"] for row in values}) != 1:
            raise ValueError(f"Each species needs the same spectrum population across widths: {panel}")
    return rows


def _draw_species(ax: Axes, panel: str, rows: list[dict]) -> Line2D:
    x = np.asarray([row["beams_per_decoder"] for row in rows])
    color, marker = panel_style.SPECIES_COLORS[panel], panel_style.SPECIES_MARKERS[panel]
    (line,) = ax.plot(x, [row["recall_percent"] for row in rows], marker=marker, color=color)
    line.set_gid(f"curve-{panel}")
    for row in rows:
        if row["status"] == "estimable":
            interval = ax.vlines(
                row["beams_per_decoder"],
                row["lower_percent"],
                row["upper_percent"],
                color=color,
                linewidth=plot_settings.linewidths["medium"],
            )
            interval.set_gid(f"ci-{panel}-{row['beams_per_decoder']}")
            ax.plot(
                [row["beams_per_decoder"]] * 2,
                [row["lower_percent"], row["upper_percent"]],
                linestyle="none",
                marker="_",
                color=color,
                markersize=np.sqrt(plot_settings.marker_sizes["small"]),
            )
    return line


def _break_axis(upper: Axes, lower: Axes, budgets: list[int]) -> None:
    upper.spines["bottom"].set_visible(False)
    upper.tick_params(axis="x", bottom=False, labelbottom=False)
    lower.spines["top"].set_visible(False)
    lower.set_ylim(0, 1)
    lower.set_yticks([0])
    lower.set_xlim(0, max(budgets) * 1.05)
    lower.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True, steps=[1, 2, 5, 10]))
    lower.xaxis.set_major_formatter(ScalarFormatter())
    lower.xaxis.set_minor_locator(NullLocator())
    lower.set_xlabel("Beams per decoder", fontsize=plot_settings.axes["label_size"])
    lower.tick_params(labelsize=plot_settings.axes["tick_size"])
    marker = MarkerPath([(-1, -0.5), (1, 0.5)])
    for ax, y in ((upper, 0), (lower, 1)):
        (line,) = ax.plot(
            [0],
            [y],
            transform=ax.transAxes,
            clip_on=False,
            linestyle="none",
            marker=marker,
            markersize=np.sqrt(plot_settings.marker_sizes["large"]),
            color="black",
            markeredgewidth=plot_settings.linewidths["medium"],
        )
        line.set_gid("axis-break")


def render(report: dict, output_root: Path) -> dict:
    """Render a full-width species breakdown with regimes and unchanged intervals.

    Parameters
    ----------
    report : dict
        Absolute estimates and intervals for validation and each test species.
    output_root : pathlib.Path
        Fresh figure destination.

    Returns
    -------
    dict
        Composite plot with measured export geometry.
    """
    rows = _species_rows(report)
    budgets = [source["beams_per_decoder"] for source in report["spec"]["sources"]]
    artifacts = {}
    with plt.rc_context():
        panel_style.apply_panel_style()
        width = plot_settings.preset_sizes["double"] / 25.4
        fig, axes = plt.subplots(
            2,
            len(SPECIES_COHORTS),
            sharey="row",
            sharex="col",
            figsize=(width, width / 3),
            gridspec_kw={"height_ratios": [1, 0.06]},
        )
        try:
            regimes = ["nontryptic", *TEST_REGIMES.values()]
            for index, (ax, (panel, species), regime) in enumerate(zip(axes[0], SPECIES_COHORTS, regimes, strict=True)):
                _draw_species(ax, panel, rows[panel])
                ax.xaxis.set_major_formatter(ScalarFormatter())
                ax.xaxis.set_minor_locator(NullLocator())
                split = "Validation" if index == 0 else "Test"
                title = f"{species}\n{split} · {regime}\nn = {rows[panel][0]['n_spectra']:,}"
                ax.set_title(title, fontsize=plot_settings.axes["title_size"])
                _break_axis(ax, axes[1, index], budgets)
                ax.tick_params(labelsize=plot_settings.axes["tick_size"])
            axes[0, 0].set_ylabel("Peptide recall (% of spectra)", fontsize=plot_settings.axes["label_size"])
            fig.tight_layout(pad=plot_settings.linewidths["large"], w_pad=plot_settings.linewidths["large"])
            fig.canvas.draw()
            break_height = axes[0, 0].lines[-1].get_window_extent(fig.canvas.get_renderer()).height
            mean_height = np.mean([ax.get_window_extent().height for ax in fig.axes])
            fig.subplots_adjust(hspace=break_height / mean_height)
            _compact_axes(fig)
            artifacts["composite"] = panel_style.save_tile(fig, output_root, "beam_curves")
        finally:
            plt.close(fig)
    (output_root / "layout.json").write_text(json.dumps(artifacts, indent=2) + "\n")
    return artifacts


@app.command()
def refresh(
    spec: Annotated[Path, typer.Option(exists=True, dir_okay=False)], output_root: Annotated[Path, typer.Option()]
) -> None:
    """Compute the specified beam curve and export manuscript panels.

    Parameters
    ----------
    spec : pathlib.Path
        Explicit checkpoint and source selection.
    output_root : pathlib.Path
        Fresh output directory.
    """
    spec, output_root = Path(spec), Path(output_root)
    report = analyze(spec, output_root)
    render(report, output_root / "figures")


if __name__ == "__main__":
    app()
