"""Compare explicit beam budgets with paired backbone-bootstrap recall intervals."""

import csv
import json
from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.path import Path as MarkerPath
from matplotlib.ticker import MaxNLocator, NullLocator, ScalarFormatter

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.panels import apply_panel_style, save_tile
from experiments.ablations.figures.inference_results import (
    InferenceSelection,
    _selection_jobs,
    load_aligned_panel,
)
from experiments.ablations.figures.intervals import _rows
from experiments.ablations.figures.peptide_recall import absolute_bootstrap
from experiments.ablations.figures.regimes import SPECIES_COHORTS, TEST_REGIMES, validate_regimes
from experiments.ablations.figures.shared import panel_style
from experiments.ablations.figures.study_inputs import read_study
from experiments.ablations.inference.validation import validate_output_root
from experiments.ablations.prediction_inputs import load_inference_config
from experiments.ablations.species import SPECIES


def read_spec(path: Path) -> dict:
    """Read explicit beam sources and reject ambiguous or duplicate budgets.

    Parameters
    ----------
    path : pathlib.Path
        JSON with an absolute study path and beam-budget sources.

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


def select_sources(sources: list[dict], split: str) -> tuple[dict[str, InferenceSelection], dict[str, int]]:
    """Construct each beam selection alongside its declared budget.

    Parameters
    ----------
    sources : list of dict
        Declared beam widths, profiles and split manifests.
    split : str
        Validation or test split.

    Returns
    -------
    tuple of dict
        Selections and beam widths indexed by the same budget aliases.
    """
    selections, beams = {}, {}
    for source in sources:
        width = source["beams_per_decoder"]
        alias = f"beams_{width}"
        selections[alias] = InferenceSelection(Path(source[f"{split}_manifest"]), "baseline", source["profile"])
        beams[alias] = width
    return selections, beams


def validate_sources(configs: dict[str, dict[str, dict]], beams: dict[str, int], checkpoint: str) -> None:
    """Require matched checkpoint and settings except the declared beam width.

    Parameters
    ----------
    configs : dict
        Loaded configurations indexed by beam alias and dataset.
    beams : dict
        Declared beam width for each alias.
    checkpoint : str
        Selected baseline checkpoint path shared across the beam budgets.
    """
    settings = {}
    for alias, datasets in configs.items():
        for dataset, config in datasets.items():
            if config["inference"]["model"]["checkpoint"] != checkpoint:
                raise ValueError("Beam comparisons must select the same baseline checkpoint path.")
            directions = config["inference"]["decoder_directions"]
            if directions != "both" or config["model"]["n_beams"] != beams[alias]:
                raise ValueError("Actual decoder directions or beam budget differ from the declared curve.")
            current = _scientific_settings(config)
            if dataset in settings and current != settings[dataset]:
                raise ValueError("Beam-width comparisons must keep all other scientific settings identical.")
            settings[dataset] = current


def analyze(spec_path: Path, output_root: Path) -> dict:
    """Compute and save absolute recall, paired draws and scientific settings.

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
    spec = read_spec(spec_path)
    study_path = Path(spec["study"])
    study = read_study(study_path)
    validate_regimes(study)
    checkpoints = set()
    for split, datasets in (("validation", [study["validation_dataset"]]), ("test", list(TEST_REGIMES))):
        selection = InferenceSelection(Path(study["models"]["baseline"][f"{split}_manifest"]), "baseline")
        _record, jobs = _selection_jobs(selection)
        checkpoints.update(
            load_inference_config(jobs[dataset])["inference"]["model"]["checkpoint"] for dataset in datasets
        )
    if len(checkpoints) != 1:
        raise ValueError("The selected study must use one baseline checkpoint path across cohorts.")
    checkpoint = next(iter(checkpoints))
    rows, metadata, draws = [], [], {}
    for index, species in enumerate(SPECIES):
        name, datasets = species.cohort, [species.name]
        selections, beams = select_sources(spec["sources"], species.split)
        configs = {}
        for alias, selection in selections.items():
            _record, jobs = _selection_jobs(selection)
            configs[alias] = {dataset: load_inference_config(jobs[dataset]) for dataset in datasets}
        validate_sources(configs, beams, checkpoint)
        panel = load_aligned_panel(
            selections, name=name, datasets=datasets, reference=next(iter(selections)), configs=configs
        )
        result = absolute_bootstrap(panel, **study["bootstrap"])
        for row in result.rows:
            row.update(beams_per_decoder=beams[row["variant"]], total_beams=2 * beams[row["variant"]])
        rows.extend(result.rows)
        metadata.append({"panel": name, **result.metadata})
        draws[f"panel_{index}"] = result.replicates
    report = {
        "spec": spec,
        "bootstrap": study["bootstrap"],
        "rows": rows,
        "sources": metadata,
        "training_seed_uncertainty": "not_estimated_one_checkpoint",
    }
    _write_analysis(report, draws, output_root)
    return report


def _write_analysis(report: dict, draws: dict[str, np.ndarray], output_root: Path) -> None:
    output_root = validate_output_root(output_root, [])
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
        parsed = _rows([{**row, "label": f"{row['beams_per_decoder']} beams per decoder"} for row in values])
        if len({(row.n_spectra, row.n_groups) for row in parsed}) != 1:
            raise ValueError(f"Each species needs the same spectrum and backbone population across widths: {panel}")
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


def render_beam_curve(report: dict, output_root: Path) -> dict:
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
        apply_panel_style()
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
            for index, (ax, species) in enumerate(zip(axes[0], SPECIES, strict=True)):
                panel = species.cohort
                _draw_species(ax, panel, rows[panel])
                ax.xaxis.set_major_formatter(ScalarFormatter())
                ax.xaxis.set_minor_locator(NullLocator())
                title = (
                    f"{species.display_name}\n{species.split.title()} · {species.regime}"
                    f"\nn = {rows[panel][0]['n_spectra']:,}"
                )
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
            artifacts["composite"] = save_tile(fig, output_root, "beam_curves")
        finally:
            plt.close(fig)
    (output_root / "layout.json").write_text(json.dumps(artifacts, indent=2) + "\n")
    return artifacts
