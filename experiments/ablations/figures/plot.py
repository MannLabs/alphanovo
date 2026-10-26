"""Produce the canonical ablation figures and their PDF and PNG exports."""

import json
from pathlib import Path
from typing import Annotated

import typer
from loguru import logger
from omegaconf import OmegaConf

from alphanovo.utils.logging import configure_logging
from experiments.ablations.figures import beam_curve, peptide_recall
from experiments.ablations.figures.forest import render_forest, species_groups
from experiments.ablations.figures.regimes import SPECIES_COHORTS
from experiments.ablations.inference.validation import validate_output_root

app = typer.Typer(no_args_is_help=True)


def render_analysis(path: Path, output_root: Path, plot_config: Path | None = None) -> dict:
    """Render the figure described by a completed analysis artifact.

    Parameters
    ----------
    path : pathlib.Path
        Absolute-recall or beam-curve analysis JSON.
    output_root : pathlib.Path
        Fresh destination for the canonical figure and its metadata.
    plot_config : pathlib.Path, optional
        Recall plot YAML containing only cohort-specific ``x_ranges``.

    Returns
    -------
    dict
        Artifact paths and measured layout information.
    """
    report = json.loads(path.read_text())
    output_root = validate_output_root(output_root, [])
    if output_root.exists():
        raise FileExistsError(f"Use a fresh output directory: {output_root}.")
    if "spec" in report:
        if plot_config is not None:
            raise ValueError("--plot-config applies to recall analyses only.")
        return beam_curve.render_beam_curve(report, output_root)
    if report["measure"] != peptide_recall.MEASURE:
        raise ValueError("Ablation figures require absolute peptide recall.")
    x_ranges = None
    if plot_config is not None:
        config = OmegaConf.to_container(OmegaConf.load(plot_config), resolve=True)
        if not isinstance(config, dict) or set(config) != {"x_ranges"}:
            raise ValueError("Recall plot configuration must contain only x_ranges.")
        x_ranges = config["x_ranges"]
        if not isinstance(x_ranges, dict):
            raise ValueError("x_ranges must map every displayed cohort to its visible ranges.")
    return render_forest(
        report,
        output_root,
        cohorts=SPECIES_COHORTS,
        column_groups=species_groups(),
        x_ranges=x_ranges,
    )


@app.command()
def render(
    analysis: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output_root: Annotated[Path, typer.Option()],
    plot_config: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
) -> None:
    """Render an existing analysis as the canonical PDF and PNG figure.

    Parameters
    ----------
    analysis : pathlib.Path
        Existing analysis JSON; estimates and intervals are used as supplied.
    output_root : pathlib.Path
        Fresh figure destination.
    plot_config : pathlib.Path, optional
        Recall plot YAML containing only cohort-specific ``x_ranges``.
    """
    analysis, output_root = Path(analysis), validate_output_root(Path(output_root), [])
    configure_logging(output_root.parent / f"{output_root.name}-render.log")
    render_analysis(analysis, output_root, plot_config)
    logger.info("Rendered ablation figure to {}", output_root)


@app.command("recall")
def refresh_recall(
    study: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output_root: Annotated[Path, typer.Option()],
    plot_config: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
) -> None:
    """Compute absolute recall and render the absolute species figure.

    Parameters
    ----------
    study : pathlib.Path
        Explicit checkpoint, dataset and bootstrap specification.
    output_root : pathlib.Path
        Fresh root for statistics and the figure.
    plot_config : pathlib.Path, optional
        Recall plot YAML containing only cohort-specific ``x_ranges``.
    """
    study, output_root = Path(study), validate_output_root(Path(output_root), [])
    peptide_recall.analyze_peptide_recall(study, output_root)
    render_analysis(output_root / "statistics" / "analysis.json", output_root / "figures", plot_config)
    logger.info("Rendered absolute ablation recall to {}", output_root)


@app.command("beam")
def refresh_beam(
    spec: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output_root: Annotated[Path, typer.Option()],
) -> None:
    """Compute the declared beam curve and render its species figure.

    Parameters
    ----------
    spec : pathlib.Path
        Explicit beam budgets, checkpoint and source manifests.
    output_root : pathlib.Path
        Fresh root for statistics and the figure.
    """
    spec, output_root = Path(spec), validate_output_root(Path(output_root), [])
    beam_curve.analyze(spec, output_root)
    render_analysis(output_root / "analysis.json", output_root / "figures")
    logger.info("Rendered beam curves to {}", output_root)


if __name__ == "__main__":
    app()
