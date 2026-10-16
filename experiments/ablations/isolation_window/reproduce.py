"""Rerender completed figures using relocated bundle files and unchanged receipts."""

import json
from pathlib import Path
from typing import Annotated

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import typer
from loguru import logger
from matplotlib.patches import Patch

from experiments.ablations.figures.shared import panel_style
from experiments.ablations.isolation_window import (
    application_plot,
    availability_plot,
    effect_plot,
    mass_offset_connected,
    mass_offset_plot,
    mass_offset_zoom,
    plot,
)
from experiments.ablations.isolation_window.application_plot import _legend
from experiments.ablations.isolation_window.mass_offset_zoom import _identity

app = typer.Typer(no_args_is_help=True)
LABELLED_TABLES = ("curves.csv", "operating_points.csv", "differences.csv", "paired_spectra.csv")
APPLICATION_TABLES = ("application_emission_summary.csv", "application_prediction_changes.csv")
FIGURE_FAMILIES = (
    "precision_recall",
    "mass_offsets",
    "mass_offset_zoom",
    "mass_offset_connected",
    "paired_effects",
    "raw_monoisotopic_availability",
)


def _verified(path: Path, expected: str) -> dict:
    identity = _identity(path)
    if identity["sha256"] != expected:
        raise ValueError(f"Bundled file differs from its original digest: {path}")
    return identity


def _sources(bundle: Path, mass_csv: Path | None, direct_csv: Path | None) -> dict[str, dict]:
    labelled = bundle / "data/labelled_analysis"
    mass = bundle / "data/mass_offsets"
    direct = bundle / "data/direct_monoisotopic_audit"
    acquisition = bundle / "audits/acquisition"
    pairing = json.loads((labelled / "pairing_audit.json").read_text())
    mass_audit = json.loads((mass / "audit.json").read_text())
    direct_audit = json.loads((direct / "audit.json").read_text())
    mass_receipt = json.loads((mass / "figure_source.json").read_text())
    sources = {
        "pairing_audit": _verified(labelled / "pairing_audit.json", mass_audit["pairing_audit"]["sha256"]),
        "mass_audit": _identity(mass / "audit.json"),
        "mass_figure_source": _identity(mass / "figure_source.json"),
        "direct_audit": _verified(direct / "audit.json", mass_audit["direct_raw_audit"]["sha256"]),
        "acquisition_audit": _verified(acquisition / "audit.json", pairing["acquisition_audit"]["sha256"]),
        "acquisition_offsets": _verified(acquisition / "offsets.csv", direct_audit["source_offsets"]["sha256"]),
        "mass_offsets": _verified(
            mass / "per_spectrum_offsets.csv" if mass_csv is None else mass_csv, mass_receipt["sha256"]
        ),
        "direct_offsets": _verified(
            direct / "offsets.csv" if direct_csv is None else direct_csv, direct_audit["offsets"]["sha256"]
        ),
    }
    for audit in (mass_audit["acquisition_audit"], direct_audit["source_acquisition_audit"]):
        if audit["sha256"] != sources["acquisition_audit"]["sha256"]:
            raise ValueError("Bundled analyses refer to different acquisition audits.")
    sources.update({name: _verified(labelled / name, pairing["artifacts"][name]) for name in LABELLED_TABLES})
    return sources


def _availability_counts(audit: dict, local_csv: Path) -> pd.DataFrame:
    if audit["status"] != "verified":
        raise ValueError("Direct acquisition audit must be complete.")
    columns = ["dataset", "spec_idx", "raw_monoisotopic_mz", "raw_monoisotopic_mz_valid"]
    frame = pd.read_csv(local_csv, usecols=columns, float_precision="round_trip")
    availability_plot._validate_values(frame)
    if set(frame.dataset) != set(plot.COHORTS) or len(frame) != audit["rows"]:
        raise ValueError("The complete audited source population is required.")
    rows = []
    for species in plot.COHORTS:
        selected = frame.loc[frame.dataset == species]
        valid = int(selected.raw_monoisotopic_mz_valid.sum())
        if (len(selected), valid) != (audit["species"][species]["rows"], audit["species"][species]["valid_rows"]):
            raise ValueError(f"Relocated source counts disagree with the direct audit: {species}")
        rows.append(
            {"dataset": species, "n_spectra": len(selected), "valid": valid, "unavailable": len(selected) - valid}
        )
    counts = pd.DataFrame(rows)
    if counts.valid.sum() != audit["valid_rows"] or counts.unavailable.sum() != audit["undefined_rows"]:
        raise ValueError("Pooled counts disagree with the direct audit.")
    return counts


def _application_sources(bundle: Path) -> dict[str, dict]:
    root = bundle / "data/applications"
    if not root.exists():
        return {}
    receipt = json.loads((root / "figure_source.json").read_text())
    return {"application_figure_source": _identity(root / "figure_source.json")} | {
        name: _verified(root / name, receipt[name]["sha256"]) for name in APPLICATION_TABLES
    }


def _render_availability(counts: pd.DataFrame, output: Path, sources: dict) -> None:
    output.mkdir(parents=True, exist_ok=False)
    with mpl.rc_context():
        panel_style.apply_panel_style()
        fig, _ = availability_plot.draw_counts(counts)
        try:
            panel = panel_style.save_tile(fig, output, "raw_monoisotopic_availability")
        finally:
            plt.close(fig)
        handles = [
            Patch(label=label, **availability_plot._segment_style(state))
            for state, label in (
                ("valid", "Valid direct trailer m/z"),
                ("unavailable", "Unavailable: missing / invalid"),
            )
        ]
        legend = _legend(handles, output, "availability_legend")
    counts.to_csv(output / "availability_counts.csv", index=False, mode="x")
    report = {
        "direct_audit": sources["direct_audit"],
        "offsets": sources["direct_offsets"],
        "rows": int(counts.n_spectra.sum()),
        "valid_rows": int(counts.valid.sum()),
        "unavailable_rows": int(counts.unavailable.sum()),
        "denominator": "All original source rows within each species, including repeated acquisitions",
        "validity": "Existing audited direct-trailer validity; no additional threshold or selection",
        "panel": panel,
        "legend": legend,
    }
    with (output / "availability_layout.json").open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


def _figure_outputs(output: Path, names: tuple[str, ...]) -> dict:
    families = {}
    for name in names:
        directory = output / name
        formats = {extension: sorted(directory.glob(f"*.{extension}")) for extension in panel_style.EXPORT_FORMATS}
        stems = [{path.stem for path in paths} for paths in formats.values()]
        if not stems[0] or any(current != stems[0] for current in stems[1:]):
            raise ValueError(f"Incomplete regenerated figure formats: {name}")
        families[name] = {
            "directory": str(directory.resolve()),
            "counts": {extension: len(paths) for extension, paths in formats.items()},
            "files": [_identity(path) for paths in formats.values() for path in paths],
        }
    return families


def render_bundle(bundle: Path, output: Path, *, mass_csv: Path | None = None, direct_csv: Path | None = None) -> dict:
    """Verify relocated inputs and rerender all completed labelled figure families.

    Parameters
    ----------
    bundle : pathlib.Path
        Root containing data/labelled_analysis, data/mass_offsets,
        data/direct_monoisotopic_audit and audits/acquisition.
    output : pathlib.Path
        Entirely new directory for all reproduced figures and a verification receipt.
    mass_csv, direct_csv : pathlib.Path, optional
        Explicit local CSV locations replacing their standard bundled locations.
        Their bytes must match the unchanged original receipts exactly.

    Returns
    -------
    dict
        Verified local input identities and the six reproduced figure directories.
    """
    if output.exists():
        raise FileExistsError("The entire reproduction output directory must be fresh.")
    sources = _sources(bundle, mass_csv, direct_csv)
    application_sources = _application_sources(bundle)
    sources.update(application_sources)
    audit = json.loads(Path(sources["direct_audit"]["path"]).read_text())
    counts = _availability_counts(audit, Path(sources["direct_offsets"]["path"]))
    plot._configure_render_logging(output, "reproduce.log")
    labelled = bundle / "data/labelled_analysis"
    mass_source = Path(sources["mass_offsets"]["path"])
    full = output / "mass_offsets"
    plot.precision_recall(labelled, output / "precision_recall")
    mass_offset_plot.render(mass_source, full)
    mass_offset_zoom.render(mass_source, output / "mass_offset_zoom", full)
    mass_offset_connected.render(mass_source, output / "mass_offset_connected", full)
    effect_plot.render(labelled, output / "paired_effects")
    _render_availability(counts, output / "raw_monoisotopic_availability", sources)
    if application_sources:
        application_plot.render(bundle / "data/applications", output / "applications")
    for identity in sources.values():
        _verified(Path(identity["path"]), identity["sha256"])
    names = (*FIGURE_FAMILIES, "applications") if application_sources else FIGURE_FAMILIES
    families = _figure_outputs(output, names)
    report = {
        "bundle": str(bundle.resolve()),
        "sources": sources,
        "producer": _identity(Path(__file__)),
        "original_receipts_modified": False,
        "measurements_recomputed": False,
        "input_identity_checks": "passed before and after rendering",
        "applications": "rendered" if application_sources else "not_in_bundle",
        "figure_directories": [family["directory"] for family in families.values()],
        "families": families,
        "n_figures": sum(family["counts"]["png"] for family in families.values()),
    }
    with (output / "reproduction.json").open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    logger.info("Reproduced {} completed figure families from verified bundled inputs: {}", len(families), output)
    return report


@app.command()
def render(
    bundle_root: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    output_root: Annotated[Path, typer.Option()],
    mass_offsets_csv: Annotated[
        Path | None, typer.Option(help="Explicit local mass CSV; must match figure_source.json SHA-256.")
    ] = None,
    direct_offsets_csv: Annotated[
        Path | None, typer.Option(help="Explicit local direct-trailer CSV; must match the original audit SHA-256.")
    ] = None,
) -> None:
    """Rerender completed PR, mass, zoom, connected, effect and availability panels."""
    render_bundle(bundle_root, output_root, mass_csv=mass_offsets_csv, direct_csv=direct_offsets_csv)


if __name__ == "__main__":
    app()
