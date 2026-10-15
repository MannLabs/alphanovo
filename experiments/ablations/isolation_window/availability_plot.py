"""Display direct raw-monoisotopic availability with complete source denominators."""

import hashlib
import json
from pathlib import Path
from typing import Annotated

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from loguru import logger
from matplotlib.patches import Patch

from alphanovo.utils.figures.defaults import plot_settings
from experiments.ablations.figures.shared import panel_style
from experiments.ablations.isolation_window.application_plot import _legend
from experiments.ablations.isolation_window.plot import COHORTS, _configure_render_logging, _fit_panel

app = typer.Typer(no_args_is_help=True)


def _identity(path: Path) -> dict:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path.resolve()), "sha256": digest}


def _validate_values(frame: pd.DataFrame) -> None:
    valid = frame.raw_monoisotopic_mz_valid
    if not pd.api.types.is_bool_dtype(valid.dtype) or valid.isna().any():
        raise ValueError("Every source row must have an explicit validity flag.")
    if frame.duplicated(["dataset", "spec_idx"]).any():
        raise ValueError("A source row occurs more than once.")
    if not np.array_equal(valid, np.isfinite(frame.raw_monoisotopic_mz) & (frame.raw_monoisotopic_mz > 0)):
        raise ValueError("Validity flags disagree with direct raw values.")
    if frame.loc[~valid, "raw_monoisotopic_mz"].notna().any():
        raise ValueError("Unavailable direct masses must remain undefined.")


def audited_counts(audit_path: Path) -> tuple[pd.DataFrame, dict]:
    """Validate direct mass availability against every retained source row.

    Parameters
    ----------
    audit_path : pathlib.Path
        Completed direct-trailer audit with a digest-pinned offsets CSV.

    Returns
    -------
    tuple[pandas.DataFrame, dict]
        Per-species counts and the source identities. Undefined direct masses
        retain their original source rows and never become valid observations.
    """
    audit = json.loads(audit_path.read_text())
    if audit["status"] != "verified":
        raise ValueError("Direct acquisition audit must be complete.")
    source = Path(audit["offsets"]["path"])
    source_identity = _identity(source)
    if source_identity["sha256"] != audit["offsets"]["sha256"]:
        raise ValueError("Direct audit measurements changed.")
    columns = ["dataset", "spec_idx", "raw_monoisotopic_mz", "raw_monoisotopic_mz_valid"]
    frame = pd.read_csv(source, usecols=columns, float_precision="round_trip")
    _validate_values(frame)
    if set(frame.dataset) != set(COHORTS) or len(frame) != audit["rows"]:
        raise ValueError("The complete audited source population is required.")
    rows = []
    for species in COHORTS:
        selected = frame.loc[frame.dataset == species]
        count = int(selected.raw_monoisotopic_mz_valid.sum())
        if (len(selected), count) != (audit["species"][species]["rows"], audit["species"][species]["valid_rows"]):
            raise ValueError(f"Source counts disagree with the direct audit: {species}")
        rows.append(
            {"dataset": species, "n_spectra": len(selected), "valid": count, "unavailable": len(selected) - count}
        )
    counts = pd.DataFrame(rows)
    if counts.valid.sum() != audit["valid_rows"] or counts.unavailable.sum() != audit["undefined_rows"]:
        raise ValueError("Pooled counts disagree with the direct audit.")
    return counts, {"direct_audit": _identity(audit_path), "offsets": source_identity}


def _segment_style(state: str) -> dict:
    return {
        "facecolor": panel_style.GT_COLOR if state == "valid" else plot_settings.na_color,
        "edgecolor": panel_style.REFERENCE_COLOR,
        "linewidth": plot_settings.linewidths["small"],
    }


def draw_counts(counts: pd.DataFrame) -> tuple:
    """Draw both segment counts, including zero-width unavailable segments.

    Parameters
    ----------
    counts : pandas.DataFrame
        Species, full source denominator and valid/unavailable integer counts.

    Returns
    -------
    tuple
        Figure and axes. Bar widths are exact fractions; zero counts are
        annotated at the boundary without fabricating visible segment width.
    """
    if (counts[["valid", "unavailable"]] < 0).any().any() or not (counts.n_spectra > 0).all():
        raise ValueError("Counts must be nonnegative with positive full denominators.")
    if not (counts.valid + counts.unavailable).eq(counts.n_spectra).all():
        raise ValueError("Availability counts must partition every source spectrum.")
    fig, ax = plt.subplots(figsize=(plot_settings.preset_sizes["single"] / 25.4, 2))
    for y, row in enumerate(counts.itertuples(index=False)):
        left = 0.0
        for state in ("valid", "unavailable"):
            count = row.valid if state == "valid" else row.unavailable
            width = 100 * count / row.n_spectra
            rectangle = ax.barh(y, width, left=left, height=0.6, **_segment_style(state))[0]
            rectangle.set_gid(f"availability-{row.dataset}-{state}")
            if count:
                text = ax.text(
                    left + width / 2,
                    y,
                    f"{count:,}",
                    va="center",
                    ha="center",
                    color="white" if state == "valid" else panel_style.REFERENCE_COLOR,
                    fontsize=plot_settings.font_sizes["medium"],
                )
            else:
                text = ax.annotate(
                    "0",
                    (left, y),
                    xytext=(plot_settings.font_sizes["small"] / 2, 0),
                    textcoords="offset points",
                    va="center",
                    ha="left",
                    annotation_clip=False,
                    fontsize=plot_settings.font_sizes["medium"],
                )
            text.set_gid(f"count-{row.dataset}-{state}")
            left += width
    labels = [f"{COHORTS[row.dataset][0]}\nn = {row.n_spectra:,} spectra" for row in counts.itertuples(index=False)]
    ax.set_yticks(range(len(counts)), labels)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(counts) - 0.5, -0.5)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.set_xlabel("Fraction of all source spectra (%)", fontsize=plot_settings.axes["label_size"])
    _fit_panel(fig, ax, ("Direct raw monoisotopic availability", "Original trailer values; no centre substitution"))
    return fig, ax


@app.command()
def render(
    audit: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output_root: Annotated[Path, typer.Option()],
) -> None:
    """Render audited availability and a separate legend into a fresh directory."""
    if output_root.exists():
        raise FileExistsError("The entire availability output directory must be fresh.")
    counts, sources = audited_counts(audit)
    output_root.mkdir(parents=True, exist_ok=False)
    _configure_render_logging(output_root, "render.log")
    with mpl.rc_context():
        panel_style.apply_panel_style()
        fig, _ = draw_counts(counts)
        try:
            panel = panel_style.save_tile(fig, output_root, "raw_monoisotopic_availability")
        finally:
            plt.close(fig)
        handles = [
            Patch(label=label, **_segment_style(state))
            for state, label in (
                ("valid", "Valid direct trailer m/z"),
                ("unavailable", "Unavailable: missing / invalid"),
            )
        ]
        legend = _legend(handles, output_root, "availability_legend")
    counts.to_csv(output_root / "availability_counts.csv", index=False, mode="x")
    report = {
        **sources,
        "producer": _identity(Path(__file__)),
        "rows": int(counts.n_spectra.sum()),
        "valid_rows": int(counts.valid.sum()),
        "unavailable_rows": int(counts.unavailable.sum()),
        "denominator": "All original source rows within each species, including repeated acquisitions",
        "validity": "Existing audited direct-trailer validity; no additional threshold or selection",
        "panel": panel,
        "legend": legend,
    }
    with (output_root / "availability_layout.json").open("x") as stream:
        json.dump(report, stream, indent=2)
    logger.info("Rendered availability for all {} source spectra: {}", report["rows"], output_root)


if __name__ == "__main__":
    app()
