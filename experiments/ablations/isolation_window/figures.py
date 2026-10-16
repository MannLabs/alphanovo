"""Canonical plotting commands for the isolation-window comparison."""

import typer

from experiments.ablations.isolation_window import (
    application_plot,
    availability_plot,
    effect_plot,
    mass_offset_connected,
    mass_offset_plot,
    mass_offset_zoom,
    plot,
    reference_histograms,
    reproduce,
)

app = typer.Typer(no_args_is_help=True)
app.command("reference-histograms")(reference_histograms.run)
app.command("precision-recall")(plot.precision_recall)
app.command("offsets")(plot.offsets)
app.command("paired-effects")(effect_plot.render)
app.command("application-effects")(application_plot.render)
app.command("mass-offsets")(mass_offset_plot.render)
app.command("mass-offset-zoom")(mass_offset_zoom.render)
app.command("mass-offset-connected")(mass_offset_connected.render)
app.command("availability")(availability_plot.render)
app.command("reproduce")(reproduce.render)


if __name__ == "__main__":
    app()
