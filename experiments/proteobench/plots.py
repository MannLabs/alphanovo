"""Plot the native AlphaNovo results against every downloaded public submission."""

import hashlib
import json
import re
from pathlib import Path
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from matplotlib.legend import Legend
from matplotlib.lines import Line2D

from alphanovo.utils.figures.defaults import plot_settings
from experiments.proteobench import panel_style
from experiments.proteobench.panel_style import MODEL_DISPLAY, MODEL_ORDER, model_color

_SOFTWARE_KEYS = {
    "Casanovo": "casanovo",
    "ContraNovo": "contranovo",
    "AdaNovo": "adanovo",
    "Pi-PrimeNovo": "primenovo",
    "Pi-HelixNovo": "helixnovo",
    "PepNet": "pepnet",
    "DeepNovo": "deepnovo",
}


def _public_records(directory: Path) -> list[tuple[Path, dict]]:
    assert directory.is_dir()
    paths = sorted(path for path in directory.glob("*.json") if re.fullmatch(r"[a-f0-9]{40}\.json", path.name))
    assert 0 < len(paths) < 10000
    return [(path, json.loads(path.read_text())) for path in paths]


def _denovo(root: Path) -> list[dict]:
    records = _public_records(root / "references/comparison_dda")
    assert len(records) == 7
    rows = []
    for path, point in records:
        version = "" if pd.isna(point["software_version"]) else str(point["software_version"]).strip()
        rows.append(
            {
                "id": point["id"],
                "key": _SOFTWARE_KEYS[point["software_name"]],
                "version": version,
                "source": str(path),
                **point["results"]["peptide"]["mass"],
            }
        )
    ours = json.loads((root / "results/dda_pyro_normalized/metrics.json").read_text())
    assert ours["spectra"] == 779879
    rows.append(
        {
            "id": "AlphaNovo normalized",
            "key": "alphanovo",
            "version": "epoch08 / beam 10",
            "source": str(root / "results/dda_pyro_normalized/metrics.json"),
            **ours["peptide"]["mass"],
        }
    )
    return rows


def _curve(ax: plt.Axes, metrics: dict, key: str, *, original: bool = False) -> None:
    coverage = np.asarray(metrics["curve"]["coverage"])
    precision = np.asarray(metrics["curve"]["precision"])
    assert coverage.shape == precision.shape
    assert np.all(np.diff(coverage) >= 0)
    assert np.isfinite(precision).all()
    ax.plot(
        100 * coverage,
        100 * precision,
        color=model_color(key),
        linewidth=plot_settings.linewidths["large"],
        linestyle="--" if original else "-",
        alpha=0.6 if original else 1,
        zorder=4 if key == "alphanovo" else 2,
    )


def _precision_coverage(root: Path, output: Path, rows: list[dict]) -> None:
    assert len(rows) == 8
    width = plot_settings.preset_sizes["single"] / 25.4
    fig, ax = plt.subplots(figsize=(width, plot_settings.preset_sizes["0.4"] / 25.4))
    for key in MODEL_ORDER:
        for row in rows:
            if row["key"] == key:
                _curve(ax, row, key)
    original = json.loads((root / "results/dda/metrics.json").read_text())
    _curve(ax, original["peptide"]["mass"], "alphanovo", original=True)
    ax.set(
        xlim=(0, 100),
        ylim=(0, 101),
        xlabel="Coverage (% of 779,879 benchmark spectra)",
        ylabel="Peptide precision (% of called spectra)",
        title="De novo DDA HCD · native peptide mass metric",
    )
    ax.grid(alpha=0.25)
    fig.tight_layout(pad=0.3)
    panel_style.save_tile(fig, output / "denovo_precision_coverage")
    plt.close(fig)


def _recall(output: Path, rows: list[dict]) -> None:
    assert len(rows) == 8
    ordered = sorted(rows, key=lambda row: row["recall"], reverse=True)
    width = plot_settings.preset_sizes["single"] / 25.4
    fig, ax = plt.subplots(figsize=(width, plot_settings.preset_sizes["0.4"] / 25.4))
    values = [100 * row["recall"] for row in ordered]
    ax.barh(range(len(ordered)), values, color=[model_color(row["key"]) for row in ordered], height=0.7)
    labels = [f"{MODEL_DISPLAY[row['key']]} {row['version']}".strip() for row in ordered]
    labels[0] = "AlphaNovo epoch08"
    ax.set_yticks(range(len(ordered)), labels)
    ax.invert_yaxis()
    for index, value in enumerate(values):
        ax.text(value + 0.8, index, f"{value:.2f}%", va="center", fontsize=plot_settings.font_sizes["medium"])
    ax.set(
        xlim=(0, 88),
        xlabel="Peptide recall (% of 779,879 benchmark spectra)",
        title="De novo DDA HCD · native peptide mass metric",
    )
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout(pad=0.3)
    panel_style.save_tile(fig, output / "denovo_recall")
    plt.close(fig)


def _legend(output: Path, name: str, entries: list[tuple[Line2D, str]]) -> None:
    assert 0 < len(entries) < 30
    assert all(label for _, label in entries)
    fig = plt.figure(
        figsize=(plot_settings.preset_sizes["one_and_half"] / 25.4, 1), dpi=plot_settings.resolution["dpi"]
    )
    handles, labels = zip(*entries, strict=True)
    legend = fig.legend(
        handles,
        labels,
        ncols=2,
        loc="center",
        borderpad=0,
        columnspacing=1,
        handletextpad=0.5,
        labelspacing=0.5,
        fontsize=plot_settings.legend["font_size"],
    )
    fig.canvas.draw()
    bbox = legend.get_window_extent(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted())
    margin = 2 / 72
    widths = sorted(set(plot_settings.preset_sizes.values()))
    width_mm = next(width for width in widths if width / 25.4 >= bbox.width + 2 * margin)
    fig.set_size_inches(width_mm / 25.4, bbox.height + 2 * margin)
    legend.remove()
    legend = fig.legend(
        handles,
        labels,
        ncols=2,
        loc="center",
        borderpad=0,
        columnspacing=1,
        handletextpad=0.5,
        labelspacing=0.5,
        fontsize=plot_settings.legend["font_size"],
        mode="expand",
        bbox_to_anchor=(margin / fig.get_figwidth(), 0, 1 - 2 * margin / fig.get_figwidth(), 1),
    )
    _fit_legend_ink(fig, legend, handles, labels)
    panel_style.save_tile(fig, output / name)
    plt.close(fig)


def _fit_legend_ink(fig: plt.Figure, legend: Legend, handles: tuple, labels: tuple) -> None:
    assert len(handles) == len(labels)
    assert fig.dpi == plot_settings.resolution["dpi"]
    fig.canvas.draw()
    bbox = legend.get_window_extent(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted())
    pixels = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    ink_y, _ = np.where(np.any(pixels < 245, axis=2))
    ink_height = (int(ink_y.max()) - int(ink_y.min()) + 1) / fig.dpi
    blank_leading = (bbox.height - ink_height) / 2
    assert np.isfinite(blank_leading)
    # Arimo's text cells include blank leading; size legend-only panels from their rendered glyphs.
    margin = max(plot_settings.linewidths["large"] / 72, -blank_leading + plot_settings.linewidths["small"] / 72)
    fig.set_size_inches(fig.get_figwidth(), ink_height + 2 * margin)
    legend.remove()
    anchor_margin = margin + blank_leading
    fig.legend(
        handles,
        labels,
        ncols=2,
        loc="center",
        borderaxespad=0,
        borderpad=-blank_leading * 72 / plot_settings.legend["font_size"],
        columnspacing=1,
        handletextpad=0.5,
        labelspacing=0.5,
        fontsize=plot_settings.legend["font_size"],
        mode="expand",
        bbox_to_anchor=(anchor_margin / fig.get_figwidth(), 0, 1 - 2 * anchor_margin / fig.get_figwidth(), 1),
    )


def _legends(root: Path, output: Path, rows: list[dict]) -> None:
    assert len(rows) == 8
    entries = []
    for key in MODEL_ORDER:
        for row in rows:
            if row["key"] == key:
                label = f"{MODEL_DISPLAY[key]} {row['version']} · AUC {row['auc']:.3f}".strip()
                entries.append((Line2D([], [], color=model_color(key)), label))
    original = json.loads((root / "results/dda/metrics.json").read_text())["peptide"]["mass"]
    entries.insert(
        1,
        (
            Line2D([], [], color=model_color("alphanovo"), linestyle="--", alpha=0.6),
            f"AlphaNovo original · AUC {original['auc']:.3f}",
        ),
    )
    _legend(output, "denovo_legend", entries)


def _summary(rows: list[dict]) -> dict:
    assert len(rows) == 8
    ours_dda = next(row for row in rows if row["key"] == "alphanovo")
    return {
        "denovo": {
            "workflows": len(rows),
            "recall_rank": 1 + sum(row["recall"] > ours_dda["recall"] for row in rows),
            "auc_rank": 1 + sum(row["auc"] > ours_dda["auc"] for row in rows),
        },
    }


def _caption(output: Path, rows: list[dict], summary: dict) -> None:
    own = next(row for row in rows if row["key"] == "alphanovo")
    assert summary["denovo"]["workflows"] == len(rows)
    lines = [
        "# De novo DDA-HCD comparison",
        "",
        f"AlphaNovo ranks {summary['denovo']['recall_rank']}/{len(rows)} by de novo peptide recall "
        f"and {summary['denovo']['auc_rank']}/{len(rows)} by native AUC: "
        f"{own['recall']:.2%} recall, AUC {own['auc']:.4f}. Training overlap is unverified.",
        "",
        "![De novo recall](denovo_recall.png)",
        "",
        "![De novo precision versus coverage](denovo_precision_coverage.png)",
        "",
        "![De novo legend](denovo_legend.png)",
        "",
        "The solid AlphaNovo curve uses the agreed equivalent terminal pyro-Q annotation normalization; "
        "the dashed curve retains the original annotations. These are two representations of the same "
        "inference run, not independent models. Curves retain each tool's observed coverage endpoints. "
        "AUC values are the stored native statistics, not recalculated from the downsampled curves.",
        "",
        "Public submissions retain their original checkpoints, training sets, decoding settings and scoring versions. "
        "The downloaded results are an as-submitted comparison; competitors were not retrained or rerun.",
        "",
        "Every panel and legend has an editable PDF and SVG alongside its PNG. "
        "[De novo table](denovo.csv) · [Ranks, input digests and render audits](summary.json)",
    ]
    (output / "README.md").write_text("\n".join(lines) + "\n")


def main(
    root: Annotated[Path, typer.Option(exists=True, file_okay=False)] = Path("outputs/proteobench"),
    output: Annotated[Path, typer.Option()] = Path("outputs/proteobench/results/comparison"),
) -> None:
    """Render the DDA comparison from native metrics and public submissions.

    Parameters
    ----------
    root : pathlib.Path
        Completed benchmark and downloaded public metadata root.
    output : pathlib.Path
        Ignored directory for standalone figures, tables and provenance.
    """
    assert root.is_dir()
    assert not output.exists(), f"Refusing to overwrite completed comparison: {output}"
    output.mkdir(parents=True)
    panel_style.apply_panel_style()
    rows = _denovo(root)
    _precision_coverage(root, output, rows)
    _recall(output, rows)
    _legends(root, output, rows)
    pd.DataFrame([{key: value for key, value in row.items() if key != "curve"} for row in rows]).to_csv(
        output / "denovo.csv", index=False
    )
    summary = _summary(rows)
    paths = {Path(row["source"]) for row in rows}
    paths.add(root / "results/dda/metrics.json")
    paths.add(root / "references/comparison_dda/comparison-summary.json")
    summary["input_sha256"] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(paths)}
    summary["producer_sha256"] = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (Path(__file__), Path(panel_style.__file__))
    }
    summary["rendering"] = {path.stem: json.loads(path.read_text()) for path in output.glob("*.audit.json")}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    _caption(output, rows, summary)
    typer.echo(str(output.resolve()))


if __name__ == "__main__":
    typer.run(main)
