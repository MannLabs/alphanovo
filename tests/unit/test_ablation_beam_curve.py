"""Beam curves preserve checkpoint identity and actual decoding budgets."""

import json
from copy import deepcopy

import pytest

from experiments.ablations.figures import beam_curve
from experiments.ablations.figures.data import InferenceSelection
from experiments.ablations.figures.regimes import SPECIES_COHORTS


def test_spec_rejects_duplicate_budgets(tmp_path):
    path = tmp_path / "spec.json"
    path.write_text(
        json.dumps({"study": "/study.json", "sources": [{"beams_per_decoder": 5}, {"beams_per_decoder": 5}]})
    )
    with pytest.raises(ValueError, match="unique"):
        beam_curve.read_spec(path)


@pytest.fixture
def source_validation(monkeypatch, tmp_path):
    checkpoint = {"path": "/baseline.ckpt", "sha256": "original"}
    config = {
        "model": {"n_beams": 1, "decoder_directions": ["n_to_c", "c_to_n"], "prediction_method": "constrained"},
        "inference": {
            "decoder_directions": None,
            "peak_path": "/source",
            "output_path": "/one",
            "precursor_mass_tol": 50,
        },
        "preprocessing": {},
        "augmentation": {},
        "loaders": {},
    }
    configs = {"one": config, "ten": deepcopy(config)}
    configs["ten"]["model"]["n_beams"] = 10
    configs["ten"]["inference"].update(output_path="/ten", decoder_directions=["n_to_c", "c_to_n"])
    records = {key: {"checkpoints": {"baseline": deepcopy(checkpoint)}} for key in configs}
    selections = {key: InferenceSelection(tmp_path / key, "baseline") for key in configs}
    monkeypatch.setattr(
        beam_curve,
        "_selection_jobs",
        lambda selection: (records[selection.manifest.name], {"species": selection.manifest.name}),
    )
    monkeypatch.setattr(beam_curve, "_completed_job", lambda record, job: configs[job])
    return selections, configs, records, checkpoint


def test_effective_directions_and_output_paths_can_differ(source_validation):
    selections, _, _, checkpoint = source_validation
    beam_curve.validate_sources(selections, ["species"], {"one": 1, "ten": 10}, checkpoint)


@pytest.mark.parametrize("change", ["checkpoint", "directions", "beam", "tolerance"])
def test_scientific_drift_rejected(source_validation, change):
    selections, configs, records, checkpoint = source_validation
    if change == "checkpoint":
        records["ten"]["checkpoints"]["baseline"]["sha256"] = "different"
    elif change == "directions":
        configs["ten"]["inference"]["decoder_directions"] = ["n_to_c"]
    elif change == "beam":
        configs["ten"]["model"]["n_beams"] = 5
    else:
        configs["ten"]["inference"]["precursor_mass_tol"] = 20
    with pytest.raises(ValueError):
        beam_curve.validate_sources(selections, ["species"], {"one": 1, "ten": 10}, checkpoint)


@pytest.mark.parametrize("points", [((1, 40), (5, 45), (10, 46)), ((1, 40), (2, 43), (5, 45), (10, 46), (20, 47))])
def test_render_preserves_intervals_and_compact_geometry(tmp_path, monkeypatch, points):
    monkeypatch.setattr(beam_curve.panel_style, "assert_manuscript_font", lambda: None)
    monkeypatch.setitem(beam_curve.panel_style.MANUSCRIPT_RCPARAMS, "font.sans-serif", ["DejaVu Sans"])
    rows = [
        {
            "panel": panel,
            "beams_per_decoder": beams,
            "recall_percent": recall,
            "lower_percent": recall - 2,
            "upper_percent": recall + 2,
            "status": "estimable",
            "n_spectra": 1000,
        }
        for panel, _ in SPECIES_COHORTS
        for beams, recall in points
    ]
    report = {
        "rows": rows,
        "bootstrap": {"replicates": 2000, "seed": 42},
        "spec": {"sources": [{"beams_per_decoder": beam} for beam, _ in points]},
    }
    original = deepcopy(report)
    inspected = []
    save_tile = beam_curve.panel_style.save_tile

    def inspect_tile(fig, output_root, name):
        if fig.axes:
            assert len(fig.axes) == 2 * len(SPECIES_COHORTS)
            upper_axes = fig.axes[: len(SPECIES_COHORTS)]
            lower_axes = fig.axes[len(SPECIES_COHORTS) :]
            assert all(ax.get_yticks().tolist() == [0] for ax in lower_axes)
            for ax in fig.axes:
                breaks = [line for line in ax.lines if line.get_gid() == "axis-break"]
                assert len(breaks) == 1
                assert isinstance(breaks[0].get_marker(), beam_curve.MarkerPath)
                assert not breaks[0].get_clip_on()
                assert not any(text.get_text() == "//" for text in ax.texts)
            assert fig.get_size_inches()[0] * 25.4 == pytest.approx(183)
            for ax, (panel, _) in zip(upper_axes, SPECIES_COHORTS, strict=True):
                assert ax.get_xscale() == "linear"
                assert ax.get_yscale() == "linear"
                assert ax.get_ylim() == fig.axes[0].get_ylim()
                assert 0 < ax.get_ylim()[0] < min(row["lower_percent"] for row in rows)
                assert ax.get_ylim()[1] > max(row["upper_percent"] for row in rows)
                ticks = ax.get_xticks()
                assert all(gap == pytest.approx(ticks[1] - ticks[0]) for gap in ticks[1:] - ticks[:-1])
                curves = [line for line in ax.lines if (line.get_gid() or "").startswith("curve-")]
                assert len(curves) == 1
                line = curves[0]
                assert line.get_xdata().tolist() == [point[0] for point in points]
                assert line.get_ydata().tolist() == [point[1] for point in points]
                assert line.get_color() == beam_curve.panel_style.SPECIES_COLORS[panel]
                assert line.get_marker() == beam_curve.panel_style.SPECIES_MARKERS[panel]
                assert len(ax.collections) == len(points)
                for collection in ax.collections:
                    beams = int(collection.get_gid().rsplit("-", 1)[1])
                    recall = dict(points)[beams]
                    assert collection.get_segments()[0].tolist() == [[beams, recall - 2], [beams, recall + 2]]
            assert not fig.legends
            inspected.append(name)
        return save_tile(fig, output_root, name)

    monkeypatch.setattr(beam_curve.panel_style, "save_tile", inspect_tile)
    artifacts = beam_curve.render(report, tmp_path)
    assert inspected == ["beam_curves"]
    assert report == original
    assert len(artifacts) == 1
    for artifact in artifacts.values():
        assert artifact["ink_fraction_x"] >= 0.92
        assert artifact["ink_fraction_y"] >= 0.92
