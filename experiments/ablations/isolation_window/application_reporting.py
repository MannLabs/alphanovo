"""Spectrum-weighted application aggregates without unlabelled correctness claims."""

import json
from pathlib import Path

from experiments.ablations.isolation_window.analysis import sha256
from experiments.ablations.isolation_window.application_provenance import acquisition_membership
from experiments.ablations.isolation_window.run import _write_csv


def _sum_records(rows: list[dict], keys: tuple[str, ...], counts: tuple[str, ...]) -> list[dict]:
    groups, samples = {}, {}
    for row in rows:
        if not row["application"]:
            raise ValueError("Application reporting requires an explicit application for every sample.")
        key = tuple(row[name] for name in keys)
        if key not in groups:
            groups[key] = {name: row[name] for name in keys} | dict.fromkeys(counts, 0)
            samples[key] = set()
        if row["dataset"] in samples[key]:
            raise ValueError(f"Duplicate sample operating-point record: {key}/{row['dataset']}")
        samples[key].add(row["dataset"])
        for name in counts:
            groups[key][name] += row[name]
    return [value | {"n_samples": len(samples[key])} for key, value in sorted(groups.items())]


def aggregate_applications(summary: list[dict], changes: list[dict]) -> dict[str, list[dict]]:
    """Aggregate counts before calculating application-level rates.

    Parameters
    ----------
    summary, changes : list of dict
        Per-sample emission and paired agreement rows from the unlabelled consumer.

    Returns
    -------
    dict of list
        Spectrum-weighted application emissions, agreement changes and paired
        coverage differences in percentage points, without bootstrap intervals.
    """
    emissions = _sum_records(
        summary,
        ("application", "operating_point", "mode"),
        ("n_spectra", "n_emitted", "n_retained", "n_matches_ppm", "n_matches_window"),
    )
    for row in emissions:
        row["coverage"] = row["n_retained"] / row["n_spectra"]
        for rule in ("ppm", "window"):
            row[f"{rule}_match_fraction_of_retained"] = (
                row[f"n_matches_{rule}"] / row["n_retained"] if row["n_retained"] else float("nan")
            )
    transitions = _sum_records(
        changes, ("application", "operating_point", "agreement_definition", "state"), ("n_spectra", "count")
    )
    for row in transitions:
        row["fraction_of_all_spectra"] = row["count"] / row["n_spectra"]
    paired = {}
    for row in emissions:
        paired.setdefault((row["application"], row["operating_point"]), {})[row["mode"]] = row
    differences = []
    for (application, point), modes in sorted(paired.items()):
        if set(modes) != {"ppm", "window"}:
            raise ValueError("Application aggregates require both paired modes.")
        ppm, window = modes["ppm"], modes["window"]
        if ppm["n_spectra"] != window["n_spectra"] or ppm["n_samples"] != window["n_samples"]:
            raise ValueError("Paired application denominators differ.")
        differences.append(
            {
                "application": application,
                "operating_point": point,
                "n_samples": ppm["n_samples"],
                "n_spectra": ppm["n_spectra"],
                "ppm_n_retained": ppm["n_retained"],
                "window_n_retained": window["n_retained"],
                "ppm_coverage": ppm["coverage"],
                "window_coverage": window["coverage"],
                "coverage_delta_pp": (window["coverage"] - ppm["coverage"]) * 100,
            }
        )
    return {
        "application_emission_summary": emissions,
        "application_prediction_changes": transitions,
        "application_coverage_differences": differences,
    }


def input_audit_provenance(manifest: Path) -> dict:
    """Bind the application planner's acquisition audits to the resulting report.

    Parameters
    ----------
    manifest : pathlib.Path
        Manifest adjacent to the application planner's provenance.json.

    Returns
    -------
    dict
        Planner receipt and independent acquisition audit paths and digests.
    """
    path = manifest.parent / "provenance.json"
    receipt = json.loads(path.read_text())
    audits = receipt["input_audits"]
    identities = receipt["input_audit_identities"]
    membership = acquisition_membership(json.loads(manifest.read_text())["datasets"], audits, identities)
    return {
        "planner_receipt": {"path": str(path), "sha256": sha256(path)},
        "acquisition_audits": identities,
        "dataset_acquisition_membership": membership,
    }


def _settings_text(report: dict) -> str:
    datasets = report["datasets"]
    if not datasets:
        raise ValueError("Application Methods require verified dataset settings.")
    fields = ("model", "preprocessing", "augmentation", "loaders", "data", "inference", "training_seed")
    shared = {key: datasets[0]["settings"][key] for key in fields}
    for dataset in datasets[1:]:
        current = {key: dataset["settings"][key] for key in fields}
        if current != shared:
            raise ValueError(
                "Application scientific settings differ across datasets; a shared Methods claim is invalid."
            )
    model, inference, preprocessing = shared["model"], shared["inference"], shared["preprocessing"]
    directions = inference["decoder_directions"]
    if directions is None:
        directions = model["decoder_directions"]
    return (
        f"Resolved settings use decoder directions {json.dumps(directions)}, "
        f"{model['n_beams']} beams per decoder, varlen={json.dumps(model['varlen'])}, "
        f"minimum relative intensity {preprocessing['min_intensity']}, isotope errors "
        f"{json.dumps(inference['isotope_error_range'])}, precursor tolerance {inference['precursor_mass_tol']} ppm "
        f"in ppm mode, minimum peptide length {inference['min_peptide_len']}, "
        "and the native precursor-mismatch penalty.\n"
    )


def write_application_report(output: Path, tables: dict[str, list[dict]], report: dict) -> Path:
    """Write application aggregate tables and measured methods/results prose.

    Parameters
    ----------
    output : pathlib.Path
        Fresh directory already owned by the unlabelled analysis invocation.
    tables : dict
        Aggregated emission, agreement and coverage-difference rows.
    report : dict
        Verified checkpoint, inference settings and independent audit provenance.

    Returns
    -------
    pathlib.Path
        Local methods/results reference, separate from the manuscript repository.
    """
    settings_text = _settings_text(report)
    for name, rows in tables.items():
        _write_csv(output / f"{name}.csv", rows)
    differences = tables["application_coverage_differences"]
    total = sum(row["n_spectra"] for row in differences if row["operating_point"] == "all_emitted")
    text = [
        "# Paired application inference\n\n## Methods\n",
        f"The comparison contains {total:,} spectra from the independently audited raw acquisitions "
        "identified in emissions_audit.json. Fresh derivatives preserve original spectral arrays, "
        "metadata and row order while adding acquisition-recorded windows where needed. "
        "Input HDF hashes are verified against the acquisition audit identities.\n",
        f"Both modes use checkpoint `{Path(report['checkpoint']['path']).name}` "
        f"(SHA-256 `{report['checkpoint_sha256']}`), identical spectra and the same resolved branch "
        "settings. Only precursor matching mode differs. The comparison uses new paired outputs, "
        "not historical application predictions. " + settings_text,
        "Coverage is retained emissions divided by all evaluated spectra. Results report all "
        "emissions and the existing score >= 0 operating point. Empty predictions are not "
        "emissions. Application rates divide summed counts by summed spectra; sample rates "
        "are not averaged. HLA-I and HLA-II retain separate smoke groups and contribute to "
        "the immunopeptidomics application aggregate.\n",
        "Paired output changes use both exact emitted token sequences and production NOVOR "
        "peptide mass matching, which retains its residue-count requirement and mass tolerances. "
        "Both token spellings remain available per spectrum. Precursor diagnostics cross-evaluate "
        "each mode's predictions against both production ppm/window bounds with charge and "
        "isotope errors. These are output-agreement and precursor-consistency diagnostics; "
        "no peptide correctness, precision, recall, confidence interval or downstream "
        "validation claim is made.\n",
        "## Results\n",
        "| Application | Operating point | Spectra | Ppm retained | Window retained | Ppm coverage (%) | Window coverage (%) | Window - ppm (pp) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    text.extend(
        f"| {r['application']} | {r['operating_point']} | {r['n_spectra']:,} | {r['ppm_n_retained']:,} | "
        f"{r['window_n_retained']:,} | {r['ppm_coverage'] * 100:.3f} | {r['window_coverage'] * 100:.3f} | "
        f"{r['coverage_delta_pp']:.3f} |"
        for r in differences
    )
    text.extend(
        [
            "",
            "| Application | Operating point | Agreement | Transition | Spectra | Fraction (%) |",
            "| --- | --- | --- | --- | ---: | ---: |",
        ]
    )
    text.extend(
        f"| {r['application']} | {r['operating_point']} | {r['agreement_definition']} | {r['state']} | "
        f"{r['count']:,} | {r['fraction_of_all_spectra'] * 100:.3f} |"
        for r in tables["application_prediction_changes"]
    )
    path = output / "application_methods_results.md"
    path.write_text("\n".join(text) + "\n")
    return path
