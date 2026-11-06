"""Probability-filtered report membership, AlphaNovo crediting and scientific endpoints."""

import csv
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import figure5_search_results as results
from experiments.metaproteomics_explorations.figure5_inputs import read_json, write_json

PARENT = "MPEPTIDEKPEPTIDEK"


AN = "a|alphanovo_1"


PSM_FIELDS = (
    "Spectrum",
    "Peptide",
    "Modified Peptide",
    "Charge",
    "Protein",
    "Mapped Proteins",
    "Probability",
    "Assigned Modifications",
    "Calculated Peptide Mass",
    "Calibrated Observed Mass",
    "Observed M/Z",
    "Retention",
    "Protein Start",
)


PEPTIDE_FIELDS = ("Peptide", "Protein", "Mapped Proteins", "Assigned Modifications", "Probability")


ION_FIELDS = ("Peptide Sequence", "Modified Sequence", "Charge", "Protein", "Mapped Proteins", "Probability")


def _tsv(path, fields, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def _psm(sequence="PEPTIDEK", scan=1, protein="reference", mapped="", assigned="", modified="", charge=2):
    return {
        "Spectrum": f"run.{scan:05}.{scan:05}.{charge}",
        "Peptide": sequence,
        "Modified Peptide": modified,
        "Charge": str(charge),
        "Protein": protein,
        "Mapped Proteins": mapped,
        "Assigned Modifications": assigned,
        "Probability": "0.99",
        "Calculated Peptide Mass": "927.4549",
        "Calibrated Observed Mass": "927.4549",
        "Observed M/Z": "464.7347",
        "Retention": "1200.25",
        "Protein Start": "3",
    }


def _peptide(sequence="PEPTIDEK", protein="reference", mapped="", assigned=""):
    return {
        "Peptide": sequence,
        "Protein": protein,
        "Mapped Proteins": mapped,
        "Assigned Modifications": assigned,
        "Probability": "0.99",
    }


def _ion(row):
    return {
        "Peptide Sequence": row["Peptide"],
        "Modified Sequence": row["Modified Peptide"],
        "Charge": row["Charge"],
        "Protein": row["Protein"],
        "Mapped Proteins": row["Mapped Proteins"],
        "Probability": "0.99",
    }


def _union_inputs(tmp_path, data, psms, ions):
    paths = {}
    for label, rows, fields in (
        ("psm", psms, PSM_FIELDS),
        ("ion", ions, ION_FIELDS),
        ("peptide", data["peptide"], PEPTIDE_FIELDS),
    ):
        path = tmp_path / f"{label}.tsv"
        _tsv(path, fields, [{key: row[key] for key in fields} for row in rows])
        paths[label] = str(path)
    runs = sorted({row["Spectrum"].rsplit(".", 3)[0] for row in data["psm"]})
    return results.SearchInputs({"name": "crossfit_A_augmented", "run_stems": runs}, {}, paths)


def _parsed_report(output, psms, peptides, ions, *, name="pooled_augmented"):
    output.mkdir(exist_ok=True)
    inputs = _union_inputs(output, {"psm": psms or [_psm()], "peptide": peptides}, psms, ions)
    inputs.row["name"] = name
    supporting = results._supported_peptides(Path(inputs.reports["psm"]))
    peptide_members, counts = results._write_peptide_report(inputs, output, supporting)
    ion_members = results._ion_members(Path(inputs.reports["ion"]))
    counts |= results._stream_observations(inputs, output, (peptide_members, ion_members))
    return {
        "counts": counts,
        "outputs": {label: str(output / f"{label}.parquet") for label in ("accepted", "peptide_report")},
    }


@pytest.fixture
def prepared_reference_search(tmp_path):
    stage = tmp_path / "searches/pooled_standard"
    stage.mkdir(parents=True)
    psm = _psm()
    inputs = _union_inputs(stage, {"psm": [psm], "peptide": [_peptide()]}, [psm], [_ion(psm)])
    config = tmp_path / "search.yaml"
    write_json(config, {"paths": {"output_dir": str(stage)}})
    database = tmp_path / "reference.faa"
    database.write_text(">reference\nPEPTIDEK\n>rev_reference\nEDITPEPK\n")
    paths = {"target_decoy_fasta": str(database)}
    row = inputs.row | {
        "name": "pooled_standard",
        "config": str(config),
        "database": str(database),
        "inputs": paths,
        "settings": {},
    }
    write_json(tmp_path / "PREPARED.json", {"searches": [row]})
    write_json(stage / "COMPLETE.json", {"inputs": paths, "outputs": {}})
    return tmp_path


def test_prepare_reference_search_uses_current_prepared_inputs(prepared_reference_search):
    completed = read_json(results.prepare_search(prepared_reference_search, "pooled_standard"))
    accepted = pd.read_parquet(completed["outputs"]["accepted"])
    assert completed["counts"]["accepted_psms"] == 1
    assert accepted.sequence.tolist() == ["PEPTIDEK"]
    assert accepted.reference_assignment.all()
    assert completed["search_inputs"]["target_decoy_fasta"] == str(prepared_reference_search / "reference.faa")


def test_reinjection_literal_intersection_precedes_normalization(tmp_path):
    psms = [
        _psm("PEPTIDEK", 1),
        _psm("PEPTLDEK", 2),
        _psm("PEPTIDEK", 3, charge=3),
        _psm("PEPTIDEK", 4, modified="PEP[+1]TIDEK"),
    ]
    record = _parsed_report(
        tmp_path, psms, [_peptide("PEPTIDEK")], [_ion(psms[0]), _ion(psms[1])], name="crossfit_A_standard"
    )
    accepted = pd.read_parquet(record["outputs"]["accepted"])
    assert accepted.scan.tolist() == [1]
    assert accepted.normalized_sequence.tolist() == ["PEPTIDEK"]
    assert record["counts"]["excluded_decoy_or_literal_intersection"] == 3
    assert json.loads(accepted.iloc[0].psm_raw)["Probability"] == "0.99"
    assert accepted.iloc[0].retention == 1200.25


def test_pooled_cohort_gives_reference_precedence_and_independent_report_endpoints(tmp_path):
    populations = (
        ("pooled_standard", [_psm()], [_peptide("PEPTIDEK"), _peptide("ANQK")]),
        (
            "pooled_augmented",
            [
                _psm(PARENT, 1, mapped=AN),
                _psm(PARENT, 2, protein=AN),
                _psm("PEPTIDEK", 3, mapped=AN),
                _psm("SNWK", 4),
                _psm("SGGWK", 5, protein=AN),
            ],
            [_peptide(PARENT, AN), _peptide("PEPTIDEK"), _peptide("AGGQK"), _peptide("SNWK"), _peptide("SGGWK", AN)],
        ),
    )
    stages = {
        name: _parsed_report(tmp_path / name, psms, peptides, [], name=name) for name, psms, peptides in populations
    }
    output = tmp_path / "summary"
    output.mkdir()
    outputs = results._pooled_outputs(stages, output, 1)
    cohort = pd.read_parquet(outputs["pooled_cohort"]).set_index("normalized_sequence")
    assert not bool(cohort.loc[normalize_peptide_sequence(PARENT), "appended"])
    assert bool(cohort.loc[normalize_peptide_sequence(PARENT), "reference"])
    assert bool(cohort.loc["PEPTIDEK", "reference"])
    assert bool(cohort.loc["SGGWK", "appended"])
    assert not bool(cohort.loc["SGGWK", "reference"])
    assert "AGGQK" not in cohort.index
    endpoints = read_json(Path(outputs["pooled_endpoints"]))
    assert endpoints["psm"]["AN+"] == {"reference": 3, "appended": 2, "total": 5}
    assert endpoints["ambiguity_groups"] == {
        "AN+": {"reference": 2, "appended_only": 1, "total": 3},
        "AN\u2212": {"reference": 1, "appended_only": 0, "total": 1},
    }


@pytest.mark.parametrize(
    "name", ["pooled_standard", "pooled_augmented", "crossfit_A_standard", "crossfit_A_augmented", "all12_A"]
)
def test_reported_psm_probability_is_inclusive_before_peptide_deduplication(tmp_path, name):
    psms = [
        _psm("PEPTIDEK", 1 + owner * 4 + position, protein=protein) | {"Probability": probability}
        for owner, protein in enumerate(("reference", AN))
        for position, probability in enumerate(("0.989999", "0.99", "0.990001", "1"))
    ]
    psms.extend(
        [
            _psm("PEPTIDEK", 9, protein="rev_reference") | {"Probability": "1"},
            _psm("PEPTIDEK", 10, protein="rev_reference", mapped=AN),
            _psm("PEPTIDEK", 11, protein=AN, mapped="rev_reference"),
            _psm("PEPTIDEK", 12, protein=""),
        ]
    )
    record = _parsed_report(tmp_path, psms, [_peptide()], [_ion(psms[0])], name=name)
    accepted = pd.read_parquet(record["outputs"]["accepted"])
    assert accepted.scan.tolist() == [2, 3, 4, 6, 7, 8, 10, 11]
    assert record["counts"]["accepted_psms"] == 8
    assert record["counts"]["reference_assignment"] == 3
    assert record["counts"]["appended_assignment"] == 5
    mixed = accepted.loc[accepted.scan.isin([10, 11])]
    assert mixed.appended_assignment.all()
    assert not mixed.reference_assignment.any()
    assert pd.read_parquet(record["outputs"]["peptide_report"]).sequence.tolist() == ["PEPTIDEK"]


@pytest.mark.parametrize("probability", [None, "0.98"])
def test_zero_qualifying_psms_retain_the_acquisition_census(tmp_path, probability):
    psms = [] if probability is None else [_psm() | {"Probability": probability}]
    record = _parsed_report(tmp_path, psms, [], [], name="crossfit_A_standard")
    assert pd.read_parquet(record["outputs"]["accepted"]).empty
    assert record["counts"].get("accepted_psms", 0) == 0
    assert record["counts"]["runs_without_report_psms"] == int(probability is None)
    assert record["counts"]["runs_with_report_psms"] == int(probability is not None)


def test_mass_groups_require_observed_intermediates_and_exclude_deamidation_reversions():
    ends = {"ANQK", "AGGAGK", "ADK", "ANK", "AEK", "AQK"}
    grouped = results.mass_groups(ends).set_index("normalized_sequence").group_id
    assert grouped["ANQK"] != grouped["AGGAGK"]
    assert grouped["ADK"] != grouped["ANK"]
    assert grouped["AEK"] != grouped["AQK"]
    grouped = results.mass_groups(ends | {"AGGQK"}).set_index("normalized_sequence").group_id
    assert grouped["ANQK"] == grouped["AGGQK"] == grouped["AGGAGK"]
    with pytest.raises(ValueError, match="normalized"):
        results.mass_groups({"PEPTLDEK"})


def test_mass_groups_preserve_components_across_workers_and_completion_order(monkeypatch):
    monkeypatch.setattr(results, "MASS_GROUP_BATCH_SIZE_PEPTIDES", 2)
    population = {"ANQK", "AGGQK", "AGGAGK", "ADK", "ANK", "AEK", "AQK", "PEPTIDEK"}
    expected = results.mass_groups(population, 1)
    pd.testing.assert_frame_equal(expected, results.mass_groups(population, 2))
    edge_batches = results._edge_batches
    monkeypatch.setattr(results, "_edge_batches", lambda *args: reversed(list(edge_batches(*args))))
    pd.testing.assert_frame_equal(expected, results.mass_groups(population, 1))


def test_an_only_group_excludes_reference_population_members():
    frame = pd.DataFrame(
        [
            {"fold": "A", "condition": "heldout_augmented", "group_id": "one", "an_only": True},
            {"fold": "A", "condition": "all_injection_discovery", "group_id": "one", "an_only": False},
        ]
    )
    row = results._yield_rows(frame)[0]
    assert row["heldout_an_only_groups"] == 1
    assert row["all12_an_only_groups"] == 0
    assert row["yield_percent"] is None
    assert row["ratio_status"] == "undefined_zero_denominator"


def test_reinjection_group_source_precedence_is_population_specific(tmp_path):
    columns = ["fold", "condition", "sequence", "normalized_sequence", *results.SOURCE_FLAGS]
    frames = [
        ["A", "baseline", "AGGQK", "AGGQK", True, False],
        ["A", "heldout_augmented", "ANQK", "ANQK", False, True],
        ["A", "heldout_augmented", "AGGQK", "AGGQK", True, False],
        ["A", "all_injection_discovery", "AGGAGK", "AGGAGK", False, True],
        ["B", "heldout_augmented", "ANQK", "ANQK", False, True],
        ["B", "heldout_augmented", "AGGQK", "AGGQK", True, False],
    ]
    path = tmp_path / "accepted.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [dict(zip(columns, row, strict=True)) for row in frames], schema=results.OBSERVATION_SCHEMA
        ),
        path,
    )
    stages = {"crossfit_A_augmented": {"outputs": {"accepted": str(path)}}}
    output = tmp_path / "summary"
    output.mkdir()
    outputs = results._reinjection_outputs(stages, output, 1)
    rows = read_json(Path(outputs["reinjection_yields"]))["per_fold"]
    assert rows[0]["heldout_an_only_groups"] == 0
    assert rows[0]["all12_an_only_groups"] == 1
    assert rows[0]["yield_percent"] == 0
    assert rows[1]["heldout_an_only_groups"] == 0


@pytest.fixture
def source_report(tmp_path):
    def build(rows):
        inputs = _union_inputs(tmp_path, {"psm": rows, "peptide": []}, rows, [])
        inputs.row["name"] = "pooled_augmented"
        results._stream_observations(inputs, tmp_path, (set(), set()))
        return pd.read_parquet(tmp_path / "accepted.parquet")

    return build


def test_assignments_credit_alphanovo_only_without_reference_proteins(source_report):
    rows = [
        _psm("PEPTIDE", 1),
        _psm("PEPTIDE", 2, protein=AN),
        _psm("PEPTLDE", 3, protein=AN),
        _psm("ALTERNATE", 4, protein=AN, mapped="reference"),
        _psm("ANONLY", 5, protein=AN, mapped="a|alphanovo_2, rev_reference"),
        _psm("ANONLY", 6, protein=AN) | {"Probability": "0.98"},
        _psm("MISSING", 7, protein=""),
    ]
    frame = source_report(rows)
    assert frame.scan.tolist() == [1, 2, 3, 4, 5]
    flags = frame.set_index("scan")[["reference_assignment", "appended_assignment"]]
    assert {scan: tuple(row) for scan, row in flags.iterrows()} == {
        1: (True, False),
        2: (False, True),
        3: (False, True),
        4: (True, False),
        5: (False, True),
    }
    assert json.loads(frame.set_index("scan").loc[5, "protein_ids"]) == [AN, "a|alphanovo_2"]
    with pytest.raises(ValueError, match="decoy-only"):
        results.sources({"Protein": "rev_reference", "Mapped Proteins": ""})


@pytest.mark.parametrize(
    ("probabilities", "kept_charge"), [(("0.995", "0.999"), 3), (("0.999", "0.995"), 2), (("0.995", "0.995"), 2)]
)
def test_each_scan_keeps_its_highest_probability_charge(source_report, probabilities, kept_charge):
    rows = [
        _psm("PEPTIDEK", 1, charge=2) | {"Probability": probabilities[0]},
        _psm("PEPTLDEK", 1, charge=3, protein=AN) | {"Probability": probabilities[1]},
        _psm("PEPTIDEK", 1, charge=4, protein="rev_reference") | {"Probability": "1"},
        _psm("ACDEFGK", 2),
    ]
    frame = source_report(rows).set_index("scan")
    assert frame.charge.to_dict() == {1: kept_charge, 2: 2}
    assert frame.loc[1, "observation_id"] == "pooled_augmented:run:1"
    assert bool(frame.loc[1, "appended_assignment"]) is (kept_charge == 3)


@pytest.mark.parametrize("ion_present", [False, True])
def test_peptide_report_requires_qualifying_psm_support(tmp_path, ion_present):
    psm = _psm(PARENT, 1, protein=AN) | {"Probability": "0.98"}
    record = _parsed_report(tmp_path, [psm], [_peptide(PARENT, AN)], [_ion(psm)] if ion_present else [])
    assert record["counts"]["peptide_rows_without_qualifying_psm"] == 1
    assert pd.read_parquet(record["outputs"]["peptide_report"]).empty
