"""Probability-filtered report membership, native source forms and scientific endpoints."""

import csv
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pyprojroot import find_root

from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import figure5_search_results as results
from experiments.metaproteomics_explorations import reinjection_screen as screen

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


def _union_inputs(tmp_path, data, settings, psms, ions):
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
    return results.SearchInputs({"name": "crossfit_A_augmented", "run_stems": runs}, {}, paths, settings)


def _parsed_report(output, psms, peptides, ions, *, name="pooled_augmented", inventory=None):
    output.mkdir(exist_ok=True)
    inventory = {} if inventory is None else inventory
    inputs = _union_inputs(output, {"psm": psms or [_psm()], "peptide": peptides}, screen.ScreenSettings(), psms, ions)
    inputs.row["name"] = name
    _, reported, supporting = results._requested_accessions(inputs.reports)
    peptide_members, ion_members, _ = results._membership(
        inputs, output, {"reference"}, inventory, (reported, supporting)
    )
    counts = results._stream_observations(inputs, output, {"reference"}, inventory, (peptide_members, ion_members))
    return {
        "counts": counts,
        "outputs": {label: str(output / f"{label}.parquet") for label in ("accepted", "assignments", "peptide_report")},
    }


@pytest.fixture
def prepared_reference_search(tmp_path):
    stage = tmp_path / "searches/pooled_standard"
    stage.mkdir(parents=True)
    psm = _psm()
    inputs = _union_inputs(stage, {"psm": [psm], "peptide": [_peptide()]}, screen.ScreenSettings(), [psm], [_ion(psm)])
    fixtures = find_root("pyproject.toml", start=Path(__file__).resolve().parent) / "tests/test_data"
    parameters = stage / "fragger.params"
    parameters.write_text(
        (fixtures / "msfragger_intact.params")
        .read_text()
        .replace("database_name =", "database_name = /producer/search/database.faa")
    )
    config = tmp_path / "search.yaml"
    results._record(config, {"paths": {"output_dir": str(stage)}})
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
    results._record(tmp_path / "PREPARED.json", {"searches": [row], "qualification": "fresh_raw_inputs"})
    results._record(stage / "COMPLETE.json", {"inputs": paths, "outputs": {"parameters": str(parameters)}})
    return tmp_path


def test_prepare_reference_search_uses_current_prepared_inputs(prepared_reference_search):
    completed = results._load(results.prepare_search(prepared_reference_search, "pooled_standard"))
    accepted = pd.read_parquet(completed["outputs"]["accepted"])
    assert completed["counts"]["accepted_psms"] == 1
    assert accepted.sequence.tolist() == ["PEPTIDEK"]
    assert accepted.primary_reference_assignment.all()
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


def test_pooled_primary_cohort_and_independent_report_endpoints(tmp_path):
    inventory = {AN: {(normalize_peptide_sequence(PARENT), "", "")}}
    populations = (
        ("pooled_standard", [_psm()], [_peptide("PEPTIDEK"), _peptide("ANQK")]),
        (
            "pooled_augmented",
            [_psm(PARENT, 1, mapped=AN), _psm(PARENT, 2, protein=AN), _psm("PEPTIDEK", 3, mapped=AN)],
            [_peptide(PARENT, AN), _peptide("PEPTIDEK"), _peptide("AGGQK")],
        ),
    )
    stages = {
        name: _parsed_report(tmp_path / name, psms, peptides, [], name=name, inventory=inventory)
        for name, psms, peptides in populations
    }
    output = tmp_path / "summary"
    output.mkdir()
    outputs = results._pooled_outputs(stages, output, 1)
    cohort = pd.read_parquet(outputs["pooled_cohort"]).set_index("normalized_sequence")
    assert bool(cohort.loc[normalize_peptide_sequence(PARENT), "appended"])
    assert bool(cohort.loc[normalize_peptide_sequence(PARENT), "any_reference_primary"])
    assert not bool(cohort.loc[normalize_peptide_sequence(PARENT), "reference"])
    assert bool(cohort.loc["PEPTIDEK", "reference"])
    assert "AGGQK" not in cohort.index
    endpoints = results._load(Path(outputs["pooled_endpoints"]))
    assert endpoints["psm"]["AN+"] == {"reference": 2, "appended": 1, "unresolved": 0, "total": 3}
    assert endpoints["ambiguity_groups"]["AN+"]["total"] == 2
    assert endpoints["ambiguity_groups"]["AN\u2212"]["total"] == 1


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
    record = _parsed_report(
        tmp_path, psms, [_peptide()], [_ion(psms[0])], name=name, inventory={AN: {("PEPTIDEK", "", "")}}
    )
    accepted = pd.read_parquet(record["outputs"]["accepted"])
    assert accepted.scan.tolist() == [2, 3, 4, 6, 7, 8, 10, 11]
    assert record["counts"]["accepted_psms"] == 8
    assert record["counts"]["primary_reference_assignment"] == 3
    assert record["counts"]["primary_appended_assignment"] == 4
    mixed = accepted.loc[accepted.scan.isin([10, 11])]
    assert mixed.appended_assignment.all()
    assert not mixed.reference_assignment.any()
    assert mixed.unresolved_assignment.all()
    assert pd.read_parquet(record["outputs"]["peptide_report"]).sequence.tolist() == ["PEPTIDEK"]


@pytest.mark.parametrize("probability", [None, "0.98"])
def test_zero_qualifying_psms_retain_the_acquisition_census(tmp_path, probability):
    psms = [] if probability is None else [_psm() | {"Probability": probability}]
    record = _parsed_report(tmp_path, psms, [], [], name="crossfit_A_standard")
    assert pd.read_parquet(record["outputs"]["accepted"]).empty
    assert record["counts"].get("accepted_psms", 0) == 0
    assert record["counts"]["runs_without_report_psms"] == int(probability is None)
    assert record["counts"]["runs_with_report_psms"] == int(probability is not None)


def test_mass_groups_require_observed_intermediates_and_include_directional_replacements():
    ends = {"ANQK", "AGGAGK", "ADK", "ANK", "AEK", "AQK"}
    grouped = results.mass_groups(ends).set_index("normalized_sequence").group_id
    assert grouped["ANQK"] != grouped["AGGAGK"]
    assert grouped["ADK"] == grouped["ANK"]
    assert grouped["AEK"] == grouped["AQK"]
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


def test_an_only_group_excludes_reference_or_unresolved_population_members():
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
        ["A", "baseline", "AGGQK", "AGGQK", True, False, False],
        ["A", "heldout_augmented", "ANQK", "ANQK", False, True, False],
        ["A", "heldout_augmented", "AGGQK", "AGGQK", True, False, False],
        ["A", "all_injection_discovery", "AGGAGK", "AGGAGK", False, True, False],
        ["B", "heldout_augmented", "ANQK", "ANQK", False, True, False],
        ["B", "heldout_augmented", "AGGQK", "AGGQK", False, False, True],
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
    rows = results._load(Path(outputs["reinjection_yields"]))["per_fold"]
    assert rows[0]["heldout_an_only_groups"] == 0
    assert rows[0]["all12_an_only_groups"] == 1
    assert rows[0]["yield_percent"] == 0
    assert rows[1]["heldout_an_only_groups"] == 0


@pytest.fixture
def native_union(tmp_path):
    fixtures = find_root("pyproject.toml", start=Path(__file__).resolve().parent) / "tests/test_data"
    data = results._load(fixtures / "fig5_native_report_union.json")
    settings = screen.ScreenSettings(max_variable_mods=data["max_variable_mods"])
    forms = tmp_path / "forms.jsonl"
    forms.write_text("".join(json.dumps(row) + "\n" for row in data["native_forms"]))
    candidates = pd.DataFrame(
        [
            {
                "candidate_id": data["protein_id"],
                "protein_id": data["protein_id"],
                "sequence": normalize_peptide_sequence(data["sequence"]),
            }
        ]
    )
    products, counts = results.search_space._native_products(forms, candidates)
    assert max(len(form["oxidation_sites"]) for form in data["native_forms"]) == 3
    assert counts["target_form_occurrences"] == 15
    inventory = results.reports._appended_form_inventory(pd.DataFrame(products), {data["protein_id"]}, settings)
    return data, inventory, settings


@pytest.fixture
def source_report(tmp_path):
    def build(rows, inventory):
        inputs = _union_inputs(tmp_path, {"psm": rows, "peptide": []}, screen.ScreenSettings(), rows, [])
        inputs.row["name"] = "pooled_augmented"
        results._stream_observations(inputs, tmp_path, {"reference"}, inventory, (set(), set()))
        return pd.read_parquet(tmp_path / "accepted.parquet")

    return build


def test_source_categories_union_qualifying_primary_and_alternative_assignments(source_report):
    rows = [
        _psm("PEPTIDE", 1),
        _psm("PEPTIDE", 2, protein="an"),
        _psm("PEPTLDE", 3, protein="an"),
        _psm("ALTERNATE", 4, protein="alternate", mapped="reference"),
        _psm("UNKNOWN", 5, protein="unknown", mapped="not-in-fasta"),
        _psm("ANONLY", 6, protein="only"),
        _psm("ANONLY", 7, modified="rejected-form") | {"Probability": "0.98"},
        _psm("MISSING", 8, protein=""),
        _psm("REFUNKNOWN", 9, mapped="not-in-fasta"),
    ]
    inventory = {
        protein: {(normalize_peptide_sequence(sequence), "", "")}
        for protein, sequence in (
            ("an", "PEPTIDE"),
            ("alternate", "ALTERNATE"),
            ("unknown", "UNKNOWN"),
            ("only", "ANONLY"),
        )
    }
    frame = source_report(rows, inventory)
    literal = results.reports.source_summary(frame, "sequence").set_index("sequence")
    normalized = results.reports.source_summary(frame, "normalized_sequence").set_index("normalized_sequence")
    assert frame.scan.tolist() == [1, 2, 3, 4, 5, 6, 9]
    assert literal.source_category.to_dict() == {
        "ALTERNATE": "reference_shared",
        "ANONLY": "an_only",
        "PEPTIDE": "reference_shared",
        "PEPTLDE": "an_only",
        "REFUNKNOWN": "reference_shared",
        "UNKNOWN": "unresolved",
    }
    assert literal.loc[["PEPTIDE", "ALTERNATE"], "shared_source"].all()
    assert literal.loc["REFUNKNOWN", "unresolved_assignment"]
    assert not literal.loc["ANONLY", "reference_assignment"]
    assert not frame.loc[frame.sequence.eq("ANONLY"), "unresolved_assignment"].any()
    assert normalized.loc["PEPTIDE", "source_category"] == "reference_shared"
    assert normalized.loc["PEPTIDE", "shared_source"]


def test_report_assignments_require_actually_offered_localized_chemistry(source_report):
    sequence = "MCMPEPTIDEK"
    inventory = {
        AN: {
            (normalize_peptide_sequence(sequence), f"{screen.OXIDATION_MODIFICATION};{screen.CAM_MODIFICATION}", "1;2")
        }
    }
    rows = [
        _psm(sequence, 1, protein=AN),
        _psm(sequence, 2, protein=AN, assigned="1M(15.9949)", modified="M[147]C[160]MPEPTIDEK"),
        _psm(sequence, 3, protein=AN, mapped="reference", assigned="3M(15.9949)", modified="MC[160]M[147]PEPTIDEK"),
        _psm(sequence, 4, protein=AN, mapped="reference", assigned="N-term(42.0106)", modified="n[43]MC[160]MPEPTIDEK"),
        _psm(sequence, 5, protein=AN, assigned="1M(15.9949), 2C(57.02146)", modified="M[147]C[160]MPEPTIDEK"),
        _psm(sequence[1:], 6, protein=AN, mapped="reference"),
        _psm("PEPTIDEK", 7, protein=AN),
    ]
    frame = source_report(rows, inventory)
    assert frame.accepted.all()
    assert frame.appended_assignment.tolist() == [False, True, False, False, True, False, False]
    assert frame.reference_assignment.tolist() == [False, False, True, True, False, True, False]
    assert frame.unresolved_assignment.tolist() == [True, False, False, False, False, False, True]
    assert frame.rejected_appended_protein_ids.map(json.loads).tolist() == [[AN], [], [AN], [AN], [], [AN], [AN]]


def test_real_native_peptide_union_resolves_actual_forms_without_relaxing_cap(tmp_path, native_union):
    data, inventory, settings = native_union
    parents = {}
    source = tmp_path / "additions.faa"
    with source.open("wb") as output:
        results._addition_record(
            data["protein_id"], [f">{data['protein_id']}\n".encode(), f"{data['sequence']}\n".encode()], parents, output
        )
    assert parents == {data["protein_id"]: data["sequence"]}
    with pytest.raises(ValueError, match="count exceeds"):
        results.reports._reported_form(data["sequence"], data["peptide"][0]["Assigned Modifications"], settings)
    inputs = _union_inputs(tmp_path, data, settings, data["psm"], data["ion"])
    requested, reported, supporting = results._requested_accessions(inputs.reports)
    assert data["protein_id"] in requested
    peptides, ions, counts = results._membership(inputs, tmp_path, set(), inventory, (reported, supporting))
    frame = pd.read_parquet(tmp_path / "peptide_report.parquet")
    supported = json.loads(frame.iloc[0].supported_constituent_forms)[data["protein_id"]]
    assert {form[2] for form in supported} == {"13;15;17", "13;17;22"}
    assert bool(frame.iloc[0].primary_appended_assignment)
    assert not bool(frame.iloc[0].primary_unresolved_assignment)
    assert frame.iloc[0].assigned_modifications == data["peptide"][0]["Assigned Modifications"]
    assert counts["accepted_peptide_report_rows"] == 1
    observations = results._stream_observations(inputs, tmp_path, set(), inventory, (peptides, ions))
    accepted = pd.read_parquet(tmp_path / "accepted.parquet")
    assert observations["accepted_psms"] == 1
    assert observations["excluded_decoy_or_literal_intersection"] == 1
    assert accepted.assigned_modifications.tolist() == [data["psm"][0]["Assigned Modifications"]]
    assert accepted.primary_appended_assignment.all()
    assert settings.max_variable_mods == 3


@pytest.mark.parametrize("ion_present", [False, True])
def test_peptide_report_requires_qualifying_psm_support(tmp_path, native_union, ion_present):
    data, inventory, settings = native_union
    inputs = _union_inputs(tmp_path, data, settings, [], data["ion"] if ion_present else [])
    _requested, reported, supporting = results._requested_accessions(inputs.reports)
    peptides, ions, counts = results._membership(inputs, tmp_path, set(), inventory, (reported, supporting))
    assert peptides == set()
    assert bool(ions) is ion_present
    assert counts["peptide_rows_without_qualifying_psm"] == 1
    assert pd.read_parquet(tmp_path / "peptide_report.parquet").empty


def test_peptide_primary_source_never_inherits_a_mapped_owners_supported_forms(native_union):
    data, inventory, settings = native_union
    reported = {data["protein_id"]: {(row["Peptide"], row["Assigned Modifications"]) for row in data["psm"]}}
    evidence = results._psm_form_support(reported, inventory, settings)
    row = data["peptide"][0] | {"Protein": "reference", "Mapped Proteins": data["protein_id"]}
    sources = results._peptide_sources(row, {"reference"}, inventory, evidence)
    assert sources["appended_assignment"]
    assert sources["reference_assignment"]
    assert sources["primary_reference_assignment"]
    assert not sources["primary_appended_assignment"]
    other = "a|alphanovo_other"
    inventory = inventory | {other: inventory[data["protein_id"]]}
    row["Protein"] = other
    sources = results._peptide_sources(row, set(), inventory, evidence)
    assert sources["appended_assignment"]
    assert not sources["primary_appended_assignment"]
    assert sources["primary_unresolved_assignment"]


@pytest.mark.parametrize(
    "modified",
    [
        "ADAADIVVADAGM[147]NM[147]SM[147]APYAM[147]TK",
        "n[43]ADAADIVVADAGMNMSMAPYAMTK",
        "ADAADIVVADAGM[148]NM[147]SM[147]APYAMTK",
    ],
)
def test_ion_representative_cannot_admit_over_cap_terminal_or_wrong_mass_forms(native_union, modified):
    data, _inventory, settings = native_union
    row = data["ion"][0] | {"Modified Sequence": modified}
    assert results._ion_form(row, settings) is None
