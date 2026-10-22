"""Consumer-visible acceptance, ownership and recovery edge cases."""

import json
from functools import partial

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import reinjection_results as results
from experiments.metaproteomics_explorations import reinjection_screen as screen
from experiments.metaproteomics_explorations.reinjection_results import (
    QUERY_SCHEMA,
    FormIndex,
    candidate_recovery,
    combine_states,
    comparison_counts,
    conventional_summary,
    merge_assessment_rows,
    prepared_query_rows,
    publish_mass_blocks,
    recovery_coverage_state,
    validate_candidate_products,
    validate_psm_precursor,
)
from experiments.metaproteomics_explorations.reinjection_search_space import BOUNDARY


@pytest.fixture
def intact_product():
    def build(sequence, protein="an", oxidation_sites=((),)):
        sequence = normalize_peptide_sequence(sequence)
        masses = [
            screen.form_neutral_mass(
                screen.ReferenceForm(
                    protein,
                    sequence,
                    ";".join(screen.OXIDATION_MODIFICATION for _ in sites),
                    ";".join(str(site) for site in sites),
                )
            )
            for sites in oxidation_sites
        ]
        return {
            "candidate_id": protein,
            "protein_id": protein,
            "parent_sequence": sequence,
            "sequence": sequence,
            "parent_start0": 0,
            "parent_end0": len(sequence),
            "search_start0": len(BOUNDARY),
            "search_end0": len(BOUNDARY) + len(sequence),
            "protein_nterm": False,
            "full_length": True,
            "searchable": True,
            "native_oxidation_sites": json.dumps(oxidation_sites),
            "native_form_masses": json.dumps(masses),
        }

    return build


@pytest.fixture
def form_index(tmp_path):
    opened = []

    def build(forms, settings=screen.ScreenSettings()):
        path = tmp_path / f"forms_{len(opened)}.parquet"
        descriptor = results._write_pool_relation(
            results._form_rows(forms, settings),
            results.PEPTIDE_FORM_SCHEMA,
            "neutral_mass",
            path,
            memory_bytes=64 * 1024**2,
        )
        index = FormIndex(descriptor, settings, memory_bytes=64 * 1024**2)
        opened.append(index)
        return index

    yield build
    for index in opened:
        index.close()


def test_fold_counts_union_and_spectrum_unit_excludes_charge():
    rows = []
    for arm, run, scan, charge, sequence in (
        ("standard", "r1", 1, 2, "A"),
        ("standard", "r2", 1, 2, "A"),
        ("augmented", "r1", 1, 2, "B"),
        ("augmented", "r1", 1, 3, "B"),
        ("augmented", "r2", 2, 2, "B"),
    ):
        rows.append(
            {
                "accepted": True,
                "fold": "A",
                "arm": arm,
                "run": run,
                "scan": scan,
                "charge": charge,
                "sequence": sequence,
                "normalized_sequence": sequence,
                "appended_assignment": arm == "augmented",
            }
        )
    summary = conventional_summary(pd.DataFrame(rows), "A")
    assert (summary["gains"], summary["losses"], summary["net_change"]) == (1, 1, 0)
    assert summary["an_plus_distinct_spectra"] == 2
    assert summary["an_plus_accepted_psms"] == 3
    assert summary["an_minus_sequences"] == 1
    assert summary["an_plus_appended_psms"] == 3
    assert summary["an_plus_appended_distinct_spectra"] == 2


def test_literal_and_normalized_gains_remain_distinct():
    frame = pd.DataFrame(
        [
            {
                "accepted": True,
                "fold": "A",
                "arm": arm,
                "run": "r1",
                "scan": 1,
                "sequence": sequence,
                "normalized_sequence": "PEPTLDE",
                "appended_assignment": False,
            }
            for arm, sequence in (("standard", "PEPTIDE"), ("augmented", "PEPTLDE"))
        ]
    )
    summary = conventional_summary(frame, "A")
    assert (summary["shared_sequences"], summary["gains"], summary["losses"]) == (1, 0, 0)
    assert (summary["literal_shared_sequences"], summary["literal_gains"], summary["literal_losses"]) == (0, 1, 1)


def test_incomplete_cannot_become_negative_or_disappear_behind_hit():
    assert combine_states(["complete_no_hit", "incomplete"]) == "incomplete"
    assert combine_states(["complete_hit", "incomplete"]) == "incomplete"
    assert combine_states(["complete_no_hit", "invalid"]) == "invalid"
    assert combine_states([]) == "incomplete"


@pytest.mark.parametrize(
    ("candidate_sequence", "observed_sequence"),
    [
        ("PEPTLDEQK", "PEPTIDEQK"),
        ("PEPTIDEQK", "PEPTLDEQK"),
        ("PEPTLDEQK", "PEPTLDEQK"),
    ],
)
def test_candidate_recovery_any_one_run_exact_and_ambiguous_separate(candidate_sequence, observed_sequence):
    candidates = pd.DataFrame(
        [
            {
                "candidate_id": "one",
                "fold": "A",
                "sequence": normalize_peptide_sequence(candidate_sequence),
                "literal_sequences": json.dumps([candidate_sequence]),
                "recovery_coverage_state": "complete_hit",
            },
            {
                "candidate_id": "two",
                "fold": "A",
                "sequence": "ANOTHER",
                "literal_sequences": '["ANOTHER"]',
                "recovery_coverage_state": "complete_hit",
            },
            {
                "candidate_id": "one",
                "fold": "B",
                "sequence": normalize_peptide_sequence(candidate_sequence),
                "literal_sequences": json.dumps([candidate_sequence]),
                "recovery_coverage_state": "complete_no_hit",
            },
        ]
    )
    observations = pd.DataFrame(
        [
            {
                "observation_id": name,
                "accepted": True,
                "arm": "augmented",
                "fold": "A",
                "run": run,
                "sequence": sequence,
                "reference_state": "complete_no_hit",
            }
            for name, sequence, run in [("exact", observed_sequence, "r1"), ("ambiguous", "PEPTIDEAGK", "r2")]
        ]
    )
    support = pd.DataFrame(
        [
            {"fold": "A", "candidate_id": "one", "observation_id": name, "state": "complete_hit", "full_length": True}
            for name in ["exact", "ambiguous"]
        ]
    )
    result = candidate_recovery(candidates, observations, support).set_index(["fold", "candidate_id"])
    recovered = result.loc[("A", "one")]
    assert recovered.support_state == "complete_hit"
    assert recovered.exact_full_length_recovered
    assert recovered.ambiguous_full_length_support
    assert recovered.fully_screened_reference_absent_recovery
    assert json.loads(recovered.exact_runs) == ["r1"]
    assert json.loads(recovered.ambiguous_runs) == ["r2"]
    assert recovered.full_length_recovered_at_least_once
    assert result.loc[("A", "two"), "support_state"] == "complete_no_hit"
    assert not result.loc[("B", "one"), "full_length_recovered_at_least_once"]
    assert recovery_coverage_state(["complete_hit", "complete_no_hit"]) == "complete_no_hit"
    assert recovery_coverage_state(["complete_hit", "incomplete"]) == "incomplete"


def test_candidate_recovery_rejects_shorter_product_support():
    candidates = pd.DataFrame([{"candidate_id": "one", "fold": "A"}])
    observations = pd.DataFrame([{"observation_id": "A:one", "accepted": True, "arm": "augmented", "fold": "A"}])
    support = pd.DataFrame([{"fold": "A", "candidate_id": "one", "observation_id": "A:one", "full_length": False}])
    with pytest.raises(ValueError, match="intact offered"):
        candidate_recovery(candidates, observations, support)


def test_candidate_recovery_rejects_support_for_candidate_in_wrong_fold():
    candidates = pd.DataFrame([{"candidate_id": "one", "fold": "A"}])
    observations = pd.DataFrame([{"observation_id": "B:one", "accepted": True, "arm": "augmented", "fold": "B"}])
    support = pd.DataFrame([{"fold": "B", "candidate_id": "one", "observation_id": "B:one"}])
    with pytest.raises(ValueError, match="candidate/fold"):
        candidate_recovery(candidates, observations, support)


def test_gain_same_spectrum_and_elsewhere_are_distinct_nontransitive_flags():
    frame = pd.DataFrame(
        [
            {
                "accepted": True,
                "fold": "A",
                "run": "r1",
                "arm": "standard",
                "normalized_sequence": "A",
                "comparison_state": "complete_no_hit",
                "reference_state": "complete_hit",
                "same_spectrum_alternative": False,
                "elsewhere_alternative": False,
            },
            {
                "accepted": True,
                "fold": "A",
                "run": "r1",
                "arm": "augmented",
                "normalized_sequence": "B",
                "comparison_state": "complete_hit",
                "reference_state": "complete_hit",
                "same_spectrum_alternative": True,
                "elsewhere_alternative": False,
            },
            {
                "accepted": True,
                "fold": "A",
                "run": "r2",
                "arm": "augmented",
                "normalized_sequence": "C",
                "comparison_state": "complete_hit",
                "reference_state": "complete_no_hit",
                "same_spectrum_alternative": False,
                "elsewhere_alternative": True,
            },
            {
                "accepted": True,
                "fold": "A",
                "run": "r2",
                "arm": "augmented",
                "normalized_sequence": "D",
                "comparison_state": "incomplete",
                "reference_state": "incomplete",
                "same_spectrum_alternative": False,
                "elsewhere_alternative": False,
            },
        ]
    )
    frame["recovery_state"] = "complete_no_hit"
    frame["appended_assignment"] = frame.arm.eq("augmented")
    frame.loc[frame.normalized_sequence.eq("C"), "recovery_state"] = "invalid"
    result = comparison_counts(frame, "A")
    assert result["gains_with_compatible_an_minus"] == 2
    assert result["gains_with_same_spectrum_alternative"] == 1
    assert result["gains_with_elsewhere_alternative"] == 1
    assert result["gains_unexplained_after_full_comparison"] == 0
    assert result["gains_incomplete_or_invalid"] == 1
    assert result["accepted_reference_absent_sequences"] == 1
    assert result["an_plus_reference_incomplete_psms"] == 1
    assert result["an_plus_comparison_incomplete_sequences"] == 1
    assert result["an_plus_recovery_invalid_sequences"] == 1


@pytest.mark.parametrize("ppm", [-20, 0, 20])
def test_form_index_preserves_direct_witnesses_at_precursor_boundaries(tmp_path, form_index, ppm):
    form = screen.ReferenceForm("exact", "PEPTIDEK")
    peaks = np.concatenate(list(screen._fragments(form.sequence, "", "").values()))
    exact_mz = screen.form_neutral_mass(form) / 2 + screen.MASS_PROTON
    observation = screen.ScreenObservation(
        "owned",
        "A",
        "run",
        1,
        form.sequence,
        "",
        "",
        exact_mz / (1 + ppm * 1e-6),
        2,
        peaks,
        np.ones(len(peaks)),
    )
    alternatives = [form, screen.ReferenceForm("different_mass", "AAAAAAAK")]
    direct = screen.screen_complete_pairwise(observation, alternatives)
    index = form_index(alternatives)
    indexed = index.compare(observation)
    assert indexed["status"] == direct["status"]
    assert indexed["witnesses"] == direct["witnesses"]
    if ppm == 0:
        assert indexed["status"] == "complete_hit"
        assert {witness["reference_id"] for witness in indexed["witnesses"]} == {"exact"}
        assert form_index([]).compare(observation)["status"] == "complete_no_hit"
        limited = FormIndex(
            index.file.descriptor, screen.ScreenSettings(), memory_bytes=index.file.descriptor["cache_reservation"]
        )
        try:
            with pytest.raises(MemoryError, match="precursor window"):
                limited.compare(observation)
        finally:
            limited.close()
        owner_rows = [
            {
                "owner_key": 0 if reference == "AN-:0" else 1,
                "reference_id": reference,
                "run": run,
                "scan": scan,
                "observation_id": owner,
            }
            for reference, run, scan, owner in (
                ("AN-:0", "run", 1, "same"),
                ("AN-:0", "elsewhere", 2, "other"),
                ("foreign", "foreign_run", 3, "not_an_owner"),
            )
        ]
        descriptor = results._write_pool_relation(
            owner_rows,
            results.REFERENCE_ONLY_MATCH_SCHEMA,
            "owner_key",
            tmp_path / "owners.parquet",
            memory_bytes=64 * 1024**2,
        )
        owners = results._open_pool_file(descriptor, 64 * 1024**2)
        try:
            assert set(results._minus_form_owners(owners, "AN-:0", 64 * 1024**2)) == {
                ("run", 1, "same"),
                ("elsewhere", 2, "other"),
            }
            with pytest.raises(MemoryError, match="alternative owners"):
                results._minus_form_owners(owners, "AN-:0", descriptor["cache_reservation"])
        finally:
            owners.close()


def test_form_index_preserves_modification_bridge_outside_rewrite_graph(form_index):
    source = screen.ReferenceForm("source", "SAAAAAAK", screen.ACETYLATION_MODIFICATION, "0", protein_nterm=True)
    peaks = np.unique(np.concatenate(list(screen._fragments(source.sequence, source.mods, source.mod_sites).values())))
    observation = screen.ScreenObservation(
        "owned",
        "A",
        "run",
        1,
        source.sequence,
        source.mods,
        source.mod_sites,
        screen.form_neutral_mass(source) / 2 + screen.MASS_PROTON,
        2,
        peaks,
        np.ones(len(peaks)),
        protein_nterm=True,
    )
    alternatives = list(screen.enumerate_reference_forms("target", "EAAAAAAK", protein_nterm=True))
    result = form_index(alternatives).compare(observation)
    assert result["status"] == "complete_hit"
    assert result["package_status"] == "complete_no_hit"
    assert {witness["reference_id"] for witness in result["witnesses"]} == {"target"}


def test_precursor_join_uses_native_ownership_and_frozen_windows():
    settings = screen.ScreenSettings()
    mz = screen.form_neutral_mass(screen.ReferenceForm("source", "PEPTIDEK")) / 2 + screen.MASS_PROTON
    raw = {"scan": 1, "charge": 2, "precursor_mz": mz}
    observation = screen.ScreenObservation("owned", "A", "run", 1, "PEPTIDEK", "", "", mz, 2, [], [])
    fields = {"Charge": "2", "Observed M/Z": str(mz + 0.00012), "Calibrated Observed M/Z": str(mz + 0.01)}
    validate_psm_precursor(fields, raw, observation, settings)
    with pytest.raises(ValueError, match="Reported precursor"):
        validate_psm_precursor(fields | {"Observed M/Z": str(mz + 2)}, raw, observation, settings)
    with pytest.raises(ValueError, match="charge"):
        validate_psm_precursor(fields, raw | {"charge": 3}, observation, settings)
    with pytest.raises(ValueError, match="scan"):
        validate_psm_precursor(fields, raw | {"scan": 2}, observation, settings)
    other_source = screen.ScreenObservation("owned", "A", "run", 1, "AAAAAAAK", "", "", mz, 2, [], [])
    with pytest.raises(ValueError, match="source form"):
        validate_psm_precursor(fields, raw, other_source, settings)


def assessed_partition_fixture(tmp_path, block_size):
    """Compute actual ordered/ambiguous reference decisions before partition reduction."""
    rows = []
    for fold in ("A", "B"):
        for ordinal, (sequence, all_fragments) in enumerate(
            (("PEPTIDEK", True), ("PETPIDEK", True), ("PETPIDEK", False), ("NNNAAAAK", True))
        ):
            settings = screen.ScreenSettings()
            names, sites, mass = screen._chemistry(sequence, "", "", settings, protein_nterm=True)
            fragments = screen._fragments(sequence, names, sites)
            peaks = np.unique(np.concatenate(tuple(fragments.values()))) if all_fragments else fragments["y_z1"][:1]
            owner = f"{fold}:run:{ordinal}"
            observation = screen.ScreenObservation(
                owner,
                fold,
                "run",
                ordinal + 1,
                sequence,
                names,
                sites,
                mass / 2 + screen.MASS_PROTON,
                2,
                peaks,
                np.ones(len(peaks)),
                protein_nterm=True,
            )
            decision = screen.screen_pairwise(
                observation, [screen.ReferenceForm("first", "PEPTIDEK"), screen.ReferenceForm("second", "GGGGGGAAAAK")]
            )
            rows.append(
                {
                    "observation_id": owner,
                    "fold": fold,
                    "arm": "augmented",
                    "accepted": True,
                    "sequence": sequence,
                    "normalized_sequence": sequence,
                    "run": "run",
                    "scan": ordinal + 1,
                    "neutral_mass": mass,
                    "appended_assignment": True,
                    "reference_state": decision["status"],
                    "comparison_state": decision["status"],
                    "recovery_state": decision["status"],
                    "same_spectrum_alternative": ordinal == 0,
                    "elsewhere_alternative": ordinal in (2, 3),
                }
            )
    assessed = pd.DataFrame(rows)
    reference_only = assessed.iloc[:1].copy()
    reference_only["observation_id"] = "A:reference:0"
    reference_only["appended_assignment"] = False
    reference_only["reference_state"] = "not_assessed"
    assessed = pd.concat([assessed, reference_only], ignore_index=True)
    original = assessed.drop(
        columns=[
            "reference_state",
            "comparison_state",
            "recovery_state",
            "same_spectrum_alternative",
            "elsewhere_alternative",
        ]
    )
    extra = original.iloc[:1].copy()
    extra["observation_id"] = "A:standard:0"
    extra["arm"] = "standard"
    extra["appended_assignment"] = False
    original = pd.concat([original, extra], ignore_index=True)
    queries = pa.Table.from_pylist(assessed[["observation_id", "neutral_mass"]].to_dict("records"), schema=QUERY_SCHEMA)
    pq.write_table(queries, tmp_path / "queries.parquet")
    blocks = publish_mass_blocks(tmp_path / "queries.parquet", tmp_path / "assigned.parquet", block_size)
    assigned = pq.read_table(tmp_path / "assigned.parquet")
    ownership = dict(zip(assigned["observation_id"].to_pylist(), assigned["owner_block"].to_pylist(), strict=True))
    parts = [(block, assessed.loc[assessed.observation_id.map(ownership).eq(block)].copy()) for block in range(blocks)]
    return original, parts, ownership, blocks


@pytest.mark.parametrize("block_size", [1, 4, 16])
def test_assessment_blocks_preserve_observation_specific_explanations_and_gain_counts(tmp_path, block_size):
    original, parts, ownership, blocks = assessed_partition_fixture(tmp_path, block_size)
    result = merge_assessment_rows(
        original.iloc[::-1], [(number, table.iloc[::-1]) for number, table in reversed(parts)], ownership, blocks
    )
    by_owner = result.set_index("observation_id")
    pd.testing.assert_frame_equal(
        result[list(original.columns)].reset_index(drop=True), original.iloc[::-1].reset_index(drop=True)
    )
    for fold in ("A", "B"):
        assert [by_owner.loc[f"{fold}:run:{i}", "reference_state"] for i in range(4)] == [
            "complete_hit",
            "complete_no_hit",
            "complete_hit",
            "complete_hit",
        ]
        assert not by_owner.loc[f"{fold}:run:1", "elsewhere_alternative"]
        assert by_owner.loc[f"{fold}:run:2", "elsewhere_alternative"]
    assert conventional_summary(result, "A")["gains"] == 2
    assert conventional_summary(result, "A")["losses"] == 0
    assert by_owner.loc["A:standard:0", "reference_state"] == "not_assessed"
    assert by_owner.loc["A:reference:0", "reference_state"] == "not_assessed"
    assert by_owner.loc["A:reference:0", "comparison_state"] == "complete_hit"


@pytest.mark.parametrize(
    "corruption",
    [
        "missing_partition",
        "duplicate_partition",
        "missing_owner",
        "duplicate_owner",
        "skipped_appended_reference",
        "assessed_reference_only",
    ],
)
def test_assessment_merge_cannot_complete_with_partial_or_cross_fold_evidence(tmp_path, corruption):
    original, parts, ownership, blocks = assessed_partition_fixture(tmp_path, 4)
    nonempty = next(i for i, (_, table) in enumerate(parts) if not table.empty)
    number, table = parts[nonempty]
    if corruption == "skipped_appended_reference":
        table.loc[table.appended_assignment, "reference_state"] = "not_assessed"
    elif corruption == "assessed_reference_only":
        number, table = next((number, table) for number, table in parts if (~table.appended_assignment).any())
        table.loc[~table.appended_assignment, "reference_state"] = "complete_no_hit"
    if corruption == "missing_partition":
        parts.pop()
    elif corruption == "duplicate_partition":
        parts.append(parts[nonempty])
    elif corruption == "missing_owner":
        parts[nonempty] = (number, table.iloc[1:])
    elif corruption == "duplicate_owner":
        parts[nonempty] = (number, pd.concat([table, table.iloc[:1]], ignore_index=True))
    with pytest.raises(ValueError):
        merge_assessment_rows(original, parts, ownership, blocks)


def test_assessment_cache_uses_accepted_psms_not_discovery_eligibility(tmp_path):
    observations = pd.DataFrame(
        [
            {"run": "r", "scan": 1, "charge": 2, "accepted": True, "arm": "augmented", "sequence": "SHORT"},
            {"run": "r", "scan": 1, "charge": 3, "accepted": True, "arm": "augmented", "sequence": "SHORT"},
            {"run": "r", "scan": 4, "accepted": True, "arm": "augmented", "sequence": "LONGPEPTIDE"},
            {"run": "r", "scan": 2, "accepted": False, "arm": "augmented", "sequence": "REJECTED"},
            {"run": "r", "scan": 3, "accepted": True, "arm": "standard", "sequence": "BASELINE"},
            {"run": "other", "scan": 5, "accepted": True, "arm": "augmented", "sequence": "OTHER"},
        ]
    )
    path = tmp_path / "accepted.parquet"
    observations.to_parquet(path, row_group_size=2, index=False)
    scans = results._cache_scans(path, "r")
    assert scans == {1, 4}


def test_mass_blocks_are_global_contiguous_and_ties_have_stable_owners(tmp_path, monkeypatch):
    rows = [("B:r2:3", 103.0), ("A:r1:1", 100.0), ("C:r3:2", 101.0), ("B:r2:1", 100.0), ("A:r1:4", 104.0)]
    records = [
        {
            "observation_id": owner,
            "neutral_mass": mass,
            "original": json.dumps({"observation_id": owner, "sequence": "PEPTIDEK", "charge": number + 1}),
            "observation": json.dumps({"run": owner, "scan": number + 1, "peak_mz": [mass / 2, mass]}),
            "invalid": json.dumps({"reason": f"Invalid precursor for {owner}"}) if number == 2 else None,
        }
        for number, (owner, mass) in enumerate(rows)
    ]
    queries = pa.Table.from_pylist(records, schema=QUERY_SCHEMA)
    pq.write_table(queries, tmp_path / "queries.parquet", row_group_size=2)
    monkeypatch.setattr(results.relations, "scan_batches", partial(results.relations.scan_batches, batch_size=2))
    output = tmp_path / "assigned.parquet"
    assert publish_mass_blocks(tmp_path / "queries.parquet", output, 2) == 3
    assigned = pq.read_table(output)
    assert list(zip(assigned["observation_id"].to_pylist(), assigned["owner_block"].to_pylist(), strict=True)) == [
        ("A:r1:1", 0),
        ("B:r2:1", 0),
        ("C:r3:2", 1),
        ("B:r2:3", 1),
        ("A:r1:4", 2),
    ]
    assert [len(prepared_query_rows(output, shard, 2)) for shard in range(3)] == [2, 2, 1]
    payload_fields = ("original", "observation", "invalid")
    for name in payload_fields:
        assert pa.types.is_large_string(assigned.schema.field(name).type)
    expected = sorted(records, key=lambda record: (record["neutral_mass"], record["observation_id"]))
    assert [row for shard in range(3) for row in prepared_query_rows(output, shard, 2)] == [
        tuple(record[name] for name in payload_fields) for record in expected
    ]


@pytest.mark.parametrize(
    "corruption",
    [
        "artificial_nterm",
        "shorter_product",
        "false_full_length",
        "foreign_candidate",
        "wrong_interval",
        "wrong_search_offset",
        "changed_sequence",
    ],
)
def test_intact_recovery_requires_complete_parent_and_encoded_interval(corruption, intact_product):
    product = intact_product("MPEPTIDEKPEPTIDEK")
    candidates = pd.DataFrame([{"candidate_id": "an", "protein_id": "an", "sequence": product["sequence"]}])
    validate_candidate_products(pd.DataFrame([product]), candidates)
    changes = {
        "artificial_nterm": {"protein_nterm": True},
        "shorter_product": {
            "sequence": "MPEPTLDEK",
            "parent_end0": 9,
            "search_end0": len(BOUNDARY) + 9,
            "full_length": False,
        },
        "false_full_length": {"full_length": False},
        "foreign_candidate": {"candidate_id": "another"},
        "wrong_interval": {"parent_end0": len(product["sequence"]) - 1},
        "wrong_search_offset": {
            "search_start0": len(BOUNDARY) + 1,
            "search_end0": len(BOUNDARY) + len(product["sequence"]) + 1,
        },
        "changed_sequence": {"sequence": "A" + product["sequence"][1:]},
    }
    with pytest.raises(ValueError):
        validate_candidate_products(pd.DataFrame([product | changes[corruption]]), candidates)
