"""Scientific contracts of the extracted canonical Figure 5 mapping helpers."""

import copy

import numpy as np
import pandas as pd
import pytest
from alphabase.peptide.fragment import create_fragment_mz_dataframe

from alphanovo.constants.search import MASS_UNITS_PER_DA
from experiments.metaproteomics_explorations import mapping_contract as contract
from experiments.metaproteomics_explorations import mapping_evidence as evidence
from experiments.metaproteomics_explorations import mapping_tables as tables


@pytest.fixture
def evidence_row():
    sequence = "PEPTIDEK"
    masses = contract.mass_profile()
    residue_masses = [masses[f"AA_{aa}"] for aa in sequence]
    profile = {"water_mass_units": masses["WATER"], "calculated_mass_tolerance_da": 0.001}
    row = {
        "sample": "run",
        "source": "appended",
        "spectrum": "run.7.7.2",
        "search_arm": "uhgp90",
        "native_scan": 7,
        "charge": 2,
        "norm": sequence,
        "sequence": sequence,
        "mods": "",
        "mod_sites": "",
        "pattern": "PEP(TIDEK)",
        "bond_mask": [True, True, True, False, False, False, False],
        "interval_sequences": ["P", "E", "P", "TIDEK"],
        "interval_mass_units": [*residue_masses[:3], sum(residue_masses[3:])],
        "observed_neutral_mass": 950.0,
        "calculated_neutral_mass": (sum(residue_masses) + masses["WATER"]) / MASS_UNITS_PER_DA,
    }
    return row, profile


@pytest.mark.parametrize("fault", [None, "owner", "boundaries", "mass"])
def test_evidence_contract_retains_exact_native_owner_boundaries_and_mass(evidence_row, fault):
    row, profile = copy.deepcopy(evidence_row)
    if fault == "owner":
        row["native_scan"] = 8
    elif fault == "boundaries":
        row["interval_sequences"] = ["PEP", "T", "I", "DEK"]
    elif fault == "mass":
        row["interval_mass_units"][-1] += 2_000_000
    if fault is None:
        contract.validate_evidence_row(row, "run", profile)
    else:
        with pytest.raises(ValueError):
            contract.validate_evidence_row(row, "run", profile)


@pytest.fixture
def taxonomy_preparation(tmp_path):
    nodes = tmp_path / "nodes.dmp"
    names = tmp_path / "names.dmp"
    taxa = [(1, 1, "no rank"), (2, 1, "superkingdom"), (10, 2, "phylum"), (11, 10, "species"), (12, 10, "species")]
    nodes.write_text("".join(f"{taxid}\t|\t{parent}\t|\t{rank}\t|\n" for taxid, parent, rank in taxa))
    names.write_text("".join(f"{taxid}\t|\tTaxon {taxid}\t|\t\t|\tscientific name\t|\n" for taxid, _, _ in taxa))
    merged = tmp_path / "merged.dmp"
    merged.write_text("111\t|\t11\t|\n")
    deleted = tmp_path / "delnodes.dmp"
    deleted.write_text("222\t|\n")
    return {
        "references": {"nodes": str(nodes), "names": str(names)},
        "auxiliary_taxonomy": {"merged.dmp": str(merged), "delnodes.dmp": str(deleted)},
    }


def test_taxonomy_contract_keeps_merged_known_lca_and_invalid_taxids_distinct(taxonomy_preparation):
    taxonomy, merged, deleted = contract._taxonomy_sources(taxonomy_preparation)
    assert taxonomy.lineage(merged[111]) == (1, 2, 10, 11)
    assert deleted == {222}
    assert taxonomy.lineage(999) is None
    assert contract.result_status(search_complete=False, taxonomy_complete=False, has_hits=True) == (
        "incomplete_search_known_hits"
    )


def test_rank_table_never_promotes_incomplete_known_lca_to_species(taxonomy_preparation):
    table = pd.DataFrame({"norm": ["COMPLETE", "INCOMPLETE"], "taxid": [11, 0], "taxonomy_incomplete": [False, True]})
    result = tables._rank_annotations(table, taxonomy_preparation).set_index("norm")
    assert result.loc["COMPLETE", "species"] == "Taxon 11"
    assert result.loc["COMPLETE", "phylum_taxid"] == 10
    assert result.loc["INCOMPLETE", "source_group"] == "unresolved"
    assert pd.isna(result.loc["INCOMPLETE", "species_taxid"])


def test_measured_annotation_retains_each_peptidoform_on_one_native_scan():
    sequences = ["PEPTIDEK", "MACKRKR"]
    inputs = []
    for sequence in sequences:
        masses = [
            evidence.RESIDUE_MASS_UNITS[aa]
            + (evidence.MODIFICATION_MASS_UNITS[evidence.CARBAMIDOMETHYL_MODIFICATION] if aa == "C" else 0)
            for aa in sequence
        ]
        neutral = (sum(masses) + evidence.WATER_MASS_UNITS) / MASS_UNITS_PER_DA
        inputs.append(
            {
                "sample": "run",
                "source": "appended",
                "search_arm": "uhgp90",
                "native_scan": 7,
                "spectrum": "run.7.7.2",
                "sequence": sequence,
                "norm": sequence,
                "charge": 2,
                "_tmp_mods": "",
                "observed_neutral_mass": neutral,
                "calculated_neutral_mass": neutral,
                "precursor_mz": neutral / 2 + 1.007276,
                "rt": 1.0,
                "protein_start": "1",
            }
        )
    translator = evidence.MSFraggerModificationTranslator(list(evidence.MODIFICATION_MASS_UNITS), 0.0001, {})
    translated = list(evidence.translate_batch(inputs, translator))
    frame = pd.DataFrame(translated).assign(nAA=lambda value: value.sequence.str.len())
    fragments = ["b_z1", "y_z1"]
    measured = create_fragment_mz_dataframe(frame, fragments).to_numpy().ravel()
    measured = np.unique(measured[measured > 0])

    class Reader:
        def __init__(self):
            self.default_index = {"scan=7": 1}

        def get_by_id(self, native_id):
            assert native_id == "scan=7"
            return {
                "id": native_id,
                "ms level": 2,
                "m/z array": measured,
                "intensity array": np.ones_like(measured),
                "precursorList": {"precursor": [{"selectedIonList": {"selectedIon": [{"charge state": 2}]}}]},
            }

    records, reads, peaks = evidence.annotate_batch(translated, Reader(), {7: "scan=7"}, fragments)
    assert reads == 1
    assert peaks == len(measured)
    by_sequence = {row["sequence"]: row for row in records}
    assert set(by_sequence) == set(sequences)
    assert all(all(row["bond_mask"]) for row in records)
    assert by_sequence["MACKRKR"]["mods"] == evidence.CARBAMIDOMETHYL_MODIFICATION
    assert by_sequence["MACKRKR"]["mod_sites"] == "3"


@pytest.fixture
def species_evidence():
    table = pd.DataFrame(
        {
            "norm": ["CANONICAL", "SHARED", "ADDITION", "NEW", "HOMONYM", "AMBIGUOUS"],
            "catalogue": [True, True, False, False, True, False],
            "appended": [False, True, True, True, False, True],
            "species_taxid": pd.array([11, 11, 11, 12, 13, None], dtype="Int64"),
            "species": ["Species A", "Species A", "Species A", "Same name", "Same name", None],
            "uniref_hit": [True] * 6,
            "uhgp90_hit": [True, True, True, False, True, False],
        }
    )
    for rank in tables.isobaric_taxonomy.TAXONOMY_RANKS[:-1]:
        table[rank] = f"common {rank}"
    table["catalogue_only"] = table["catalogue"] & ~table["appended"]
    table["shared_assignments"] = table["catalogue"] & table["appended"]
    table["an_only_species"] = pd.Series(pd.NA, index=table.index, dtype="boolean")
    table["beyond_uhgp90"] = table["uniref_hit"] & ~table["uhgp90_hit"]
    return table


def test_species_counts_partition_peptides_and_do_not_claim_ambiguous_species(species_evidence):
    annotated = species_evidence
    counts = tables.species_counts(annotated).set_index("species_taxid")
    assert counts.loc[
        11, ["catalogue_peptides", "appended_peptides", "shared_assignments_peptides", "total_peptides"]
    ].tolist() == [1, 2, 1, 3]
    assert pd.isna(counts.loc[12, "an_only_detected"])
    assert counts.loc[12, "beyond_uhgp90_peptides"] == 1
    assert counts.loc[13, "species"] == counts.loc[12, "species"]
    assert counts["total_peptides"].sum() == 5, "genus-only evidence cannot establish a new species"
    assert (counts["catalogue_peptides"] + counts["appended_peptides"]).equals(counts["total_peptides"])
    labels = annotated.set_index("norm")
    assert labels["an_only_species"].isna().all()
    assert not labels.loc["ADDITION", "beyond_uhgp90"], "AN contribution and catalogue absence are distinct"


def test_unassessed_baseline_does_not_become_species_absence(species_evidence):
    annotated = species_evidence
    annotated["an_only_species"] = pd.Series(pd.NA, index=annotated.index, dtype="boolean")
    counts = tables.species_counts(annotated).set_index("species_taxid")
    assert counts.index.tolist() == [11, 12, 13]
    assert counts["an_only_detected"].isna().all()
    assert counts["total_peptides"].to_dict() == {11: 3, 12: 1, 13: 1}


def test_duplicate_peptide_taxonomy_is_rejected(species_evidence):
    duplicated = pd.concat([species_evidence, species_evidence.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="exactly one row"):
        tables.species_counts(duplicated)
