"""Fresh discovery and pooled validation preserve complete native ownership."""

import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from alphanovo.cli import extend_fasta
from experiments.metaproteomics_explorations import figure5_clustering as clustering
from experiments.metaproteomics_explorations import figure5_screening as discovery
from experiments.metaproteomics_explorations import uhgp_clustering_population as population
from experiments.metaproteomics_explorations import uhgp_clustering_report as clustering_report


@pytest.mark.parametrize("reverse", [False, True])
def test_shared_discovery_screen_preserves_bags_chemistry_and_heldout_split(tmp_path, reverse):
    records = [
        ("shared", "ACDEFGHLMNPQRST", "ACDEFGHLMNPQRST", "ACDEFGHLMNPQRST"),
        ("shared", "ACDEFGHIMNPQRST", "ACDEFGHIMNPQRST", "ACDEFGHIMNPQRST"),
        ("bag_hit", "ACDEFGHIMNPQRSN", "ACDEFGHIMNPQRSN", "ACDEF[GHIMNP]QRSN"),
        ("bag_hit", "ACDEFGHIMNPQRSN", "ACDEFGHIMNPQRSN", "ACDEFGHIMNPQRSN"),
        ("deamidated", "PEPTDDEK", "PEPTDDEK", "PEPTDDEK"),
        ("cam", "PEPCIDE", "PEP[Carbamidomethyl@C]IDE", "PEPCIDE"),
        ("novel", "VVVVVVVK", "VVVVVVVK", "VVVVVVVK"),
    ]
    if reverse:
        records.reverse()
    runs, predictions = [], {}
    for run, values in [
        ("discovery", records),
        ("heldout", [("shared", "ACDEFGHIMNPQRST", "ACDEFGHIMNPQRST", "ACDEF[GHIMNP]QRST")]),
    ]:
        frame = pd.DataFrame(values, columns=["candidate_id", "sequence", "modified", "bags"])
        frame["normalized_sequence"] = frame["sequence"].str.replace("L", "I")
        frame[extend_fasta.PREDICTION_COLUMN_PEPTIDE_UNMODIFIED] = frame["sequence"]
        frame[extend_fasta.PREDICTION_COLUMN_PEPTIDE_MODIFIED] = frame["modified"]
        frame[extend_fasta.PREDICTION_COLUMN_BAGS] = frame["bags"]
        frame[extend_fasta.PREDICTION_COLUMN_SCORE] = 0.95
        observations = tmp_path / f"{run}.parquet"
        frame.to_parquet(observations, index=False)
        runs.append({"run": run, "observations": str(observations)})
        predictions[run] = tmp_path / f"{run}.csv"
        frame.to_csv(predictions[run], index=False)
    fasta = {
        "shared_bag": "ACDEFPNMIHGQRST",
        "bag_hit": "ACDEFPNMIHGQRSN",
        "deamidated": "PEPTNNEK",
        "cam": "PEPCGIDE",
    }
    options = extend_fasta.FilterOptions(score_min=0.9)
    selected, stats = discovery.population_candidates(runs, predictions, {"discovery"}, fasta, options, 1)
    selected = selected.set_index("candidate_id")
    assert stats.rows_total == len(records) == selected.observation_count.sum()
    assert (stats.match_exact, stats.match_bag, stats.match_mass_equiv, stats.appended) == (0, 1, 2, 2)
    assert stats.appended == selected.retained.sum()
    assert selected.loc["shared", "retained"]
    assert selected.loc["shared", "observation_count"] == 2
    assert json.loads(selected.loc["shared", "literal_sequences"]) == ["ACDEFGHIMNPQRST", "ACDEFGHLMNPQRST"]
    assert selected.loc["novel", "retained"]
    assert not selected.loc[["bag_hit", "deamidated", "cam"], "retained"].any()
    pooled, pooled_stats = discovery.population_candidates(
        runs, predictions, {"discovery", "heldout"}, fasta, options, 2
    )
    pooled = pooled.set_index("candidate_id")
    assert pooled_stats.rows_total == len(records) + 1 == pooled.observation_count.sum()
    assert pooled_stats.appended == pooled.retained.sum() == 1
    assert not pooled.loc["shared", "retained"]
    assert pooled.loc["shared", "observation_count"] == 3


def _pooled_row(search="augmented", *, probability="0.99", scan=1, appended=None):
    appended = search == "augmented" if appended is None else appended
    return {
        "observation_id": f"pooled_{search}:run:{scan}",
        "search_name": f"pooled_{search}",
        "search": search,
        "run": "run",
        "scan": scan,
        "charge": 2,
        "spectrum": f"run.{scan}.{scan}.2",
        "sequence": "PEPTLDEK",
        "normalized_sequence": "PEPTIDEK",
        "modified_form": "PEPTLDEK/2",
        "target": True,
        "accepted": True,
        "peptide_report_member": False,
        "primary_protein": "a|alphanovo_parent" if appended else "reference",
        "psm_report_row": 1,
        "psm_raw": json.dumps({"Probability": probability}),
        "protein_ids": json.dumps(["a|alphanovo_parent" if appended else "reference"]),
        "appended_assignment": appended,
    }


@pytest.mark.parametrize(
    "case", ["complete", "empty", "probability", "search_owner", "unaccepted", "normalization", "subsequence"]
)
def test_pooled_projection_keeps_qualifying_target_observations(tmp_path, case):
    empty = case == "empty"
    rows = [_pooled_row(probability="0.98" if case == "probability" else "0.99"), _pooled_row("standard")]
    rows[0].update(
        {
            "search_owner": {"search_name": "pooled_standard"},
            "unaccepted": {"accepted": False},
            "normalization": {"normalized_sequence": "OTHERSEQK"},
        }.get(case, {})
    )
    source = tmp_path / "source.parquet"
    table = pa.Table.from_pylist(rows)
    pq.write_table(table.slice(0, 0) if empty else table, source, row_group_size=1)
    parent = "PEPTIDEKAAK" if case == "subsequence" else "PEPTIDEK"
    candidates = pd.DataFrame({"protein_id": ["a|alphanovo_parent", "a|alphanovo_other"], "sequence": [parent, "AAAK"]})
    output = tmp_path / "population"
    output.mkdir()
    if case not in {"complete", "empty", "subsequence"}:
        with pytest.raises(ValueError, match="qualifying target"):
            clustering._pooled_population(source, candidates, output)
        assert not (output / "peptides.parquet").exists()
        return
    counts, totals = clustering._pooled_population(source, candidates, output)
    observations = pd.read_parquet(output / "observations.parquet")
    assignments = pd.read_parquet(output / "assignments.parquet")
    peptides = pd.read_parquet(output / "peptides.parquet")
    assert counts == {"AN+": int(not empty), "AN-": int(not empty)}
    assert totals == {"union_norms": int(not empty), "appended_norms": int(not empty)}
    assert pq.read_schema(output / "observations.parquet") == population.OBSERVATION_SCHEMA
    assert pq.read_schema(output / "assignments.parquet") == population.ASSIGNMENT_SCHEMA
    assert pq.read_schema(output / "peptides.parquet") == population.PEPTIDE_SCHEMA
    if empty:
        assert observations.empty
        assert assignments.empty
        assert peptides.empty
        return
    assert observations["psm_raw"].tolist() == [row["psm_raw"] for row in rows]
    assert not observations["peptide_report_member"].any()
    assert assignments.iloc[0]["appended_proteins"].tolist() == ["a|alphanovo_parent"]
    subsequence = case == "subsequence"
    assert assignments.iloc[0]["appended_recovery"].tolist() == [
        "subsequence" if subsequence else "full_length_normalized_only"
    ]
    assert bool(observations.iloc[0]["full_length_appended_normalized"]) is not subsequence
    assert bool(observations.iloc[0]["appended_subsequence"]) is subsequence
    assert not observations.iloc[0]["full_length_appended_literal"]
    assert peptides.iloc[0]["accepted_psms_an_plus"] == peptides.iloc[0]["accepted_psms_an_minus"] == 1
    assert not peptides.iloc[0]["an_plus_exclusive"]
    assert peptides.iloc[0]["baseline_exact_status"] == "not_screened"


@pytest.mark.parametrize("reference_in_expanded", [False, True])
def test_pooled_projection_gives_reference_matches_precedence(tmp_path, reference_in_expanded):
    rows = [_pooled_row(), _pooled_row("standard", scan=2)]
    if reference_in_expanded:
        rows.append(_pooled_row(scan=3, appended=False))
    source = tmp_path / "source.parquet"
    pq.write_table(pa.Table.from_pylist(rows), source)
    candidates = pd.DataFrame({"protein_id": ["a|alphanovo_parent"], "sequence": ["PEPTIDEK"]})
    output = tmp_path / "population"
    output.mkdir()
    _, totals = clustering._pooled_population(source, candidates, output)
    peptides = pd.read_parquet(output / "peptides.parquet")
    assert bool(peptides.iloc[0]["appended_assignment"]) is not reference_in_expanded
    assert totals["appended_norms"] == int(not reference_in_expanded)


def test_peptide_flags_count_mechanisms_only_on_verified_omissions():
    loci = pd.DataFrame(
        [
            {"norm": "ACDEFGK", "verified_omission": True},
            {"norm": "ACDEFGK", "verified_omission": False},
            {"norm": "VCDEFGK", "verified_omission": False},
        ]
    ).assign(
        valid_link=True,
        direct_member_assignment=True,
        interpretable=True,
        local_substitution=True,
        local_indel=False,
        terminal_missing=False,
    )
    peptides = pd.DataFrame(index=pd.Index(["ACDEFGK", "VCDEFGK", "WCDEFGK"], name="norm"))
    flags = clustering_report.summarize_peptides(peptides, loci)
    assert flags.locus_count.to_dict() == {"ACDEFGK": 2, "VCDEFGK": 1, "WCDEFGK": 0}
    assert flags.valid_cluster_link.to_dict() == {"ACDEFGK": True, "VCDEFGK": True, "WCDEFGK": False}
    assert flags.any_verified_omission.to_dict() == {"ACDEFGK": True, "VCDEFGK": False, "WCDEFGK": False}
    assert not flags.all_verified_omission.any()
    assert flags.any_local_substitution.to_dict() == {"ACDEFGK": True, "VCDEFGK": False, "WCDEFGK": False}
    assert not flags.all_local_substitution.any()
    assert loci.local_substitution.all()
