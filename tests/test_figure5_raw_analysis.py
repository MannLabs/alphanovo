"""Fresh discovery and pooled validation preserve complete native ownership."""

import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.metaproteomics_explorations import figure5_clustering as clustering
from experiments.metaproteomics_explorations import figure5_screening as discovery
from experiments.metaproteomics_explorations import uhgp_clustering_population as population
from experiments.metaproteomics_explorations import uhgp_clustering_report as clustering_report
from experiments.metaproteomics_explorations import uhgp_clustering_spectra as clustering_spectra


def _owner_frame(path, run, rows):
    frame = pd.DataFrame(rows, columns=["observation_id", "candidate_id", "sequence", "normalized_sequence"])
    frame.to_parquet(path, index=False)
    return {"run": run, "observations": str(path)}


def _statuses(path, rows):
    pd.DataFrame(rows, columns=["observation_id", "candidate_id", "status"]).to_parquet(path, index=False)
    return {"statuses": str(path)}


def test_retention_requires_every_discovery_owner_and_excludes_heldout_evidence(tmp_path):
    runs = [
        _owner_frame(
            tmp_path / "discovery.parquet",
            "discovery",
            [
                ("d1", "shared", "PEPTLDEK", "PEPTIDEK"),
                ("d2", "shared", "PEPTIDEK", "PEPTIDEK"),
                ("d3", "hit", "ACDEFGK", "ACDEFGK"),
                ("d4", "hit", "ACDEFGK", "ACDEFGK"),
                ("d5", "invalid", "MACKRKR", "MACKRKR"),
            ],
        ),
        _owner_frame(tmp_path / "heldout.parquet", "heldout", [("h1", "shared", "PEPTIDEK", "PEPTIDEK")]),
    ]
    screens = {
        "discovery": _statuses(
            tmp_path / "discovery-status.parquet",
            [
                ("d1", "shared", "complete_no_hit"),
                ("d2", "shared", "complete_no_hit"),
                ("d3", "hit", "complete_no_hit"),
                ("d4", "hit", "complete_hit"),
                ("d5", "invalid", "invalid"),
            ],
        ),
        "heldout": _statuses(tmp_path / "heldout-status.parquet", [("h1", "shared", "complete_hit")]),
    }
    selected = discovery.population_candidates(runs, screens, {"discovery"}).set_index("candidate_id")
    assert selected.loc["shared", "retained"]
    assert selected.loc["shared", "observation_count"] == 2
    assert json.loads(selected.loc["shared", "literal_sequences"]) == ["PEPTIDEK", "PEPTLDEK"]
    assert not selected.loc["hit", "retained"]
    assert not selected.loc["invalid", "retained"]
    pooled = discovery.population_candidates(runs, screens, {"discovery", "heldout"}).set_index("candidate_id")
    assert not pooled.loc["shared", "retained"]
    states = pd.read_parquet(screens["discovery"]["statuses"])
    states.loc[0, "status"] = "incomplete"
    partial = _statuses(tmp_path / "partial.parquet", states.to_dict("records"))
    with pytest.raises(ValueError, match="Incomplete"):
        discovery.population_candidates(runs, {**screens, "discovery": partial}, {"discovery"})


def _pooled_row(arm="augmented", *, probability="0.99"):
    supported = ["a|alphanovo_parent"] if arm == "augmented" else []
    return {
        "observation_id": f"pooled_{arm}:run:1",
        "search_name": f"pooled_{arm}",
        "arm": arm,
        "run": "run",
        "scan": 1,
        "charge": 2,
        "spectrum": "run.1.1.2",
        "sequence": "PEPTIDEK",
        "normalized_sequence": "PEPTIDEK",
        "modified_form": "PEPTIDEK/2",
        "target": True,
        "accepted": True,
        "peptide_report_member": False,
        "primary_protein": "reference",
        "psm_report_row": 1,
        "psm_raw": json.dumps({"Probability": probability, "native_score": "123.4"}),
        "protein_ids": json.dumps(["reference", *supported]),
        "appended_protein_ids": json.dumps(supported),
        "appended_assignment": bool(supported),
        "primary_appended_assignment": False,
    }


@pytest.mark.parametrize(
    "case", ["complete", "empty", "probability", "search_owner", "unaccepted", "normalization", "subsequence"]
)
def test_fresh_pooled_projection_keeps_qualifying_native_owners(tmp_path, case):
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
    parent = "PEPTLDEKAAK" if case == "subsequence" else "PEPTLDEK"
    offered = pd.DataFrame({"protein_id": ["a|alphanovo_parent"] * 2, "parent_sequence": [parent] * 2})
    output = tmp_path / "population"
    output.mkdir()
    if case not in {"complete", "empty"}:
        with pytest.raises(ValueError, match=r"qualifying native target|full native parent"):
            clustering._pooled_population(source, offered, output)
        assert not (output / "peptides.parquet").exists()
        return
    counts, totals = clustering._pooled_population(source, offered, output)
    observations = pd.read_parquet(output / "observations.parquet")
    assignments = pd.read_parquet(output / "assignments.parquet")
    peptides = pd.read_parquet(output / "peptides.parquet")
    assert counts == {"AN+": int(not empty), "AN-": int(not empty)}
    assert totals == {"union_norms": int(not empty), "appended_norms": int(not empty)}
    assert pq.read_schema(output / "observations.parquet") == population.OBS_SCHEMA
    assert pq.read_schema(output / "assignments.parquet") == population.ASSIGN_SCHEMA
    assert pq.read_schema(output / "peptides.parquet") == population.PEPTIDE_SCHEMA
    if empty:
        assert observations.empty
        assert assignments.empty
        assert peptides.empty
        return
    assert observations["psm_raw"].tolist() == [row["psm_raw"] for row in rows]
    assert not observations["peptide_report_member"].any()
    assert assignments.iloc[0]["appended_proteins"].tolist() == ["a|alphanovo_parent"]
    assert assignments.iloc[0]["appended_recovery"].tolist() == ["full_length_normalized_only"]
    assert observations.iloc[0]["full_length_appended_normalized"]
    assert not observations.iloc[0]["full_length_appended_literal"]
    assert peptides.iloc[0]["accepted_psms_an_plus"] == peptides.iloc[0]["accepted_psms_an_minus"] == 1
    assert not peptides.iloc[0]["an_plus_exclusive"]
    assert peptides.iloc[0]["incomplete_screening"]
    assert peptides.iloc[0]["baseline_exact_status"] == "not_screened"


@pytest.fixture
def local_omission_evidence():
    norms = ["ACDEFGK", "VCDEFGK"]
    owners = [("a1", norms[0]), ("z1", norms[1]), ("a2", norms[0])]
    loci = pd.DataFrame(
        [
            {
                "norm": norm,
                "locus_id": f"{norm}:locus",
                "valid_link": True,
                "direct_member_assignment": True,
                "interpretable": True,
                "verified_omission": True,
                **{mechanism: mechanism == "local_substitution" for mechanism in clustering_report.MECHANISMS},
            }
            for norm in norms
        ]
    )
    examples = [
        {
            "norm": norm,
            "locus_id": f"{norm}:locus",
            "observation_id": owner,
            "classification": "local_substitution",
            "distinguishes_reference": True,
            "peak_mz": [200.0],
            "local_distinguishing_ions": [{"ions": [{"observed_mz": 200.0}]}],
            "global_status": "complete_no_hit",
        }
        for owner, norm in owners
    ]
    return norms, owners, loci, examples


@pytest.mark.parametrize("other_observation", ["complete_hit", "incomplete"])
def test_publication_example_uses_complete_peptide_evidence_after_shard_merge(
    tmp_path, local_omission_evidence, other_observation
):
    norms, owners, loci, examples = local_omission_evidence
    observations = pd.DataFrame(
        [
            {
                "norm": norm,
                "observation_id": owner,
                "status": other_observation if owner == "a2" else "complete_no_hit",
                "chemical_domain_exhausted": owner != "a2" or other_observation == "complete_hit",
                "witnesses": '[{"protein_id": "reference"}]'
                if owner == "a2" and other_observation == "complete_hit"
                else "[]",
                "chemical_witnesses": "[]",
                "chemical_reference_compatible": False,
                "modification_mediated": False,
                "unmodified_equivalence": False,
                "modified_form_explanation": False,
            }
            for owner, norm in owners
        ]
    )
    examples[-1]["global_status"] = other_observation
    shards = [tmp_path / f"{shard}_examples.jsonl" for shard in range(2)]
    # The earlier norm and the strongest norm share a mechanism and the first shard.
    for path, candidates in zip(shards, [examples[:2], examples[2:]], strict=True):
        path.write_text("".join(json.dumps(candidate) + "\n" for candidate in candidates))
    merged = tmp_path / "examples.jsonl"
    clustering_spectra._merge_examples(shards, merged)
    assert list(clustering_report._read_examples(merged)) == examples
    peptides = pd.DataFrame(index=pd.Index(norms, name="norm"))
    clustering_report._summarize_peptide_evidence(
        actual_owners=dict(owners),
        local=pd.DataFrame(examples)[["norm", "locus_id", "observation_id", "distinguishes_reference"]],
        loci=loci,
        observations=observations,
        output=tmp_path,
        peptides=peptides,
    )
    assert peptides.strongest_claim.to_dict() == {norms[0]: False, norms[1]: True}
    assert (
        clustering_report.select_validation_example(clustering_report._read_examples(merged), peptides) == examples[1]
    )
