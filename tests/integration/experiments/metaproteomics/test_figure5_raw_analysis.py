"""Fresh discovery and pooled validation preserve complete native ownership."""

import json
import resource

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from alphanovo.cli import extend_fasta
from experiments.metaproteomics_explorations import figure5_clustering as clustering
from experiments.metaproteomics_explorations import figure5_screening as discovery
from experiments.metaproteomics_explorations import uhgp_clustering_population as population
from experiments.metaproteomics_explorations import uhgp_clustering_report as clustering_report
from experiments.metaproteomics_explorations import uhgp_clustering_spectra as clustering_spectra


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


def _pooled_row(arm="augmented", *, probability="0.99"):
    appended = arm == "augmented"
    return {
        "observation_id": f"pooled_{arm}:run:1",
        "search_name": f"pooled_{arm}",
        "arm": arm,
        "run": "run",
        "scan": 1,
        "charge": 2,
        "spectrum": "run.1.1.2",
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


@pytest.mark.parametrize(
    ("run", "expected"),
    [
        (None, {"primary", "alternative", "other_hypothesis"}),
        ("run1", {"primary", "alternative", "other_hypothesis"}),
        ("run2", set()),
    ],
)
def test_reference_backcheck_covers_all_accepted_appended_hypotheses(tmp_path, run, expected):
    population = tmp_path / "population"
    population.mkdir()
    common = {
        "run": "run1",
        "scan": 1,
        "arm": "AN+",
        "accepted": True,
        "appended_assignment": True,
    }
    rows = [
        common | {"observation_id": "primary", "norm": "PEPTIDEK"},
        common | {"observation_id": "alternative", "norm": "ACDEFGK", "scan": 2},
        common | {"observation_id": "other_hypothesis", "norm": "EDITPEPK"},
        common | {"observation_id": "reference_only", "norm": "PEPTIDEK", "appended_assignment": False},
        common | {"observation_id": "unaccepted", "norm": "ACDEFGK", "accepted": False},
        common | {"observation_id": "standard", "norm": "ACDEFGK", "arm": "AN-"},
    ]
    pd.DataFrame(rows).to_parquet(population / "observations.parquet", index=False)

    actual = clustering_spectra.accepted_appended_observations(tmp_path, run=run)
    assert set(actual.observation_id) == expected
    projected = clustering_spectra.accepted_appended_observations(tmp_path, columns=["observation_id"], run=run)
    assert list(projected) == ["observation_id"]
    assert set(projected.observation_id) == expected
    if expected:
        assert actual.loc[actual.norm.eq("ACDEFGK"), "observation_id"].tolist() == ["alternative"]
        assert actual.loc[actual.scan.eq(1), "observation_id"].tolist() == ["primary", "other_hypothesis"]


@pytest.fixture
def raw_spectra(tmp_path, monkeypatch):
    schema = pa.schema(
        [
            ("observation_id", pa.string()),
            ("status", pa.string()),
            ("precursor_mz", pa.float64()),
            ("charge", pa.int64()),
            ("peak_mz", pa.list_(pa.float64())),
            ("peak_intensity", pa.list_(pa.float64())),
        ]
    )
    paths = tmp_path / "spectra/raw"
    paths.mkdir(parents=True)
    observations = []
    for run in range(4):
        rows = [
            {
                "observation_id": f"run{run}:{number:03d}",
                "status": "invalid" if run == 1 and number == 0 else "ready",
                "precursor_mz": 500.0 + (number % 28) * 0.5,
                "charge": 2 + number % 2,
                "peak_mz": [100.0 + run + number * 0.1, 250.0 + run, 700.0 + number],
                "peak_intensity": [1000.0 + number, 500.0 + run, 10.0 + run + number],
            }
            for number in range(84 if run < 3 else 0)
        ]
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), paths / f"{run:03d}.parquet", row_group_size=17)
        observations.extend(rows)
    monkeypatch.setattr(clustering_spectra, "inputs_and_settings", lambda _: ({"runs": list(range(4))}, None))
    return tmp_path, observations, schema


@pytest.fixture
def limited_file_descriptors():
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(soft, 64) if soft != resource.RLIM_INFINITY else 64, hard))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


@pytest.mark.usefixtures("limited_file_descriptors")
@pytest.mark.parametrize("block_size", [1, 7, 1000])
def test_mass_blocks_preserve_every_spectrum_and_peak_array_under_file_limit(raw_spectra, block_size):
    root, observations, schema = raw_spectra
    clustering_spectra.owners(root, block_size=block_size)
    inputs = json.loads((root / "spectra/MASS_OWNER_INPUTS.json").read_text())
    expected = sorted(
        observations,
        key=lambda row: (
            (row["precursor_mz"] - clustering_spectra.screen.MASS_PROTON) * row["charge"]
            if row["status"] == "ready"
            else float("inf"),
            row["observation_id"],
        ),
    )
    actual = []
    for block in inputs["blocks"]:
        table = pq.read_table(block["input"])
        assert table.schema == schema
        assert len(table) <= block_size
        actual.extend(table.to_pylist())
    assert actual == expected
    assert inputs["observations"] == len(observations)
    assert inputs["owner_counts"] == [
        len(expected[start : start + block_size]) for start in range(0, len(expected), block_size)
    ]
    assert inputs["states"] == {"ready": len(expected) - 1, "invalid": 1}
