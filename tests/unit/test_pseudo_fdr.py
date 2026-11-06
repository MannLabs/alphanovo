from unittest.mock import Mock, create_autospec

import pandas as pd
import pytest
from omegaconf import OmegaConf

from alphanovo.cli import pseudo_fdr
from alphanovo.utils.fasta_mapping import parse_fasta
from alphanovo.utils.metrics import MassRecallAtFDR


@pytest.mark.parametrize(
    ("matches", "scores", "fdr", "threshold", "recall"),
    [
        ([True] * 19 + [False], list(range(20, 0, -1)), 0.05, 1, 0.95),
        ([False] + [True] * 19, list(range(20, 0, -1)), 0.05, 1, 0.95),
        ([True, False], [0.9, 0.9], 0.05, float("inf"), 0),
        ([False, True], [0.9, 0.9], 0.05, float("inf"), 0),
        ([False], [1.0], 0.05, float("inf"), 0),
        ([True, True], [1.0, 1.0], 0.05, 1.0, 1.0),
        ([True, False], [0.9, 0.8], 0, 0.9, 0.5),
        ([True, False], [0.9, 0.8], 0.5, 0.8, 0.5),
        ([False], [-0.2], 1, -0.2, 0),
    ],
)
def test_inclusive_cutoff(matches, scores, fdr, threshold, recall, alphabet, encode_peptides):
    """Preserve mass matching and evaluate only inclusive score boundaries."""
    targets = encode_peptides(["PEPTIDE"] * len(matches))
    predictions = encode_peptides(["PEPTIDE" if match else "AAAAAAA" for match in matches])
    metric = MassRecallAtFDR(alphabet, fdr=fdr)
    peptide_matches = metric.get_peptide_matches(targets, predictions)
    assert peptide_matches == matches
    assert metric.find_recall_at_fdr(peptide_matches, scores) == pytest.approx((recall, threshold))
    assert metric.find_recall_at_fdr([], []) == (0, float("inf"))
    with pytest.raises(ValueError, match="finite"):
        metric.find_recall_at_fdr(matches, [float("nan")] * len(matches))


@pytest.mark.parametrize("fdr", [-0.1, 1.1, float("nan")])
def test_invalid_fdr_fails(alphabet, fdr):
    """Reject invalid FDR settings before matching or running a search."""
    with pytest.raises(ValueError, match="FDR must be between zero and one"):
        MassRecallAtFDR(alphabet, fdr=fdr)


@pytest.fixture
def pseudo_fdr_config(tmp_path, alphabet):
    """Share one CSV across acquisitions, with modified, wrong and missing labels."""
    predictions, report = tmp_path / "predictions.csv", tmp_path / "psm.tsv"
    frames = []
    for name, scores in {"run.a": [0.9] * 19 + [0.8], "run.b": [0.8, 1.0], "run.c": [1.0]}.items():
        frame = pd.DataFrame({"spec_idx": range(1, len(scores) + 1), "score": scores})
        frame["source_file"] = f"{name}.hdf"
        frame["beam_rank"] = 0
        frame["peptide_prediction"] = [alphabet.encode("PEPTIDEM", "Oxidation@M", "8")] * len(scores)
        frame["peptide_prediction_detokenized_unmodified"] = "PEPTIDEM"
        frame["peptide_prediction_detokenized"] = "PEPTIDEM[Oxidation@M]"
        frame["sequence_with_bags"] = "PEPTIDEM"
        frames.append(frame)
    pd.concat([*frames, frames[0].iloc[[0]].assign(beam_rank=1, score=1)]).to_csv(predictions, index=False)
    rows = [("run.a", scan, "8M(15.9949)", 0.99, "rev_ref") for scan in range(1, 20)]
    rows += [rows[0], ("run.a", 20, "", 0.98, "ref"), ("run.b", 1, "", 0.99, "ref"), ("run.c", 1, "", 1, "rev_ref")]
    pd.DataFrame(
        [
            (
                f"{name}.{scan}.{scan}.2",
                "PEPTLDEM",
                mods,
                probability,
                name == "run.c",
                protein,
                "ref" if name == "run.a" else "",
            )
            for name, scan, mods, probability, protein in rows
        ],
        columns=[
            "Spectrum",
            "Peptide",
            "Assigned Modifications",
            "Probability",
            "Is Decoy",
            "Protein",
            "Mapped Proteins",
        ],
    ).to_csv(report, sep="\t", index=False)
    config = OmegaConf.create(
        {
            "paths": {"output_dir": str(tmp_path / "output")},
            "psm_reports": [str(report)],
            "acquisitions": {
                name: {"predictions": str(predictions), "source_file": f"{name}.hdf"}
                for name in ("run.a", "run.b", "run.c")
            },
            "groups": {"a": ["run.a"], "b": ["run.b"], "c": ["run.c"]},
        }
    )
    return config, tmp_path / "pseudo_fdr.yaml"


def test_labels_use_decoy_status_without_protein_annotations(pseudo_fdr_config, alphabet):
    """Select accepted target labels independently of protein annotations."""
    config, _ = pseudo_fdr_config
    report = config.psm_reports[0]
    frame = pd.read_csv(report, sep="\t", keep_default_na=False).drop(columns=["Protein", "Mapped Proteins"])
    frame.to_csv(report, sep="\t", index=False)
    labels = pseudo_fdr._read_labels(config.psm_reports, alphabet)
    assert labels.groupby("raw_name").size().to_dict() == {"run.a": 19, "run.b": 1}


@pytest.fixture
def pseudo_fdr_fasta_config(pseudo_fdr_config, alphabet):
    """Add unlabelled peptides spanning cutoffs and the existing FASTA filters."""
    config, path = pseudo_fdr_config
    reference = path.with_name("reference.fasta")
    reference.write_text(">sp|REF|REFERENCE\nPEPTLDEMPPPPPPPPKACDEFGQK\n")
    candidates = pd.DataFrame(
        [
            ("run.a.hdf", 21, 0.9, "ACDEFGHIK"),
            ("run.a.hdf", 22, 0.9, "ACDEFGHLK"),
            ("run.a.hdf", 23, 0.1, "GGGGGGGGK"),
            ("run.a.hdf", 24, 0.9, "PPPPPPPPK"),
            ("run.a.hdf", 25, 0.9, "ACDEFGAGK"),
            ("run.a.hdf", 26, 0.8, "VVVVVVVVK"),
            ("run.a.hdf", 27, 0.9, "KLMNPQRST"),
            ("run.b.hdf", 3, 0.9, "FFFFFFFFK"),
            ("run.c.hdf", 2, 1.0, "TTTTTTTTK"),
        ],
        columns=["source_file", "spec_idx", "score", "peptide_prediction_detokenized_unmodified"],
    )
    sequences = candidates.peptide_prediction_detokenized_unmodified
    candidates["peptide_prediction"] = [alphabet.encode(sequence, "", "") for sequence in sequences]
    candidates["peptide_prediction_detokenized"] = sequences
    candidates["sequence_with_bags"] = sequences.replace({"KLMNPQRST": "KLMN[PQ]RST"})
    candidates["beam_rank"] = 0
    predictions = config.acquisitions["run.a"].predictions
    pd.concat([pd.read_csv(predictions), candidates], ignore_index=True).to_csv(predictions, index=False)
    config.extend_fasta = {"reference_fastas": [str(reference)], "options": {}, "workers": 1}
    return config, path


@pytest.mark.parametrize(("filtering", "count"), [("pooled", 23), ("group", 19)])
@pytest.mark.parametrize("search", [False, True])
@pytest.mark.parametrize("shared_file", [False, True])
def test_pseudo_fdr_groups_and_search(pseudo_fdr_config, monkeypatch, filtering, count, search, shared_file):
    """Reuse file reads and peptide matches while applying pooled or group cutoffs."""
    config, path = pseudo_fdr_config
    config.filtering = filtering
    if not shared_file:
        predictions = pd.read_csv(config.acquisitions["run.a"].predictions)
        for name, source in config.acquisitions.items():
            destination = path.with_name(f"{name}.csv")
            predictions[predictions.source_file == source.source_file].to_csv(destination, index=False)
            source.predictions = str(destination)
    submit, worker = Mock(), Mock()
    monkeypatch.setattr(pseudo_fdr, "submit_stages", submit)
    monkeypatch.setattr(pseudo_fdr, "run_dda_search", worker)
    reader = Mock(wraps=pd.read_csv)
    matcher = create_autospec(MassRecallAtFDR.get_peptide_matches, side_effect=MassRecallAtFDR.get_peptide_matches)
    monkeypatch.setattr(pd, "read_csv", reader)
    monkeypatch.setattr(MassRecallAtFDR, "get_peptide_matches", matcher)
    if search:
        search_path = path.with_name("search.yaml")
        OmegaConf.save(
            OmegaConf.create({"paths": {"output_dir": "search", "scratch_root": None}, "workflow": {}}), search_path
        )
        config.search = str(search_path)
    OmegaConf.save(config, path)
    pseudo_fdr.main(path)
    if search:
        submitted, steps, calls, _ = submit.call_args.args
        assert steps == (pseudo_fdr.DDASearchStep.SEARCH,)
        function, arguments = calls["search"]
        function(submitted, *arguments)
        worker.assert_called_once_with(submitted.search, scratch_root=None)
    else:
        submit.assert_not_called()
        worker.assert_not_called()
    assert reader.call_count == len({source.predictions for source in config.acquisitions.values()}) + len(
        config.psm_reports
    )
    matcher.assert_called_once()
    assert len(matcher.call_args.args[1]) == 20
    accepted = pd.read_csv(f"{config.paths.output_dir}/accepted_predictions.csv")
    summary = pd.read_csv(f"{config.paths.output_dir}/thresholds.csv", index_col="group")
    assert len(accepted) == count
    assert accepted.beam_rank.eq(0).all()
    assert set(accepted.raw_name) == ({"run.a", "run.b", "run.c"} if filtering == "pooled" else {"run.a"})
    assert summary.threshold.tolist() == [0.8, 0.9, float("inf"), float("inf")]
    assert summary.status.tolist() == ["ok", "ok", "no_valid_cutoff", "no_labels"]
    assert summary.labelled["pooled"] == summary.accepted_labelled["pooled"] == 20
    assert summary.accepted_unlabelled["pooled"] == 3
    assert summary.agreement["pooled"] == 0.95


@pytest.mark.parametrize(
    ("filtering", "fdr", "full_coverage", "score_offset", "expected"),
    [
        ("pooled", 0.05, False, 0, {"ACDEFGHIK", "VVVVVVVVK", "KIMNPQRST", "FFFFFFFFK", "TTTTTTTTK"}),
        ("group", 0.05, False, 0, {"ACDEFGHIK", "KIMNPQRST"}),
        ("group", 0.05, True, 0, {"ACDEFGHIK"}),
        ("pooled", 0, False, 0, {"ACDEFGHIK", "KIMNPQRST", "FFFFFFFFK", "TTTTTTTTK"}),
        ("group", 0.05, False, -1, {"ACDEFGHIK", "KIMNPQRST"}),
    ],
)
def test_pseudo_fdr_extends_one_fasta(pseudo_fdr_fasta_config, filtering, fdr, full_coverage, score_offset, expected):
    """Append the accepted union after reference matching, I/L deduplication and coverage filtering."""
    config, path = pseudo_fdr_fasta_config
    config.filtering = filtering
    config.fdr = fdr
    config.extend_fasta.options.require_full_coverage = full_coverage
    if score_offset:
        prediction_path = config.acquisitions["run.a"].predictions
        predictions = pd.read_csv(prediction_path)
        predictions["score"] += score_offset
        predictions.to_csv(prediction_path, index=False)
    OmegaConf.save(config, path)
    pseudo_fdr.main(path)
    reference = parse_fasta(config.extend_fasta.reference_fastas[0])
    extended = parse_fasta(f"{config.paths.output_dir}/extended.fasta")
    assert {header: extended[header] for header in reference} == reference
    appended = [sequence for header, sequence in extended.items() if header.startswith("a|alphanovo_")]
    assert len(appended) == len(expected)
    assert set(appended) == expected


@pytest.mark.parametrize(
    ("invalid_input", "message"),
    [("label", "not a one-to-one merge"), ("group", "partition"), ("unknown_residue", "Unsupported peptide label")],
)
def test_invalid_labels_and_groups_fail(pseudo_fdr_config, invalid_input, message):
    """Reject ambiguous or unsupported labels and overlapping acquisition groups."""
    config, path = pseudo_fdr_config
    if invalid_input == "group":
        config.groups.b.append("run.a")
    else:
        labels = pd.read_csv(config.psm_reports[0], sep="\t", keep_default_na=False)
        if invalid_input == "unknown_residue":
            labels["Peptide"] = "PEPTXDEM"
        else:
            labels = pd.concat([labels, labels.iloc[[0]].assign(Peptide="AAAAAAAA")])
        labels.to_csv(config.psm_reports[0], sep="\t", index=False)
    OmegaConf.save(config, path)
    with pytest.raises(ValueError, match=message):
        pseudo_fdr.main(path)


@pytest.mark.parametrize("empty_input", ["report", "predictions", "rejected_report"])
def test_empty_input_accepts_nothing(pseudo_fdr_fasta_config, empty_input):
    """Missing accepted labels or predictions produce no accepted predictions."""
    config, path = pseudo_fdr_fasta_config
    source, separator = config.psm_reports[0], "\t"
    if empty_input == "predictions":
        source, separator = config.acquisitions["run.a"].predictions, ","
    frame = pd.read_csv(source, sep=separator)
    if empty_input == "rejected_report":
        frame["Probability"] = 0.98
    else:
        frame = frame.head(0)
    frame.to_csv(source, sep=separator, index=False)
    OmegaConf.save(config, path)
    pseudo_fdr.main(path)
    assert pd.read_csv(f"{config.paths.output_dir}/accepted_predictions.csv").empty
    assert parse_fasta(f"{config.paths.output_dir}/extended.fasta") == parse_fasta(
        config.extend_fasta.reference_fastas[0]
    )
