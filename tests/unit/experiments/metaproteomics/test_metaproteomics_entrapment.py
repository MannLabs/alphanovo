import json
from collections import Counter
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
from pyteomics import fasta

from experiments.entrapment import build
from experiments.entrapment.build import build_shuffled_pairs
from experiments.metaproteomics_explorations.entrapment import estimate_populations, load_hits
from experiments.metaproteomics_explorations.entrapment_controls import (
    AmbiguityScreen,
    _ControlScreen,
    prediction_universe,
    prepare_controls,
    validate_pairs,
    write_interleaved_database,
)


@pytest.mark.parametrize(
    ("pattern", "control", "matches"),
    [
        ("ACDE[FG]HIK", "ACDEGFHIK", True),
        ("ACDE[FG]HLK", "ACDEGFHIK", True),
        ("ACDE[FG]HIK", "GFEDCAHIK", False),
        ("ACDE[FG]HIK", "ACDEGFHIKR", False),
        ("A[CD]E[FG]H[IK]", "ADCEGFHIK", True),
        ("[ACDEFGHIK]", "GFEDCAHIK", True),
        ("[AACDEFGIK]", "GFEDCAHIK", False),
    ],
)
def test_controls_exclude_complete_patterns_even_without_anchors(pattern, control, matches):
    screen = AmbiguityScreen.from_patterns({pattern})
    assert (control in screen.matches({control})) is matches


def test_prediction_exclusion_includes_low_scores_and_every_beam(tmp_path):
    path = tmp_path / "predictions.csv"
    pd.DataFrame(
        {
            "peptide_prediction_detokenized_unmodified": ["ACDEFGHIK", "PEPTAGIDEK", "PEPTGAIDEK"],
            "sequence_with_bags": ["ACDE[FG]HIK", "PEPT[AG]IDEK", "[PEPTGAIDEK]"],
            "score": [0.99, 0.1, -0.7],
            "beam_rank": [0, 5, 9],
        }
    ).to_csv(path, index=False)
    sequences, patterns, scores = prediction_universe([{"prediction": str(path)}], {"ACDEFGHIK"})
    assert sequences == {"ACDEFGHIK", "PEPTAGIDEK", "PEPTGAIDEK"}
    assert patterns == {"ACDE[FG]HIK", "PEPT[AG]IDEK", "[PEPTGAIDEK]"}
    assert scores == {"ACDEFGHIK": 0.99}
    assert AmbiguityScreen.from_patterns(patterns).matches({"PEPTGAIDEK"}) == {"PEPTGAIDEK"}


def test_shuffle_redraw_is_deterministic_and_keeps_all_targets():
    targets = ["ACDEFGHIK", "PEPTAGIDEK"]

    def accept(candidates):
        return set(candidates.values()), {}

    first, _, _ = build_shuffled_pairs(targets, set(targets), accept)
    control = first[0][1]
    patterns = {control[:2] + "[" + control[2:4] + "]" + control[4:]}
    screen = AmbiguityScreen.from_patterns(patterns)

    def reject_compatible(candidates):
        sequences = set(candidates.values())
        return sequences - screen.matches(sequences), {}

    pairs, iterations, dropped = build_shuffled_pairs(targets, set(targets), reject_compatible)
    assert pairs == build_shuffled_pairs(list(reversed(targets)), set(targets), reject_compatible)[0]
    assert not dropped
    assert iterations[0]["rejected_count"] >= 1
    assert control not in dict(pairs).values()
    validate_pairs(set(targets), pairs)
    assert all(Counter(parent) == Counter(shuffle) and parent[-1] == shuffle[-1] for parent, shuffle in pairs)


def test_missing_partner_cannot_shrink_frozen_candidates():
    with pytest.raises(ValueError, match="Every frozen candidate"):
        validate_pairs({"ACDEFGHIK", "PEPTAGIDEK"}, [("ACDEFGHIK", "GFEDCAHIK")])


@pytest.mark.parametrize("pattern", ["[ACDEFGHIK]", "[ACDEFGHI]K"])
def test_fully_unresolved_proposal_prevents_false_control(pattern):
    screen = AmbiguityScreen.from_patterns({pattern})
    assert screen.unshufflable({"ACDEFGHIK", "PEPTAGIDEK"}) == {"ACDEFGHIK"}
    assert not AmbiguityScreen.from_patterns({"ACDE[FG]HIK"}).unshufflable({"ACDEFGHIK"})


@pytest.fixture
def control_inputs(tmp_path):
    source, output = tmp_path / "source", tmp_path / "output"
    (source / "inputs").mkdir(parents=True)
    (output / "inputs").mkdir(parents=True)
    scratch = output / "scratch"
    scratch.mkdir()
    targets = source / "targets.faa"
    targets.write_text(">a|alphanovo_1\nACDEFGHIK\n>a|alphanovo_2\nESDNFPFFER\n>a|alphanovo_3\nINAEHSNIHK\n")
    reference = source / "reference.faa"
    reference.write_text(">ref\nMPEPTIDEK\n")
    predictions = source / "predictions.csv"
    pd.DataFrame(
        {
            "peptide_prediction_detokenized_unmodified": ["ACDEFGHIK", "ESDNFPFFER", "INAEHSNIHK"],
            "sequence_with_bags": ["ACDE[FG]HIK", "[ESDNFPFFER]", "[INAEHSNIH]K"],
            "score": [0.99, 0.99, 0.99],
        }
    ).to_csv(predictions, index=False)
    (source / "inputs" / "COMPLETE.json").write_text(json.dumps({"runs": [{"prediction": str(predictions)}]}))
    config = {
        "source_root": str(source),
        "output_root": str(output),
        "scratch_root": str(scratch),
        "excluded_targets": ["ESDNFPFFER", "INAEHSNIHK"],
        "prepared_controls": None,
        "workers": 1,
    }
    prepared = {
        "candidate_populations": {"pooled": {"targets": str(targets), "retention": str(source / "retention.json")}},
        "common_reference": str(reference),
        "selection": {"min_score": 0.9},
    }
    return config, prepared


def test_only_explicit_exclusions_change_candidates_and_all_predictions_still_exclude(control_inputs):
    config, prepared = control_inputs
    source = Path(prepared["candidate_populations"]["pooled"]["targets"])
    original = source.read_bytes()
    receipt = prepare_controls(config, prepared)
    assert receipt["T_A"] == ["ACDEFGHIK"]
    assert receipt["n_source_target"] == 3
    assert receipt["excluded_targets"] == ["ESDNFPFFER", "INAEHSNIHK"]
    assert receipt["prediction_universe_sequences"] == receipt["prediction_universe_bag_patterns"] == 3
    assert list(fasta.read(receipt["inputs"]["targets"])) == [("a|alphanovo_1", "ACDEFGHIK")]
    assert source.read_bytes() == original
    validate_pairs({"ACDEFGHIK"}, receipt["pairs"])


def test_prepared_controls_require_the_complete_retained_population(control_inputs):
    config, prepared = control_inputs
    receipt = prepare_controls(config, prepared)
    previous = Path(config["output_root"])
    config["output_root"] = str(previous / "resumed")
    (Path(config["output_root"]) / "inputs").mkdir(parents=True)
    config["prepared_controls"] = str(previous / "entrapment_sets.json")
    resumed = prepare_controls(config, prepared)
    assert dict(resumed["pairs"]) == dict(receipt["pairs"])
    assert list(fasta.read(resumed["inputs"]["targets"])) == [("a|alphanovo_1", "ACDEFGHIK")]
    config["output_root"] = str(previous / "incomplete")
    (Path(config["output_root"]) / "inputs").mkdir(parents=True)
    receipt["pairs"] = []
    incomplete = previous / "incomplete_pairs.json"
    incomplete.write_text(json.dumps(receipt))
    config["prepared_controls"] = str(incomplete)
    with pytest.raises(ValueError, match="Every frozen candidate"):
        prepare_controls(config, prepared)


def test_retries_screen_only_new_controls_and_save_accepted_pairs(tmp_path, monkeypatch):
    filtering = Mock(wraps=build._filter_candidates)
    monkeypatch.setattr(build, "_filter_candidates", filtering)
    screen = _ControlScreen(
        {"reference": "MPEPTIDEK"},
        AmbiguityScreen.from_patterns({"PEPT[AG]IDEK"}),
        {"ACDEFGHIK": 0.99, "PEPTAGIDEK": 0.99},
        tmp_path,
        1,
    )
    first = {"ACDEFGHIK": "GFEDCAHIK", "PEPTAGIDEK": "PEPTGAIDEK"}
    assert screen(first)[0] == {"GFEDCAHIK"}
    second = {"ACDEFGHIK": "GFEDCAHIK", "PEPTAGIDEK": "GATPEPIDEK"}
    assert screen(second)[0] == {"GFEDCAHIK", "GATPEPIDEK"}
    assert screen(second)[0] == {"GFEDCAHIK", "GATPEPIDEK"}
    assert [call.args[0] for call in filtering.call_args_list] == [["GFEDCAHIK"], ["GATPEPIDEK"]]
    checkpoint = json.loads((tmp_path / "accepted_pairs.json").read_text())
    assert dict(checkpoint["pairs"]) == second
    assert checkpoint["unpaired_targets"] == []


@pytest.mark.parametrize("control", ["GFEDCAHIK", "IHGFEDCAK"])
def test_database_interleaves_controls_and_uses_shared_decoy_exclusions(tmp_path, control):
    target = tmp_path / "targets.faa"
    reference = tmp_path / "reference.faa"
    database = tmp_path / "search.faa"
    target.write_text(">a|alphanovo_pooled_ACDEFGHIK\nACDEFGHIK\n")
    reference.write_text(">reference\nMPEPTIDEK\n>rev_reference\nKEDITPEPM\n")
    write_interleaved_database(target, reference, [("ACDEFGHIK", control)], database)
    records = list(fasta.read(str(database)))
    assert records[:2] == [("reference", "MPEPTIDEK"), ("rev_reference", "KEDITPEPM")]
    assert records[2:4] == [
        ("a|alphanovo_pooled_ACDEFGHIK", "ACDEFGHIK"),
        ("a|entrap_pooled_ACDEFGHIK", control),
    ]
    if control == "IHGFEDCAK":
        assert len(records) == 4
    else:
        assert records[4:] == [
            ("rev_a|alphanovo_pooled_ACDEFGHIK", "IHGFEDCAK"),
            ("rev_a|entrap_pooled_ACDEFGHIK", control[-2::-1] + control[-1]),
        ]


@pytest.fixture
def panel():
    return {
        "target": "pooled",
        "entrap": "shuffled",
        "T_A": ["ACDEFGHIK", "PEPTAGIDEK", "A" * 29 + "GK"],
        "E_A": ["GFEDCAHIK", "GATPEPIDEK", "G" + "A" * 29 + "K"],
        "pairs": [
            ("ACDEFGHIK", "GFEDCAHIK"),
            ("PEPTAGIDEK", "GATPEPIDEK"),
            ("A" * 29 + "GK", "G" + "A" * 29 + "K"),
        ],
    }


@pytest.fixture
def hits(tmp_path):
    path = tmp_path / "psm.tsv"
    rows = [
        ("run1.1.1.2", "ACDEFGHLK", 0.99, "a|alphanovo_1", ""),
        ("run2.2.2.3", "ACDEFGHIK", 0.99, "a|alphanovo_1", "rev_a|alphanovo_1"),
        ("run1.3.3.2", "GFEDCAHIK", 0.99, "a|entrap_1", ""),
        ("run2.4.4.2", "GATPEPIDEK", 0.98, "a|entrap_2", ""),
        ("run1.5.5.2", "PEPTAGIDEK", 0.999, "a|alphanovo_2", "sp|reference"),
        ("run1.6.6.2", "PEPTAGIDEK", 0.999, "rev_a|entrap_2", ""),
        ("run1.7.7.2", "ACDEFGHIKR", 0.999, "a|alphanovo_3", ""),
        ("run1.8.8.2", "A" * 29 + "GK", 0.999, "a|alphanovo_3", ""),
    ]
    pd.DataFrame(rows, columns=["Spectrum", "Peptide", "Probability", "Protein", "Mapped Proteins"]).to_csv(
        path, sep="\t", index=False
    )
    return load_hits(path, {"run1", "run2", "run3"})


def test_counts_whole_peptides_once_and_keeps_probability_ties(panel, hits):
    pooled, by_run = estimate_populations(panel, hits, 0.01, ["run1", "run2", "run3"], 30)
    before, after = pooled
    assert (before["N_T"], before["N_E"], before["N_E_without_T"], before["N_E_over_T"]) == (1, 2, 1, 0)
    assert before["combined"] == pytest.approx(400 / 3)
    assert (after["N_T"], after["N_E"], after["N_E_over_T"]) == (1, 1, 0)
    assert {row["run"] for row in by_run} == {"run1", "run2", "run3"}
    assert sum(row["N_T"] for row in by_run if row["evidence_filter"] == "accept_list") == 2
    assert all(row["N_T"] == row["N_E"] == 0 for row in by_run if row["run"] == "run3")
