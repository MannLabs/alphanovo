"""Build shuffled controls for an existing metaproteomic candidate set.

Every original prediction, at every score and beam, excludes its literal
sequence, mass-equivalent alternatives and complete ambiguity patterns from
the controls. Every bag pattern is checked by its residue composition and
resolved positions, including patterns without a usable anchor.
"""

import shutil
from collections import Counter, defaultdict
from pathlib import Path

from loguru import logger
from pyteomics import fasta

from alphanovo.cli import dda_search, extend_fasta
from alphanovo.constants.search import DECOY_PREFIX
from alphanovo.utils.anchor_bag_matcher import parse_pattern
from alphanovo.utils.data import PREDICTION_COLUMN_BAGS, PREDICTION_COLUMN_PEPTIDE_UNMODIFIED, PREDICTION_COLUMN_SCORE
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.entrapment import build
from experiments.metaproteomics_explorations.figure5_inputs import read_json, write_json


def _whole_pattern_match(elements: list[str | Counter], sequence: str) -> bool:
    offset = 0
    for element in elements:
        length = len(element) if isinstance(element, str) else element.total()
        piece = sequence[offset : offset + length]
        if (piece if isinstance(element, str) else Counter(piece)) != element:
            return False
        offset += length
    return offset == len(sequence)


def _group_patterns(patterns: set[str]) -> dict[str, list[list[str | Counter]]]:
    """Group complete patterns by composition, which every matching sequence must share."""
    grouped = defaultdict(list)
    for original in sorted(patterns):
        pattern = normalize_peptide_sequence(original)
        sequence = pattern.replace("[", "").replace("]", "")
        grouped["".join(sorted(sequence))].append(parse_pattern(pattern))
    return dict(grouped)


def _matching_patterns(sequences: set[str], patterns: dict) -> set[str]:
    return {
        sequence
        for sequence in sequences
        if any(_whole_pattern_match(elements, sequence) for elements in patterns.get("".join(sorted(sequence)), ()))
    }


def prediction_universe(runs: list[dict], targets: set[str]) -> tuple[set[str], set[str], dict[str, float]]:
    """Read all scores and beams, without the candidate selection filters.

    Parameters
    ----------
    runs : list of dict
        Acquisition records with original ``prediction`` CSV paths.
    targets : set of str
        Existing normalized candidate sequences, whose best scores are retained.

    Returns
    -------
    tuple
        Every proposed sequence, every proposed bag pattern, and candidate scores.
    """
    sequences: set[str] = set()
    patterns: set[str] = set()
    scores: dict[str, float] = {}
    columns = [PREDICTION_COLUMN_PEPTIDE_UNMODIFIED, PREDICTION_COLUMN_BAGS, PREDICTION_COLUMN_SCORE]
    for frame in build.prediction_frames([Path(run["prediction"]) for run in runs], columns):
        normalized = frame[PREDICTION_COLUMN_PEPTIDE_UNMODIFIED]
        sequences.update(normalized.dropna())
        bags = frame[PREDICTION_COLUMN_BAGS].dropna().astype(str).str.strip().str.upper()
        patterns.update(bags[bags.str.contains("[", regex=False)].map(normalize_peptide_sequence))
        selected = frame.loc[normalized.isin(targets)]
        for sequence, score in (
            selected.groupby(PREDICTION_COLUMN_PEPTIDE_UNMODIFIED)[PREDICTION_COLUMN_SCORE].max().items()
        ):
            scores[sequence] = max(scores.get(sequence, float("-inf")), float(score))
    if targets - scores.keys():
        raise ValueError("Frozen candidates lack scores in the original predictions")
    return sequences, patterns, scores


def prepare_controls(config: dict, prepared: dict) -> dict:
    """Construct controls and keep the candidates that received one.

    Parameters
    ----------
    config : dict
        Source, output, scratch and preparation resources.
    prepared : dict
        Existing pooled search preparation record.

    Returns
    -------
    dict
        Complete pairing and screening receipt.
    """
    root = Path(config["paths"]["output_dir"])
    source = Path(config["source_root"])
    original = prepared["candidate_populations"]["pooled"]
    records = list(fasta.read(original["targets"]))
    source_targets = {normalize_peptide_sequence(sequence) for _, sequence in records}
    if len(source_targets) != len(records):
        raise ValueError("Frozen candidate FASTA contains repeated I/L-equivalent sequences")
    runs = read_json(source / "inputs" / "COMPLETE.json")["runs"]
    universe, patterns, scores = prediction_universe(runs, source_targets)
    ambiguity = _group_patterns(patterns)
    logger.info("Screening against {} proposed sequences and {} bag patterns", len(universe), len(patterns))
    reference = extend_fasta.load_reference_fasta([Path(prepared["common_reference"])])

    def screen(candidates: list[tuple[str, str]]) -> tuple[set[str], dict]:
        rejected = _matching_patterns({sequence for _, sequence in candidates}, ambiguity)
        remaining = [(target, sequence) for target, sequence in candidates if sequence not in rejected]
        record = {"ambiguity_rejected": len(rejected)}
        if not remaining:
            return set(), record
        result = build.filter_candidates(
            [sequence for _, sequence in remaining],
            [scores[target] for target, _ in remaining],
            reference,
            Path(config["scratch_root"]) / "shuffle_candidates.csv",
            workers=config["workflow"]["stages"]["prepare"]["cpus_per_task"],
        )
        return set(result.novel_peptides), {**record, **build.result_receipt(result)}

    pairs, iterations, dropped = build.build_shuffled_pairs(sorted(source_targets), universe, screen)
    targets = {parent for parent, _ in pairs}
    target_path = root / "inputs" / "targets.faa"
    with target_path.open("x") as handle:
        fasta.write(
            ((header, sequence) for header, sequence in records if normalize_peptide_sequence(sequence) in targets),
            output=handle,
        )
    receipt = {
        "target": "pooled",
        "entrap": "shuffled",
        "r": len(pairs) / len(targets),
        "n_target": len(targets),
        "n_source_target": len(source_targets),
        "dropped_unshufflable_targets": dropped,
        "n_entrap": len(pairs),
        "T_A": [parent for parent, _ in pairs],
        "E_A": [control for _, control in pairs],
        "pairs": pairs,
        "shuffle_seed": build.SHUFFLED_SEED,
        "target_universe_screen": build.universe_screen_receipt(),
        "inputs": {
            "targets": str(target_path),
            "source_targets": original["targets"],
            "retention": original["retention"],
            "reference": prepared["common_reference"],
            "predictions": [run["prediction"] for run in runs],
        },
        "prediction_universe_sequences": len(universe),
        "prediction_universe_bag_patterns": len(patterns),
        "selection": prepared["selection"],
        "shuffle_filter_iterations": iterations,
    }
    write_json(root / "entrapment_sets.json", receipt)
    return receipt


def write_interleaved_database(source_targets: Path, reference_decoys: Path, pairs: list, destination: Path) -> None:
    """Place each candidate beside its control, followed by their search decoys.

    Parameters
    ----------
    source_targets : pathlib.Path
        Frozen candidate FASTA, preserving the original headers and order.
    reference_decoys : pathlib.Path
        Existing reference target/decoy FASTA, copied unchanged.
    pairs : list of tuple
        Complete candidate/control pairing.
    destination : pathlib.Path
        New search database. Temporary appended FASTAs are written beside it.
    """
    records = list(fasta.read(str(source_targets)))
    controls = dict(pairs)
    appended = destination.with_name("appended.faa")
    with appended.open("x") as handle:
        for header, sequence in records:
            control = controls[normalize_peptide_sequence(sequence)]
            handle.write(f">{header}\n{sequence}\n>a|entrap_pooled_{sequence}\n{control}\n")
    decoys = destination.with_name("appended_target_decoy.faa")
    dda_search.prepare_target_decoys(appended, decoys)
    appended_records = dict(fasta.read(str(decoys)))
    with destination.open("xb") as output, reference_decoys.open("rb") as reference:
        shutil.copyfileobj(reference, output, 8 * 1024 * 1024)
        output.write(b"\n")
        for header, sequence in records:
            control_header = f"a|entrap_pooled_{sequence}"
            for accession in (header, control_header, f"{DECOY_PREFIX}{header}", f"{DECOY_PREFIX}{control_header}"):
                if accession in appended_records:
                    output.write(f">{accession}\n{appended_records[accession]}\n".encode())
