"""Build shuffled controls for an existing metaproteomic candidate set.

Every original prediction, at every score and beam, excludes its literal
sequence, mass-equivalent alternatives and complete ambiguity patterns from
the controls. Patterns without a usable seed are checked by their residue
composition and resolved positions instead of being skipped.
"""

import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from loguru import logger
from pyteomics import fasta

from alphanovo.cli import dda_search, extend_fasta
from alphanovo.constants.search import DECOY_PREFIX
from alphanovo.utils.anchor_bag_matcher import is_searchable_pattern, parse_pattern
from alphanovo.utils.data import PREDICTION_COLUMN_BAGS, PREDICTION_COLUMN_PEPTIDE_UNMODIFIED, PREDICTION_COLUMN_SCORE
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.entrapment import build
from experiments.metaproteomics_explorations.figure5_inputs import read_json, write_json
from experiments.metaproteomics_explorations.prepared_bag_mapping import PreparedBagIndex


def _whole_pattern_match(elements: list[str | Counter], sequence: str) -> bool:
    offset = 0
    for element in elements:
        length = len(element) if isinstance(element, str) else element.total()
        piece = sequence[offset : offset + length]
        if (piece if isinstance(element, str) else Counter(piece)) != element:
            return False
        offset += length
    return offset == len(sequence)


@dataclass
class AmbiguityScreen:
    """Match complete control sequences against all proposed ambiguity patterns.

    Parameters
    ----------
    index : PreparedBagIndex
        Shared matcher for patterns with a usable anchor.
    lengths : dict of int to int
        Full sequence length for each indexed pattern.
    unseeded : dict
        Remaining parsed patterns, indexed by normalized residue composition.
    """

    index: PreparedBagIndex
    lengths: dict[int, int]
    unseeded: dict[str, list[list[str | Counter]]]

    @classmethod
    def from_patterns(cls, patterns: set[str]) -> "AmbiguityScreen":
        """Compile all patterns, retaining checks for those without usable anchors.

        Parameters
        ----------
        patterns : set of str
            Bag representations from the complete unselected predictions.

        Returns
        -------
        AmbiguityScreen
            Reusable complete-sequence matcher.
        """
        indexed = []
        lengths = {}
        unseeded = defaultdict(list)
        for pattern_id, original in enumerate(sorted(patterns)):
            pattern = normalize_peptide_sequence(original)
            elements = parse_pattern(pattern)
            sequence = pattern.replace("[", "").replace("]", "")
            if is_searchable_pattern(pattern):
                indexed.append((pattern_id, pattern))
                lengths[pattern_id] = len(sequence)
            else:
                unseeded["".join(sorted(sequence))].append(elements)
        return cls(PreparedBagIndex.build(indexed), lengths, dict(unseeded))

    def matches(self, sequences: set[str]) -> set[str]:
        """Return controls compatible with any complete proposed pattern.

        Parameters
        ----------
        sequences : set of str
            I/L-normalized shuffled sequences.

        Returns
        -------
        set of str
            Controls to reject, including matches to patterns lacking anchors.
        """
        rejected = set()
        for pattern_id, sequence in self.index.iter_hits({sequence: sequence for sequence in sorted(sequences)}):
            if self.lengths[pattern_id] == len(sequence):
                rejected.add(sequence)
        for sequence in sequences - rejected:
            patterns = self.unseeded.get("".join(sorted(sequence)), ())
            if any(_whole_pattern_match(elements, sequence) for elements in patterns):
                rejected.add(sequence)
        return rejected

    def unshufflable(self, targets: set[str]) -> set[str]:
        """Find parents whose proposed bags permit every possible shuffle.

        Parameters
        ----------
        targets : set of str
            I/L-normalized parents with a fixed C-terminal residue.

        Returns
        -------
        set of str
            Parents explained by a completely unordered pattern, or an
            unordered prefix followed only by the fixed C-terminal residue.
        """
        blocked = set()
        for target in targets:
            for elements in self.unseeded.get("".join(sorted(target)), ()):
                whole_bag = len(elements) == 1 and isinstance(elements[0], Counter)
                fixed_tail = len(elements) == 2 and isinstance(elements[0], Counter) and elements[1] == target[-1]
                if whole_bag or fixed_tail:
                    blocked.add(target)
                    break
        return blocked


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
    for run in runs:
        logger.info("Reading all predictions from {}", run["prediction"])
        for frame in pd.read_csv(run["prediction"], usecols=columns, chunksize=100_000):
            normalized = frame[PREDICTION_COLUMN_PEPTIDE_UNMODIFIED].dropna().astype(str).str.strip().str.upper()
            normalized = normalized.map(normalize_peptide_sequence)
            sequences.update(normalized)
            bags = frame[PREDICTION_COLUMN_BAGS].dropna().astype(str).str.strip().str.upper()
            patterns.update(bags[bags.str.contains("[", regex=False)].map(normalize_peptide_sequence))
            selected = normalized[normalized.isin(targets)]
            best = (
                frame.loc[selected.index].assign(sequence=selected).groupby("sequence")[PREDICTION_COLUMN_SCORE].max()
            )
            for sequence, score in best.items():
                scores[sequence] = max(scores.get(sequence, float("-inf")), float(score))
    if targets - scores.keys():
        raise ValueError("Frozen candidates lack scores in the original predictions")
    return sequences, patterns, scores


@dataclass
class _ControlScreen:
    reference: dict[str, str]
    ambiguity: AmbiguityScreen
    scores: dict[str, float]
    directory: Path
    workers: int
    accepted: dict[str, str] = field(default_factory=dict)

    def __call__(self, candidates: dict[str, str]) -> tuple[set[str], dict[str, object]]:
        unchecked = {
            target: sequence for target, sequence in candidates.items() if self.accepted.get(target) != sequence
        }
        rejected = self.ambiguity.matches(set(unchecked.values()))
        remaining = {target: sequence for target, sequence in unchecked.items() if sequence not in rejected}
        logger.info("Rejected {} controls matching proposed ambiguity patterns", len(rejected))
        record = {
            "new_candidates": len(unchecked),
            "previously_accepted": len(candidates) - len(unchecked),
            "ambiguity_matches": sorted(rejected),
        }
        if remaining:
            logger.info("Screening {} new controls against the reference", len(remaining))
            result = build._filter_candidates(
                list(remaining.values()),
                [self.scores[target] for target in remaining],
                self.reference,
                self.directory / "shuffle_candidates.csv",
                workers=self.workers,
            )
            novel = set(result.novel_peptides)
            self.accepted.update({target: sequence for target, sequence in remaining.items() if sequence in novel})
            record.update(build._result_receipt(result))
        checkpoint = self.directory / "accepted_pairs.json"
        temporary = checkpoint.with_suffix(".json.tmp")
        write_json(
            temporary,
            {
                "pairs": sorted(self.accepted.items()),
                "unpaired_targets": sorted(self.scores.keys() - self.accepted.keys()),
            },
        )
        temporary.replace(checkpoint)
        return {sequence for target, sequence in candidates.items() if self.accepted.get(target) == sequence}, record


def validate_pairs(targets: set[str], pairs: list[tuple[str, str]]) -> None:
    """Require a distinct, composition-matched control for every original candidate.

    Parameters
    ----------
    targets : set of str
        Frozen candidate population.
    pairs : list of tuple
        Proposed candidate/control pairs.

    Raises
    ------
    ValueError
        If pairing changes the candidates or violates shuffle constraints.
    """
    parents, controls = zip(*pairs, strict=True) if pairs else ((), ())
    if len(pairs) != len(targets) or set(parents) != targets or len(set(controls)) != len(controls):
        raise ValueError("Every frozen candidate must have exactly one distinct shuffled control")
    if targets & set(controls):
        raise ValueError("A shuffled control is an original candidate")
    if any(parent[-1] != control[-1] or Counter(parent) != Counter(control) for parent, control in pairs):
        raise ValueError("A shuffle changed its parent's composition or C terminus")


def prepare_controls(config: dict, prepared: dict) -> dict:
    """Construct controls after applying only the explicitly configured exclusions.

    Parameters
    ----------
    config : dict
        Source, output, scratch, explicit exclusions and preparation resources.
    prepared : dict
        Existing pooled search preparation record.

    Returns
    -------
    dict
        Complete pairing and screening receipt.
    """
    root = Path(config["output_root"])
    source = Path(config["source_root"])
    original = prepared["candidate_populations"]["pooled"]
    records = list(fasta.read(original["targets"]))
    source_targets = {normalize_peptide_sequence(sequence) for _, sequence in records}
    if len(source_targets) != len(records):
        raise ValueError("Frozen candidate FASTA contains repeated I/L-equivalent sequences")
    excluded = {normalize_peptide_sequence(sequence) for sequence in config["excluded_targets"]}
    if excluded - source_targets:
        raise ValueError(
            f"Configured exclusions are absent from the original candidates: {sorted(excluded - source_targets)}"
        )
    targets = source_targets - excluded
    target_path = root / "inputs" / "targets.faa"
    with target_path.open("x") as handle:
        fasta.write(
            ((header, sequence) for header, sequence in records if normalize_peptide_sequence(sequence) in targets),
            output=handle,
        )
    if config["prepared_controls"] is not None:
        receipt = read_json(Path(config["prepared_controls"]))
        validate_pairs(targets, receipt["pairs"])
        if set(receipt["excluded_targets"]) != excluded or receipt["inputs"]["source_targets"] != original["targets"]:
            raise ValueError("Prepared controls do not describe the configured source and exclusions")
        receipt["inputs"]["targets"] = str(target_path)
        receipt["prepared_controls"] = config["prepared_controls"]
        write_json(root / "entrapment_sets.json", receipt)
        return receipt
    runs = read_json(source / "inputs" / "COMPLETE.json")["runs"]
    universe, patterns, scores = prediction_universe(runs, targets)
    ambiguity = AmbiguityScreen.from_patterns(patterns)
    logger.info("Screening against {} proposed sequences and {} bag patterns", len(universe), len(patterns))
    blocked = ambiguity.unshufflable(targets)
    if blocked:
        write_json(
            root / "shuffle_construction.json",
            {
                "unpaired_targets": sorted(blocked),
                "reason": "A proposed ambiguity pattern permits every composition- and C-terminus-preserving shuffle",
            },
        )
        raise ValueError(f"{len(blocked)} frozen candidates cannot have a control outside all proposed bags")
    reference = extend_fasta.load_reference_fasta([Path(prepared["common_reference"])])
    screen = _ControlScreen(reference, ambiguity, scores, Path(config["scratch_root"]), config["workers"])
    pairs, iterations, dropped = build.build_shuffled_pairs(sorted(targets), universe, screen)
    write_json(root / "shuffle_construction.json", {"iterations": iterations, "unpaired_targets": dropped})
    validate_pairs(targets, pairs)
    receipt = {
        "target": "pooled",
        "entrap": "shuffled",
        "r": len(pairs) / len(targets),
        "n_target": len(targets),
        "n_source_target": len(source_targets),
        "excluded_targets": sorted(excluded),
        "n_entrap": len(pairs),
        "T_A": [parent for parent, _ in pairs],
        "E_A": [control for _, control in pairs],
        "pairs": pairs,
        "shuffle_seed": build.SHUFFLED_SEED,
        "target_universe_screen": build._universe_screen_receipt(),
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
