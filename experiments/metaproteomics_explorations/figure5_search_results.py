"""Count accepted peptide-spectrum matches and peptide groups from database searches.

Inputs are the FragPipe reports of each search. Reported Probability >= 0.99
selects target peptide-spectrum matches before aggregation. A match is credited
to AlphaNovo when every target protein it maps to is an appended AlphaNovo entry;
any reference protein credits the reference instead.

Peptides MSFragger digests from appended entries keep this protein-mapping
credit; they are not screened against the references again. Each spectrum counts
once: when one scan is accepted at several charges, the row with the highest
reported Probability is kept.

Outputs include accepted matches, their reference/AlphaNovo assignments and
peptide groups. A group joins observed peptides from all searches that differ by
one mass-equivalent replacement per link, excluding the D->N and E->Q
deamidation reversions. Observed peptides connect groups; unseen intermediate
sequences do not. Search-level confidence estimates do not establish an error
rate for an AlphaNovo-only subset."""

import csv
import json
import multiprocessing
import sys
import time
from array import array
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import typer
from loguru import logger
from omegaconf import OmegaConf

from alphanovo.constants.search import ACCEPT_PROBABILITY
from alphanovo.utils import mass_equivalent, peptides
from alphanovo.utils.entrapment import appended_only, passes_percolator_probability, target_proteins
from experiments.metaproteomics_explorations import relations
from experiments.metaproteomics_explorations.validation import require as _require

app = typer.Typer(add_completion=False, no_args_is_help=True)
REPORT_FORMAT = "figure5_report"
RESULTS_FORMAT = "figure5_results"
REPORT_BATCH_SIZE_ROWS = 10_000
MASS_GROUP_BATCH_SIZE_PEPTIDES = 1_000
SOURCE_FLAGS = ("reference_assignment", "appended_assignment")
EXPECTED_SEARCHES = (
    "pooled_standard",
    "pooled_augmented",
    *(f"crossfit_{fold}_{search}" for fold in "ABC" for search in ("standard", "augmented")),
    *(f"all12_{fold}" for fold in "ABC"),
)
JOIN_POLICY = {
    "reported_psm_probability_minimum": ACCEPT_PROBABILITY,
    "probability_comparator": ">=",
    "probability_field": "Probability",
    "probability_aggregation": "inclusive reported PSM Probability >= 0.99 in every target search condition before counting or peptide deduplication",
    "psm": "target membership in independently Philosopher-filtered psm.tsv with reported Probability >= 0.99",
    "peptide": "literal Peptide membership in independently Philosopher-filtered peptide.tsv",
    "ion": "literal sequence, modified form and charge membership in independently Philosopher-filtered ion.tsv",
    "thresholds": {"psm": 0.01, "ion": 0.01, "peptide": 0.01},
    "target_only": True,
    "target_owners": "nonempty union of Protein and Mapped Proteins with at least one non-decoy accession, independent of primary ordering",
    "spectrum_unit": "acquisition run plus integer native scan; a scan accepted at several charges keeps its highest-Probability row, the earlier report row on ties",
}
SOURCE_POLICY = {
    "fields": ["Protein", "Mapped Proteins"],
    "rule": "AlphaNovo if every target protein is an appended a| entry; reference if any target protein is a reference protein",
    "aggregation": "target observations passing the inclusive reported PSM Probability >= 0.99 threshold and the report intersection, within fold/condition and declared literal or I/L-normalized sequence unit",
    "categories": "reference_shared if any observation is reference-credited; otherwise an_only",
    "shared_assignments": "any reference-credited AND any AlphaNovo-credited observation of the same sequence",
    "appended_digests": "peptides MSFragger digests from appended entries keep FragPipe's protein-mapping credit and are not screened against the references again",
    "decoy_only_rows": "excluded before crediting",
}
POLICY = {
    "reported_psm_probability_minimum": ACCEPT_PROBABILITY,
    "probability_comparator": ">=",
    "probability_field": "Probability",
    "probability_aggregation": "inclusive reported PSM Probability >= 0.99 before counting or peptide deduplication",
    "probability_population": "every target search before peptide deduplication",
    "reinjection_acceptance": JOIN_POLICY,
    "sources": SOURCE_POLICY,
    "pooled_acceptance": "target PSM membership with reported Probability >= 0.99; the independently filtered peptide-report endpoint requires qualifying target PSM support",
    "pooled_main_b": "qualifying target PSM counts and independently filtered peptide-report mass groups with qualifying PSM support",
    "pooled_main_c_f": "PSM-derived I/L-normalized sequences of the expanded pooled search; any reference-credited observation across runs makes the sequence reference, and it is appended only when no observation is reference-credited",
    "mass_groups": "connected components over the observed I/L-normalized sequences of all searches together, one shared mass-equivalent substitution per link, excluding D->N and E->Q reversions",
    "mass_group_an_only": "any reference-credited member excludes that population's entire group from AN-only",
    "mass_group_reference": "in each pooled search, a peptide-report mass group with any reference-credited member "
    "counts as reference and every other group as appended_only",
}
OBSERVATION_SCHEMA = pa.schema(
    [
        *[(name, pa.string()) for name in ("observation_id", "search_name", "fold", "condition", "search", "run")],
        ("scan", pa.int64()),
        ("charge", pa.int64()),
        *[
            (name, pa.string())
            for name in ("spectrum", "sequence", "normalized_sequence", "modified_form", "assigned_modifications")
        ],
        *[(name, pa.float64()) for name in ("calculated_mass", "observed_mass", "precursor_mz", "retention")],
        ("protein_start", pa.string()),
        ("primary_protein", pa.string()),
        ("psm_report_row", pa.int64()),
        *[
            (name, pa.bool_())
            for name in ("target", "accepted", "peptide_report_member", "ion_report_member", *SOURCE_FLAGS)
        ],
        ("protein_ids", pa.string()),
        ("psm_raw", pa.string()),
    ]
)
PEPTIDE_SCHEMA = pa.schema(
    [
        *[
            (name, pa.string())
            for name in (
                "search_name",
                "condition",
                "search",
                "sequence",
                "normalized_sequence",
                "assigned_modifications",
                "primary_protein",
            )
        ],
        ("report_row", pa.int64()),
        *[(name, pa.bool_()) for name in SOURCE_FLAGS],
        ("protein_ids", pa.string()),
        ("report_raw", pa.string()),
    ]
)
WORKER_SEQUENCE_INDEX: dict[str, int] = {}
WORKER_MASS_REPLACEMENTS: dict[str, tuple[str, ...]] = {}
DEAMIDATION_REVERSIONS = {"D": "N", "E": "Q"}
MASS_COLUMNS = {
    "calculated_mass": "Calculated Peptide Mass",
    "observed_mass": "Calibrated Observed Mass",
    "precursor_mz": "Observed M/Z",
    "retention": "Retention",
}
PSM_COLUMNS = {
    "Spectrum",
    "Peptide",
    "Modified Peptide",
    "Charge",
    "Protein",
    "Mapped Proteins",
    "Probability",
    "Assigned Modifications",
    "Protein Start",
    *MASS_COLUMNS.values(),
}


def _rows(path: Path, required: set[str]) -> Iterator[dict[str, str]]:
    csv.field_size_limit(sys.maxsize)
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if required - set(reader.fieldnames or ()):
            raise ValueError(f"{path}: missing fields {sorted(required - set(reader.fieldnames or ()))}")
        yield from reader


def _ion_key(row: dict, *, psm: bool) -> tuple[str, str, int]:
    sequence = row["Peptide" if psm else "Peptide Sequence"]
    modified = row["Modified Peptide" if psm else "Modified Sequence"] or sequence
    charge = int(row["Charge"])
    _require(not charge < 1, "Nonpositive ion charge")
    return sequence, modified, charge


def _spectrum_identity(row: dict, runs: set[str]) -> tuple[str, int, int]:
    parts = row["Spectrum"].rsplit(".", 3)
    if len(parts) != 4:
        raise ValueError(f"Malformed Spectrum {row['Spectrum']}")
    run, first, last, charge = parts
    if run not in runs or not all(part.isdigit() for part in (first, last, charge)):
        raise ValueError(f"Unexpected run/scan/charge {row['Spectrum']}")
    scan, final_scan, charge = int(first), int(last), int(charge)
    if scan < 1 or scan != final_scan or charge != int(row["Charge"]):
        raise ValueError(f"Unexpected run/scan/charge {row['Spectrum']}")
    return run, scan, charge


@dataclass(frozen=True)
class SearchInputs:
    """Configured search files needed to read one search report."""

    row: dict
    completed: dict
    reports: dict[str, str]


def _load(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON mapping: {path}")
    return value


def _record(path: Path, value: dict) -> None:
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def _search_population(name: str) -> tuple[str, str, str]:
    if name not in EXPECTED_SEARCHES:
        raise ValueError(f"Unknown Figure 5 search: {name}")
    if name.startswith("pooled_"):
        search = name.removeprefix("pooled_")
        return "pooled", name, search
    if name.startswith("all12_"):
        return name[-1], "all_injection_discovery", "augmented"
    _, fold, search = name.split("_")
    return fold, "baseline" if search == "standard" else "heldout_augmented", search


def _report_paths(stage: Path) -> dict[str, str]:
    result = {}
    for label in ("psm", "ion", "peptide"):
        paths = sorted(stage.rglob(f"{label}.tsv"))
        if len(paths) != 1:
            raise ValueError(f"Completed Figure 5 search requires exactly one {label}.tsv: {stage}")
        result[label] = str(paths[0])
    return result


def _search_inputs(run_root: Path, name: str) -> SearchInputs:
    prepared = _load(run_root / "PREPARED.json")
    row = next(row for row in prepared["searches"] if row["name"] == name)
    config = OmegaConf.load(Path(row["config"]))
    stage = Path(config.paths.output_dir)
    return SearchInputs(row, _load(stage / "COMPLETE.json"), _report_paths(stage))


def sources(row: dict) -> dict:
    """Credit one report row to AlphaNovo or to the reference.

    Parameters
    ----------
    row : dict
        FragPipe report row with ``Protein`` and ``Mapped Proteins``.

    Returns
    -------
    dict
        Reference and AlphaNovo flags and the JSON list of target proteins.

    Raises
    ------
    ValueError
        If every protein of the row is a decoy.

    Example
    -------
    >>> from experiments.metaproteomics_explorations.figure5_search_results import sources
    >>> sources({"Protein": "a|alphanovo_pooled_PEPTLDEK", "Mapped Proteins": "sp|P1|REF"})["appended_assignment"]
    False
    >>> sources({"Protein": "a|alphanovo_pooled_PEPTLDEK", "Mapped Proteins": ""})["appended_assignment"]
    True
    """
    targets = target_proteins(row)
    if not targets:
        raise ValueError(f"A decoy-only report row cannot be credited: {row['Protein']!r}")
    appended = appended_only(targets)
    return {"reference_assignment": not appended, "appended_assignment": appended, "protein_ids": json.dumps(targets)}


def _flush(writer: pq.ParquetWriter, rows: list[dict], schema: pa.Schema) -> None:
    if rows:
        writer.write_table(pa.Table.from_pylist(rows, schema=schema))
        rows.clear()


def _supported_peptides(path: Path) -> set[str]:
    return {
        row["Peptide"]
        for row in _rows(path, {"Peptide", "Protein", "Mapped Proteins", "Probability"})
        if target_proteins(row) and passes_percolator_probability(row["Probability"])
    }


def _write_peptide_report(inputs: SearchInputs, output: Path, supporting: set[str]) -> tuple[set, dict]:
    peptide_members, counts, rows = set(), Counter(), []
    _, condition, search = _search_population(inputs.row["name"])
    required = {"Peptide", "Protein", "Mapped Proteins", "Assigned Modifications", "Probability"}
    with pq.ParquetWriter(output / "peptide_report.parquet", PEPTIDE_SCHEMA, compression="zstd") as writer:
        for ordinal, row in enumerate(_rows(Path(inputs.reports["peptide"]), required), 2):
            counts["peptide_report_rows"] += 1
            if not target_proteins(row):
                continue
            if row["Peptide"] not in supporting:
                counts["peptide_rows_without_qualifying_psm"] += 1
                continue
            peptide_members.add(row["Peptide"])
            rows.append(
                {
                    "search_name": inputs.row["name"],
                    "condition": condition,
                    "search": search,
                    "sequence": row["Peptide"],
                    "normalized_sequence": peptides.normalize_peptide_sequence(row["Peptide"]),
                    "assigned_modifications": row["Assigned Modifications"],
                    "primary_protein": row["Protein"],
                    "report_row": ordinal,
                    **sources(row),
                    "report_raw": json.dumps(row, sort_keys=True),
                }
            )
            counts["accepted_peptide_report_rows"] += 1
            if len(rows) == REPORT_BATCH_SIZE_ROWS:
                _flush(writer, rows, PEPTIDE_SCHEMA)
        _flush(writer, rows, PEPTIDE_SCHEMA)
    return peptide_members, dict(counts)


def _ion_members(path: Path) -> set[tuple[str, str, int]]:
    required = {"Peptide Sequence", "Modified Sequence", "Charge", "Protein", "Mapped Proteins"}
    return {_ion_key(row, psm=False) for row in _rows(path, required) if target_proteins(row)}


def _observation(inputs: SearchInputs, ordinal: int, row: dict, member: tuple) -> dict:
    fold, condition, search = _search_population(inputs.row["name"])
    run, scan, charge = _spectrum_identity(row, set(inputs.row["run_stems"]))
    sequence, modified, _ = _ion_key(row, psm=True)
    return {
        "observation_id": f"{inputs.row['name']}:{run}:{scan}",
        "search_name": inputs.row["name"],
        "fold": fold,
        "condition": condition,
        "search": search,
        "run": run,
        "scan": scan,
        "charge": charge,
        "spectrum": row["Spectrum"],
        "sequence": sequence,
        "normalized_sequence": peptides.normalize_peptide_sequence(sequence),
        "modified_form": modified,
        "assigned_modifications": row["Assigned Modifications"],
        **{label: float(row[column]) for label, column in MASS_COLUMNS.items()},
        "protein_start": row["Protein Start"],
        "primary_protein": row["Protein"],
        "psm_report_row": ordinal,
        "target": True,
        "accepted": True,
        "peptide_report_member": member[0],
        "ion_report_member": member[1],
        **sources(row),
        "psm_raw": json.dumps(row, sort_keys=True),
    }


def _membership(row: dict, members: tuple[set, set]) -> tuple[bool, bool]:
    key = _ion_key(row, psm=True)
    return key[0] in members[0], key in members[1]


def _best_scan_rows(inputs: SearchInputs, members: tuple[set, set]) -> tuple[set[int], Counter, set[str]]:
    counts, observed_runs, best, accepted_rows = Counter(), set(), {}, 0
    runs = set(inputs.row["run_stems"])
    pooled = inputs.row["name"].startswith("pooled_")
    for ordinal, row in enumerate(_rows(Path(inputs.reports["psm"]), PSM_COLUMNS), 2):
        counts["psm_report_rows"] += 1
        run, scan, _ = _spectrum_identity(row, runs)
        observed_runs.add(run)
        accepted = (
            bool(target_proteins(row))
            and passes_percolator_probability(row["Probability"])
            and (pooled or all(_membership(row, members)))
        )
        if not accepted:
            counts["excluded_decoy_or_literal_intersection"] += 1
            continue
        probability = float(row["Probability"])
        if (run, scan) not in best or probability > best[run, scan][0]:
            best[run, scan] = (probability, ordinal)
        accepted_rows += 1
    counts["lower_probability_charge_rows"] = accepted_rows - len(best)
    return {ordinal for _, ordinal in best.values()}, counts, observed_runs


def _stream_observations(inputs: SearchInputs, output: Path, members: tuple[set, set]) -> dict:
    kept, counts, observed_runs = _best_scan_rows(inputs, members)
    observations = []
    with pq.ParquetWriter(output / "accepted.parquet", OBSERVATION_SCHEMA, compression="zstd") as writer:
        for ordinal, row in enumerate(_rows(Path(inputs.reports["psm"]), PSM_COLUMNS), 2):
            if ordinal not in kept:
                continue
            observation = _observation(inputs, ordinal, row, _membership(row, members))
            observations.append(observation)
            counts["accepted_psms"] += 1
            for flag in SOURCE_FLAGS:
                counts[flag] += int(observation[flag])
            if len(observations) == REPORT_BATCH_SIZE_ROWS:
                _flush(writer, observations, OBSERVATION_SCHEMA)
        _flush(writer, observations, OBSERVATION_SCHEMA)
    counts["runs_with_report_psms"] = len(observed_runs)
    counts["runs_without_report_psms"] = len(set(inputs.row["run_stems"]) - observed_runs)
    return dict(counts)


def _new_output(run_root: Path, output: Path | None, relative: str) -> Path:
    path = run_root / relative if output is None else output
    path.mkdir(parents=True, exist_ok=False)
    return path


def prepare_search(run_root: Path, search_name: str, output: Path | None = None) -> Path:
    """Read one database search and write its accepted peptide-match tables.

    Parameters
    ----------
    run_root : pathlib.Path
        Analysis directory containing PREPARED.json and the search outputs.
    search_name : str
        Search name listed in PREPARED.json.
    output : pathlib.Path or None, optional
        New output directory; defaults to reporting/searches/<search_name>.

    Returns
    -------
    pathlib.Path
        JSON file recording result paths and counts."""
    started = time.monotonic()
    run_root = run_root.resolve()
    _search_population(search_name)
    inputs = _search_inputs(run_root, search_name)
    output = _new_output(run_root, output, f"reporting/searches/{search_name}")
    sink = logger.add(output / "reporting.log", mode="x")
    try:
        logger.info("Reading accepted reports: {}", search_name)
        supporting = _supported_peptides(Path(inputs.reports["psm"]))
        peptide_members, counts = _write_peptide_report(inputs, output, supporting)
        ion_members = _ion_members(Path(inputs.reports["ion"]))
        counts["ion_report_target_ions"] = len(ion_members)
        counts.update(_stream_observations(inputs, output, (peptide_members, ion_members)))
        completed = {
            "schema": REPORT_FORMAT,
            "status": "complete",
            "search_name": search_name,
            "inputs": {
                "prepared": str(run_root / "PREPARED.json"),
                "search_complete": str(run_root / "searches" / search_name / "COMPLETE.json"),
                "config": inputs.row["config"],
            },
            "reports": inputs.reports,
            "search_inputs": inputs.completed["inputs"],
            "policy": POLICY,
            "outputs": {
                "accepted": str(output / "accepted.parquet"),
                "peptide_report": str(output / "peptide_report.parquet"),
            },
            "counts": counts,
            "settings": inputs.row["settings"],
            "run_stems": inputs.row["run_stems"],
            "wall_seconds": time.monotonic() - started,
        }
        _record(output / "COMPLETE.json", completed)
        logger.info("Completed {} report: {} accepted PSMs", search_name, counts.get("accepted_psms", 0))
        return output / "COMPLETE.json"
    finally:
        logger.remove(sink)


def _grouping_replacements() -> dict[str, tuple[str, ...]]:
    table = mass_equivalent.build_swap_table()
    replacements = {
        fragment: tuple(value for value in values if DEAMIDATION_REVERSIONS.get(fragment) != value)
        for fragment, values in table.items()
    }
    return {fragment: values for fragment, values in replacements.items() if values}


def _group_worker(index: dict, rules: dict) -> None:
    global WORKER_SEQUENCE_INDEX, WORKER_MASS_REPLACEMENTS
    WORKER_SEQUENCE_INDEX, WORKER_MASS_REPLACEMENTS = index, rules


def _edges(task: tuple[int, list[str]]) -> tuple[int, int, list[tuple[int, int]]]:
    begin, sequences = task
    edges = []
    for offset, sequence in enumerate(sequences):
        left = begin + offset
        for variant in mass_equivalent.generate_variants(sequence, WORKER_MASS_REPLACEMENTS, max_substitutions=1):
            right = WORKER_SEQUENCE_INDEX.get(variant)
            if right is not None and right != left:
                edges.append((min(left, right), max(left, right)))
    return begin, len(sequences), sorted(edges)


def _find(parent: array, index: int) -> int:
    while parent[index] != index:
        parent[index] = parent[parent[index]]
        index = parent[index]
    return index


def _join(parent: array, sizes: array, left: int, right: int) -> None:
    left, right = _find(parent, left), _find(parent, right)
    if left == right:
        return
    if sizes[left] < sizes[right]:
        left, right = right, left
    parent[right] = left
    sizes[left] += sizes[right]


def _edge_batches(
    sequences: list[str], index: dict, rules: dict, workers: int
) -> Iterator[tuple[int, int, list[tuple[int, int]]]]:
    tasks = iter(
        (begin, sequences[begin : begin + MASS_GROUP_BATCH_SIZE_PEPTIDES])
        for begin in range(0, len(sequences), MASS_GROUP_BATCH_SIZE_PEPTIDES)
    )
    if workers == 1:
        _group_worker(index, rules)
        for task in tasks:
            yield _edges(task)
        return
    with ProcessPoolExecutor(
        max_workers=workers,
        # Workers use pure sequence operations and share the imported annotation
        # libraries and observed index instead of copying them into every process.
        mp_context=multiprocessing.get_context("fork"),
        initializer=_group_worker,
        initargs=(index, rules),
    ) as pool:
        pending = set()
        for _ in range(workers * 2):
            task = next(tasks, None)
            if task is not None:
                pending.add(pool.submit(_edges, task))
        while pending:
            ready, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in ready:
                yield future.result()
                task = next(tasks, None)
                if task is not None:
                    pending.add(pool.submit(_edges, task))


def mass_groups(sequences: set[str], workers: int = 1) -> pd.DataFrame:
    """Group observed peptides connected by mass-equivalent replacements.

    Two observed sequences are linked when one mass-equivalent replacement turns
    one into the other. The D->N and E->Q deamidation reversions do not link
    sequences. Unobserved intermediate sequences do not connect separate groups.

    Parameters
    ----------
    sequences : set of str
        Observed I/L-normalized peptide sequences.
    workers : int, optional
        CPU workers used to find connections between the observed peptides.

    Returns
    -------
    pandas.DataFrame
        One normalized_sequence/group_id association per observed peptide sequence."""
    if workers < 1 or len(sequences) >= 2**32:
        raise ValueError("Invalid CPU count or sequence population exceeds the uint32 representation")
    ordered = sorted(sequences)
    if not ordered:
        return pd.DataFrame({column: pd.Series(dtype="string") for column in ("normalized_sequence", "group_id")})
    if any(peptides.normalize_peptide_sequence(value) != value for value in ordered):
        raise ValueError("Sequence grouping requires normalized observed inputs")
    index = {sequence: offset for offset, sequence in enumerate(ordered)}
    parent, sizes = array("I", range(len(ordered))), array("I", [1]) * len(ordered)
    completed, processed = set(), 0
    for begin, count, edges in _edge_batches(ordered, index, _grouping_replacements(), workers):
        if begin in completed:
            raise ValueError("Duplicate mass-group work unit")
        completed.add(begin)
        processed += count
        for left, right in edges:
            _join(parent, sizes, left, right)
    if processed != len(ordered) or completed != set(range(0, len(ordered), MASS_GROUP_BATCH_SIZE_PEPTIDES)):
        raise ValueError("Sequence mass-group coverage is incomplete")
    representatives, groups = {}, []
    for offset, sequence in enumerate(ordered):
        groups.append(representatives.setdefault(_find(parent, offset), sequence))
    return pd.DataFrame({"normalized_sequence": ordered, "group_id": groups})


def _concatenate(stages: list[dict], label: str, output: Path, schema: pa.Schema) -> None:
    with pq.ParquetWriter(output, schema, compression="zstd") as writer:
        for stage in stages:
            path = stage["outputs"][label]
            for batch in pq.ParquetFile(path).iter_batches(batch_size=REPORT_BATCH_SIZE_ROWS):
                writer.write_batch(batch)


def _reinjection_membership(stages: dict[str, dict]) -> pd.DataFrame:
    columns = ["fold", "condition", "normalized_sequence", *SOURCE_FLAGS]
    frames = [
        pd.read_parquet(stage["outputs"]["accepted"], columns=columns)
        for name, stage in stages.items()
        if not name.startswith("pooled_")
    ]
    frame = pd.concat(frames, ignore_index=True)
    return pd.DataFrame(
        frame.groupby(["fold", "condition", "normalized_sequence"], as_index=False)[list(SOURCE_FLAGS)].any()
    )


def _yield_rows(grouped: pd.DataFrame) -> list[dict]:
    rows = []
    for fold in "ABC":
        part = grouped.loc[grouped.fold.eq(fold)]
        heldout = set(part.loc[part.condition.eq("heldout_augmented") & part.an_only, "group_id"])
        all12 = set(part.loc[part.condition.eq("all_injection_discovery") & part.an_only, "group_id"])
        ratio = len(heldout) / len(all12) if all12 else None
        rows.append(
            {
                "fold": fold,
                "heldout_an_only_groups": len(heldout),
                "all12_an_only_groups": len(all12),
                "yield_percent": None if ratio is None else 100 * ratio,
                "ratio_status": "defined" if all12 else "undefined_zero_denominator",
                "shared_an_only_groups": len(heldout & all12),
                "heldout_only_groups": len(heldout - all12),
                "all12_only_groups": len(all12 - heldout),
            }
        )
    return rows


def _reinjection_outputs(stages: dict, output: Path, workers: int) -> dict:
    membership = _reinjection_membership(stages)
    groups = mass_groups(set(membership.normalized_sequence), workers)
    member = membership.merge(groups, on="normalized_sequence", validate="many_to_one")
    grouped = member.groupby(["fold", "condition", "group_id"], as_index=False)[list(SOURCE_FLAGS)].any()
    grouped["an_only"] = grouped.appended_assignment & ~grouped.reference_assignment
    yields = {"status": "complete", "policy": POLICY, "per_fold": _yield_rows(grouped)}
    _record(output / "reinjection_yields.json", yields)
    frames = [stage for name, stage in stages.items() if not name.startswith("pooled_")]
    _concatenate(frames, "accepted", output / "reinjection_observations.parquet", OBSERVATION_SCHEMA)
    return {
        name: str(output / filename)
        for name, filename in (
            ("reinjection_yields", "reinjection_yields.json"),
            ("reinjection_observations", "reinjection_observations.parquet"),
        )
    }


def _pooled_cohort(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = frame.groupby("normalized_sequence", sort=True)
    cohort = grouped.agg(
        any_appended=("appended_assignment", "any"),
        reference=("reference_assignment", "any"),
        runs=("run", lambda runs: json.dumps(sorted(set(runs)))),
        literal_sequences=("sequence", lambda values: json.dumps(sorted(set(values)))),
        accepted_psms=("sequence", "size"),
    ).reset_index()
    cohort["appended"] = cohort.any_appended & ~cohort.reference
    return cohort.drop(columns="any_appended")


def _pooled_endpoints(stages: dict, output: Path, workers: int) -> dict:
    names = {"AN\N{MINUS SIGN}": "pooled_standard", "AN+": "pooled_augmented"}
    columns = ["normalized_sequence", *SOURCE_FLAGS]
    peptide_frames = {
        search: pd.read_parquet(stages[name]["outputs"]["peptide_report"], columns=columns)
        for search, name in names.items()
    }
    groups = mass_groups(set().union(*(set(frame.normalized_sequence) for frame in peptide_frames.values())), workers)
    result = {"policy": POLICY, "psm": {}, "ambiguity_groups": {}}
    for search, name in names.items():
        counts = stages[name]["counts"]
        result["psm"][search] = {
            "reference": counts.get("reference_assignment", 0),
            "appended": counts.get("appended_assignment", 0),
            "total": counts.get("accepted_psms", 0),
        }
        frame = peptide_frames[search].merge(groups, on="normalized_sequence", validate="many_to_one")
        flags = frame.groupby("group_id")[list(SOURCE_FLAGS)].any()
        reference, appended = flags.reference_assignment, flags.appended_assignment
        result["ambiguity_groups"][search] = {
            "reference": int(reference.sum()),
            "appended_only": int((appended & ~reference).sum()),
            "total": len(flags),
        }
    _record(output / "pooled_endpoints.json", result)
    return {"pooled_endpoints": str(output / "pooled_endpoints.json")}


def _pooled_outputs(stages: dict, output: Path, workers: int) -> dict:
    pooled = [stages[name] for name in ("pooled_standard", "pooled_augmented")]
    _concatenate(pooled, "accepted", output / "pooled_observations.parquet", OBSERVATION_SCHEMA)
    columns = ["normalized_sequence", "sequence", "run", "search", *SOURCE_FLAGS]
    observations = pd.read_parquet(output / "pooled_observations.parquet", columns=columns)
    cohort = _pooled_cohort(observations.loc[observations.search.eq("augmented")])
    cohort.to_parquet(output / "pooled_cohort.parquet", index=False)
    result = _pooled_endpoints(stages, output, workers)
    result.update(
        {
            name: str(output / filename)
            for name, filename in (
                ("pooled_observations", "pooled_observations.parquet"),
                ("pooled_cohort", "pooled_cohort.parquet"),
            )
        }
    )
    return result


def aggregate_results(run_root: Path, output: Path | None = None, workers: int = 1, scope: str = "all") -> Path:
    """Combine search results into pooled counts and held-out recovery inputs.

    Parameters
    ----------
    run_root : pathlib.Path
        Analysis directory containing the individual search reports.
    output : pathlib.Path or None, optional
        New summary directory; defaults to reporting/summary.
    workers : int, optional
        CPU workers used to group observed peptide sequences.
    scope : str, optional
        Searches to combine: all, reinjection, or pooled.

    Returns
    -------
    pathlib.Path
        JSON file recording result paths, search inputs and aggregate counts."""
    if workers < 1:
        raise ValueError("Aggregate CPU worker count must be positive")
    if scope not in {"all", "reinjection", "pooled"}:
        raise ValueError("Aggregate scope must be all, reinjection, or pooled")
    started = time.monotonic()
    run_root = run_root.resolve()
    names = tuple(
        name for name in EXPECTED_SEARCHES if scope == "all" or name.startswith("pooled_") == (scope == "pooled")
    )
    stages = {name: _load(run_root / "reporting/searches" / name / "COMPLETE.json") for name in names}
    output = _new_output(run_root, output, "reporting/summary" if scope == "all" else f"reporting/{scope}")
    bindings = {
        "prepared": str(run_root / "PREPARED.json"),
        "search_reports": {name: str(run_root / "reporting/searches" / name / "COMPLETE.json") for name in names},
    }
    outputs = {}
    if scope in {"all", "reinjection"}:
        outputs.update(_reinjection_outputs(stages, output, workers))
    if scope in {"all", "pooled"}:
        outputs.update(_pooled_outputs(stages, output, workers))
    completed = {
        "schema": RESULTS_FORMAT,
        "status": "complete",
        "inputs": bindings,
        "outputs": outputs,
        "policy": POLICY,
        "scope": scope,
        "wall_seconds": time.monotonic() - started,
        "workers": workers,
    }
    relations.write_json(output / "COMPLETE.json", completed, exclusive=True)
    logger.info("Completed Figure 5 report aggregation: {}", output)
    return output / "COMPLETE.json"


@app.command("prepare")
def prepare_cli(
    run_root: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    search: Annotated[str, typer.Option()],
    output: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Write accepted peptide-match tables for one database search."""
    typer.echo(prepare_search(run_root, search, output))


@app.command("aggregate")
def aggregate_cli(
    run_root: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    output: Annotated[Path | None, typer.Option()] = None,
    workers: Annotated[int, typer.Option(min=1)] = 1,
    scope: Annotated[str, typer.Option(help="all, reinjection, or pooled")] = "all",
) -> None:
    """Combine the selected search reports into counts and comparison tables."""
    typer.echo(aggregate_results(run_root, output, workers, scope))


if __name__ == "__main__":
    app()
