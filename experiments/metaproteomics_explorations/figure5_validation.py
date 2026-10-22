"""Check peptide recovery in held-out injections and reference explanations.

Inputs are retained discovery peptides, accepted search matches and the measured
spectra from the held-out injections. Recovery compares each complete discovery
peptide with accepted matches, keeping every retained peptide in the denominator.
Reference checks use only accepted matches assigned to an AlphaNovo entry.

The reference mass index limits comparisons to peptides whose allowed modified
forms fit the measured precursor and isotope windows. Each comparison uses the
fragments from that spectrum. Outputs record recovery by peptide and injection,
compatible reference explanations and any invalid or unfinished comparisons."""

import json
from concurrent.futures import ProcessPoolExecutor
from enum import StrEnum
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import pandas as pd
from loguru import logger

from alphanovo.utils.entrapment import REPORTED_PSM_ACCEPTANCE
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import reinjection_results as results
from experiments.metaproteomics_explorations.figure5_inputs import read_json, write_json

QUALIFICATION = (
    "Discovery-only candidate screening; absence and non-recovery require completed evidence. "
    "Invalid and incomplete owners remain explicit. Technical injections are not biological replicates."
)
SEARCH_NAMES = {f"crossfit_{fold}_{mode}" for fold in "ABC" for mode in ("standard", "augmented")}


class ValidationStep(StrEnum):
    """Starting points that reuse completed scientific inputs."""

    INPUTS = "inputs"
    SPECTRA = "spectra"
    ASSESSMENT = "assessment"


def _products(offered: pd.DataFrame, retained: pd.DataFrame) -> pd.DataFrame:
    if retained.candidate_id.duplicated().any() or retained.protein_id.duplicated().any():
        raise ValueError("Candidate/accession ownership is ambiguous")
    if not offered.candidate_id.eq(offered.protein_id).all():
        raise ValueError("Native report candidate IDs must equal the reported FASTA accession")
    if set(offered.protein_id) - set(retained.protein_id):
        raise ValueError("Native products contain a candidate outside the retained population")
    products = offered.copy()
    products["candidate_id"] = products.protein_id.map(retained.set_index("protein_id").candidate_id)
    results.validate_candidate_products(products, retained)
    return products


def _candidate_tables(prepared: dict, run_root: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    candidates, products, bindings = [], [], {}
    for fold in "ABC":
        population = prepared["candidate_populations"][fold]
        retained = pd.read_parquet(Path(population["retention"]))
        retained = retained.loc[retained.retained].copy()
        if not retained.sequence.eq(retained.sequence.map(normalize_peptide_sequence)).all():
            raise ValueError("Retained candidate parent must be I/L-normalized")
        for row in retained.itertuples():
            literals = json.loads(row.literal_sequences)
            if not literals or any(normalize_peptide_sequence(value) != row.sequence for value in literals):
                raise ValueError("Discovery spellings change the complete normalized candidate parent")
        report_path = run_root / f"reporting/searches/crossfit_{fold}_augmented/COMPLETE.json"
        report = read_json(report_path)
        source = Path(report["outputs"]["searchable_products"])
        offered = _products(pd.read_parquet(source), retained)
        retained["fold"], offered["fold"] = fold, fold
        searchable = offered.loc[offered.searchable, "protein_id"]
        retained["full_length_searchable"] = retained.protein_id.isin(searchable)
        candidates.append(retained)
        products.append(offered)
        bindings[fold] = {"population": population, "report": str(report_path)}
    return pd.concat(candidates, ignore_index=True), pd.concat(products, ignore_index=True), bindings


def _heldout_inputs(prepared: dict, raw: dict) -> dict:
    rows = {row["name"]: row for row in prepared["searches"]}
    workflow = rows["crossfit_A_standard"]["settings"]
    technical = [row for row in raw["runs"] if row["group"] == "Technical"]
    owners = {row["run"] for row in technical}
    if len(owners) != 12:
        raise ValueError("Reinjection validation requires the twelve physical technical injections")
    heldout = []
    for fold, split in raw["folds"].items():
        discovery, testing = set(split["discovery"]), set(split["heldout"])
        if len(discovery) != 8 or len(testing) != 4 or discovery & testing or discovery | testing != owners:
            raise ValueError("Discovery and held-out injections do not preserve the eight/four split")
        for mode in ("standard", "augmented"):
            if set(rows[f"crossfit_{fold}_{mode}"]["run_stems"]) != testing:
                raise ValueError("Native search owners differ from the declared held-out fold")
        heldout.extend(testing)
    if set(raw["folds"]) != {"A", "B", "C"} or len(heldout) != len(set(heldout)):
        raise ValueError("Held-out folds must partition the physical technical cohort")
    return {
        "runs": technical,
        "folds": raw["folds"],
        "settings": {"workflow": workflow},
    }


def prepare_validation_inputs(run_root: Path, output: Path) -> dict:
    """Read held-out peptide matches and their corresponding discovery candidates.

    Parameters
    ----------
    run_root : Path
        Analysis directory containing search reports and retained discovery peptides.
    output : Path
        Directory for the input tables used by the recovery and reference checks.

    Returns
    -------
    dict
        Paths to accepted peptide matches, discovery candidates and the reference
        index, together with the injection split and search settings."""
    prepared = read_json(run_root / "PREPARED.json")
    raw = read_json(Path(prepared["raw_inputs"]))
    summary_path = run_root / "reporting/summary/COMPLETE.json"
    summary = read_json(summary_path)
    source = Path(summary["outputs"]["reinjection_observations"])
    frame = pd.read_parquet(source)
    frame = frame.loc[frame.search_name.isin(SEARCH_NAMES)].copy()
    if frame.observation_id.duplicated().any():
        raise ValueError("Fresh held-out observations repeat a physical owner")
    reference = run_root / "validation/reference/screen_reference.json"
    heldout = _heldout_inputs(prepared, raw)
    for name, group in frame.groupby("search_name"):
        _, fold, _ = name.split("_")
        if not set(group.run) <= set(raw["folds"][fold]["heldout"]):
            raise ValueError("Held-out observation belongs to another acquisition cohort")
    candidates, products, bindings = _candidate_tables(prepared, run_root)
    destination = output / "results/accepted"
    destination.mkdir(parents=True)
    tables = {"observations": frame, "candidates": candidates, "searchable_products": products}
    for name, table in tables.items():
        table.to_parquet(destination / f"{name}.parquet", index=False)
    record = {
        "status": "complete",
        "schema": "figure5_validation_inputs",
        **heldout,
        "retention": bindings,
        "reference": str(reference),
        "acceptance": REPORTED_PSM_ACCEPTANCE,
        "source": str(summary_path),
        "outputs": {name: str(destination / f"{name}.parquet") for name in tables},
    }
    write_json(destination / "COMPLETE.json", record)
    return record


def _fold_summary(observations: pd.DataFrame, recovery: pd.DataFrame) -> list[dict]:
    summaries = []
    for fold in "ABC":
        row = (
            results.conventional_summary(observations, fold)
            | results.comparison_counts(observations, fold)
            | results.source_counts(observations, fold)
        )
        selected = recovery.loc[recovery.fold.eq(fold)]
        row.update(
            frozen_candidate_denominator=len(selected),
            full_length_searchable_candidate_denominator=int(selected.full_length_searchable.sum()),
        )
        for key in (
            "exact_full_length_recovered",
            "ambiguous_full_length_support",
            "fully_screened_reference_absent_recovery",
            "full_length_recovered_at_least_once",
        ):
            row[key] = int(selected[key].sum())
        summaries.append(row)
    return summaries


def _report(root: Path) -> Path:
    accepted = results._accepted_inputs(root)
    assessment = read_json(root / "results/assessment/COMPLETE.json")

    observations = pd.read_parquet(assessment["outputs"]["observations"])
    candidates = pd.read_parquet(accepted["outputs"]["candidates"])
    support = pd.read_parquet(assessment["outputs"]["recovery_support"])
    plus = observations.loc[observations.accepted & observations.arm.eq("augmented")]
    coverage = {fold: results.recovery_coverage_state(frame.recovery_state) for fold, frame in plus.groupby("fold")}
    candidates["recovery_coverage_state"] = candidates.fold.map(coverage).fillna("complete_no_hit")
    recovery = results.candidate_recovery(candidates, observations, support)
    output = root / "results/report"
    output.mkdir()
    observations.to_parquet(output / "observations.parquet", index=False)
    recovery.to_parquet(output / "candidate_recovery.parquet", index=False)
    pd.DataFrame(_fold_summary(observations, recovery)).to_csv(output / "per_fold.csv", index=False)
    states = plus[["reference_state", "comparison_state", "recovery_state"]]
    write_json(
        output / "COMPLETE.json",
        {
            "status": "complete",
            "acceptance": REPORTED_PSM_ACCEPTANCE,
            "scientific_coverage_complete": not bool(states.isin({"incomplete", "invalid"}).any().any()),
            "qualification": QUALIFICATION,
            "folds": accepted["folds"],
            "assessment": str(root / "results/assessment/COMPLETE.json"),
            "state_counts": {column: states[column].value_counts().to_dict() for column in states},
            "outputs": {path.name: str(path) for path in output.glob("*.parquet")},
            "fold_summary": str(output / "per_fold.csv"),
        },
    )
    return output / "COMPLETE.json"


def _cache_task(root: Path, run: str) -> None:
    results.cache_assessment(root=root, run=run)


def _assessment_task(root: Path, index: Path, block_size: int, memory_bytes: int, shard: int) -> None:
    results.assess(root=root, index=index, block_size=block_size, memory_bytes=memory_bytes, shard=shard)


def _worker_memory_plan(memory_bytes: int, workers: int, block_size: int) -> dict:
    """Reserve memory for spectra and divide the rest among comparison workers."""
    if memory_bytes < 1 or workers < 1 or block_size < 1:
        raise ValueError("Assessment memory, workers and owner block size must be positive")
    coordinator = 256 * 1024**2
    # Native/Python runtime and bounded raw owner/fragment working buffers are
    # separate from the file caches and retained pairwise-window witnesses.
    worker_base = 512 * 1024**2 + block_size * 65536
    minimum_pool = 128 * 1024**2
    resolved_workers = min(workers, (memory_bytes - coordinator) // (worker_base + minimum_pool))
    if resolved_workers < 1:
        raise MemoryError("Assessment allocation cannot fit one bounded owner worker and its fold-pool cache")
    pool_bytes = (memory_bytes - coordinator) // resolved_workers - worker_base
    return {
        "memory_bytes": memory_bytes,
        "requested_workers": workers,
        "workers": resolved_workers,
        "coordinator_bytes": coordinator,
        "worker_base_bytes": worker_base,
        "pool_bytes_per_worker": pool_bytes,
    }


def run_reinjection(
    config: dict, run_root: Path, output: Path | None = None, *, start_at: ValidationStep = ValidationStep.INPUTS
) -> Path:
    """Measure peptide recovery and check reference explanations for AlphaNovo matches.

    Parameters
    ----------
    config : dict
        Analysis paths, search settings and available worker memory.
    run_root : Path
        Analysis directory with search reports and the shared reference index.
    output : Path, optional
        Directory for spectrum comparisons and recovery tables.
    start_at : ValidationStep
        Start with inputs, group saved spectra, or assess already grouped spectra.

    Returns
    -------
    Path
        Directory containing results for each spectrum, peptide and held-out fold."""
    memory_plan = _worker_memory_plan(
        config["resources"]["memory_gb"] * 1024**3,
        config["resources"]["workers"],
        config["resources"]["owner_block_size"],
    )
    root = (run_root / "validation/reinjection" if output is None else output).resolve()
    root.mkdir(parents=True, exist_ok=start_at != ValidationStep.INPUTS)
    accepted = (
        prepare_validation_inputs(run_root, root)
        if start_at == ValidationStep.INPUTS
        else results._accepted_inputs(root)
    )
    workers = memory_plan["workers"]
    if start_at == ValidationStep.INPUTS:
        runs = [row["run"] for row in accepted["runs"]]
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            for _run in pool.map(partial(_cache_task, root), runs):
                logger.info("Cached a complete held-out acquisition")
    index = Path(accepted["reference"])
    block_size = config["resources"]["owner_block_size"]
    if start_at != ValidationStep.ASSESSMENT:
        results.prepare_assessment(
            root=root,
            index=index,
            block_size=block_size,
            memory_bytes=config["resources"]["memory_gb"] * 1024**3 // 2,
            reuse_pools=start_at == ValidationStep.SPECTRA,
        )
    prepared = read_json(root / "results/assessment_inputs/COMPLETE.json")
    pending = [
        shard
        for shard in range(prepared["blocks"])
        if not (root / f"results/assessment_parts/{shard}/COMPLETE.json").is_file()
    ]
    action = partial(_assessment_task, root, index, block_size, memory_plan["pool_bytes_per_worker"])
    # Spectrum preparation initializes OpenMP; fork would inherit its runtime state.
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for _shard in pool.map(action, pending):
            logger.info("Completed a whole held-out owner block")
    results.merge_assessment(root=root, index=index, block_size=block_size)
    report = _report(root)
    write_json(
        root / "COMPLETE.json",
        {
            "status": "complete",
            "acceptance": REPORTED_PSM_ACCEPTANCE,
            "memory_plan": memory_plan,
            "inputs": accepted,
            "report": str(report),
            "qualification": QUALIFICATION,
        },
    )
    return root
