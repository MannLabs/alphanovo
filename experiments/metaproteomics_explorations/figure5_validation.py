"""Assess fresh held-out reinjection owners against complete reference evidence."""

import copy
import json
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from loguru import logger

from alphanovo.utils.entrapment import REPORTED_PSM_ACCEPTANCE
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import reinjection_index as index_io
from experiments.metaproteomics_explorations import reinjection_provenance as provenance
from experiments.metaproteomics_explorations import reinjection_raw_cache as raw_cache
from experiments.metaproteomics_explorations import reinjection_results as results
from experiments.metaproteomics_explorations import reinjection_screen as screen
from experiments.metaproteomics_explorations import reinjection_screen_workflow as screen_workflow
from experiments.metaproteomics_explorations.figure5_inputs import read_json, write_json
from experiments.metaproteomics_explorations.figure5_search_results import POLICY, REPORT_SCHEMA, RESULTS_SCHEMA

QUALIFICATION = (
    "Discovery-only candidate screening; absence and non-recovery require completed evidence. "
    "Invalid and incomplete owners remain explicit. Technical injections are not biological replicates."
)
SEARCH_NAMES = {f"crossfit_{fold}_{mode}" for fold in "ABC" for mode in ("standard", "augmented")}


def _copy(source: Path, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as original, destination.open("xb") as target:
        shutil.copyfileobj(original, target, length=8 * 1024 * 1024)
    return str(destination)


def _products(offered: pd.DataFrame, retained: pd.DataFrame) -> pd.DataFrame:
    if retained.candidate_id.duplicated().any() or retained.protein_id.duplicated().any():
        raise ValueError("Candidate/accession ownership is ambiguous")
    if not offered.candidate_id.eq(offered.protein_id).all():
        raise ValueError("Native report candidate IDs must equal the reported FASTA accession")
    if set(offered.protein_id) - set(retained.protein_id):
        raise ValueError("Native products contain a candidate outside the retained population")
    products = offered.copy()
    products["native_report_candidate_id"] = products.candidate_id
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
        if report["schema"] != REPORT_SCHEMA or report["status"] != "complete" or report["policy"] != POLICY:
            raise ValueError("Candidate products require a complete intact native report")
        if report["inputs"]["prepared"] != str(run_root / "PREPARED.json"):
            raise ValueError("Native products belong to another prepared candidate population")
        source = Path(report["outputs"]["searchable_products"])
        offered = _products(pd.read_parquet(source), retained)
        retained["fold"], offered["fold"] = fold, fold
        searchable = offered.loc[offered.searchable, "protein_id"]
        retained["full_length_searchable"] = retained.protein_id.isin(searchable)
        retained["has_searchable_product"] = retained.full_length_searchable
        candidates.append(retained)
        products.append(offered)
        bindings[fold] = {"population": population, "report": str(report_path)}
    return pd.concat(candidates, ignore_index=True), pd.concat(products, ignore_index=True), bindings


def _preflight(prepared: dict, raw: dict, metadata: dict, root: Path) -> dict:
    rows = {row["name"]: row for row in prepared["searches"]}
    workflow = rows["crossfit_A_standard"]["settings"]
    chemistry = {key: value for key, value in workflow.items() if key.startswith("msfragger.")}
    if any(
        {key: value for key, value in rows[name]["settings"].items() if key.startswith("msfragger.")} != chemistry
        for name in SEARCH_NAMES
    ):
        raise ValueError("Matched held-out searches change native chemistry")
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
        "status": "complete",
        "root": str(root),
        "basis": metadata["inputs"][0],
        "runs": technical,
        "folds": raw["folds"],
        "settings": {"workflow": workflow, "acceptance": REPORTED_PSM_ACCEPTANCE},
        "execution": "fresh_raw_inputs",
    }


def _report_sources(run_root: Path, prepared: dict, summary: dict, frame: pd.DataFrame) -> None:
    rows = [row for row in prepared["searches"] if row["name"] in SEARCH_NAMES]
    if len(rows) != len(SEARCH_NAMES) or {row["name"] for row in rows} != SEARCH_NAMES:
        raise ValueError("Prepared population must own exactly six held-out searches")
    completions = summary["inputs"]["search_reports"]
    if not completions.keys() >= SEARCH_NAMES:
        raise ValueError("Summary must bind all six completed held-out report receipts")
    preparation = str(run_root / "PREPARED.json")
    counts = frame.search_name.value_counts()
    for row in rows:
        name = row["name"]
        path = run_root / "reporting/searches" / name / "COMPLETE.json"
        identity = completions[name]
        if Path(identity).resolve() != path.resolve():
            raise ValueError("Held-out report receipt belongs to another search workspace")
        record = read_json(Path(identity))
        search = str(run_root / "searches" / name / "COMPLETE.json")
        if (
            record["schema"] != REPORT_SCHEMA
            or record["status"] != "complete"
            or record["search_name"] != name
            or record["policy"] != POLICY
            or record["inputs"]["prepared"] != preparation
            or record["inputs"]["search_complete"] != search
            or record["run_stems"] != row["run_stems"]
        ):
            raise ValueError("Held-out report ownership, preparation or scientific policy differs")
        accepted = record["outputs"]["accepted"]
        path = Path(accepted)
        expected = record["counts"].get("accepted_psms", 0)
        with pq.ParquetFile(path) as parquet:
            actual = parquet.metadata.num_rows
        if type(expected) is not int or expected < 0 or actual != expected or int(counts.get(name, 0)) != expected:
            raise ValueError("Held-out accepted PSM counts differ from the completed native report")
        if not set(frame.loc[frame.search_name.eq(name), "run"]) <= set(row["run_stems"]):
            raise ValueError("Held-out observation owner belongs to another acquisition cohort")


def prepare_validation_inputs(run_root: Path, output: Path) -> dict:
    """Bind fresh accepted reports to their own discovery candidates and acquisitions.

    Parameters
    ----------
    run_root : Path
        Completed raw-input preparation and scoped scientific reports.
    output : Path
        New private validation workspace.

    Returns
    -------
    dict
        Accepted owner and candidate table identities for exhaustive assessment.
    """
    prepared = read_json(run_root / "PREPARED.json")
    raw = read_json(Path(prepared["raw_inputs"]))
    if prepared["execution"] != "fresh_raw_inputs" or prepared["acceptance"] != REPORTED_PSM_ACCEPTANCE:
        raise ValueError("Validation requires fresh raw inputs and the inclusive reported PSM acceptance policy")
    summary_path = run_root / "reporting/summary/COMPLETE.json"
    summary = read_json(summary_path)
    if summary["schema"] != RESULTS_SCHEMA or summary["status"] != "complete" or summary["policy"] != POLICY:
        raise ValueError("Held-out reporting has not completed")
    if summary["scope"] != "all" or summary["inputs"]["prepared"] != str(run_root / "PREPARED.json"):
        raise ValueError("Held-out report aggregation belongs to another preparation or search scope")
    source = Path(summary["outputs"]["reinjection_observations"])
    frame = pd.read_parquet(source)
    allowed = SEARCH_NAMES | {f"all12_{fold}" for fold in "ABC"}
    declared = {row["name"] for row in prepared["searches"]}
    if not set(frame.search_name) <= allowed & declared:
        raise ValueError("Fresh reinjection observations contain a foreign search name")
    frame = frame.loc[frame.search_name.isin(SEARCH_NAMES)].copy()
    if frame.observation_id.duplicated().any():
        raise ValueError("Fresh held-out observations repeat a physical owner")
    _report_sources(run_root, prepared, summary, frame)
    reference = Path(prepared["candidate_populations"]["A"]["reference"])
    metadata = index_io.reference_metadata(reference)
    index = output / "screen/index/reference.json"
    _copy(reference, index)
    write_json(output / "preflight/COMPLETE.json", _preflight(prepared, raw, metadata, output))
    searches = []
    for name in sorted(SEARCH_NAMES):
        _, fold, mode = name.split("_")
        searches.append(
            _copy(run_root / f"searches/{name}/COMPLETE.json", output / f"searches/{fold}/{mode}/COMPLETE.json")
        )
    candidates, products, bindings = _candidate_tables(prepared, run_root)
    destination = output / "results/accepted"
    destination.mkdir(parents=True)
    tables = {"observations": frame, "candidates": candidates, "searchable_products": products}
    for name, table in tables.items():
        table.to_parquet(destination / f"{name}.parquet", index=False)
    record = {
        "status": "complete",
        "schema": "figure5_validation_inputs/v1",
        "retention": bindings,
        "preflight": str(output / "preflight/COMPLETE.json"),
        "searches": searches,
        "acceptance": REPORTED_PSM_ACCEPTANCE,
        "source": str(summary_path),
        "outputs": {name: str(destination / f"{name}.parquet") for name in tables},
    }
    write_json(destination / "COMPLETE.json", record)
    results._accepted_inputs(output)
    return record


def _scientific_result(result: dict) -> dict:
    computational = {"forms_examined", "forms_compatible_precursor", "forms_compatible_nominal", "graph_states"}
    value = copy.deepcopy(result)
    for key in ("coverage", "package_coverage"):
        value[key] = {name: item for name, item in value[key].items() if name not in computational}
    return value


def _probe_observations(root: Path, count: int) -> tuple[list, dict]:
    preflight, accepted, accepted_identity = results._accepted_inputs(root)
    frame = pd.read_parquet(accepted["outputs"]["observations"])
    plus = frame.loc[frame.accepted & frame.arm.eq("augmented")]
    caches = results._assessment_caches(root, preflight, accepted_identity, frame, set(plus.run))
    settings = screen_workflow.settings(preflight)
    observations, invalid = [], []
    for run, group in plus.groupby("run", sort=True):
        selected = group.sort_values("observation_id").head(count * 2)
        translated = results._translated(selected)
        cache = caches[run]
        for spectrum in raw_cache.read_cached(Path(cache["cache"]), set(map(int, selected.scan))):
            for row in selected.loc[selected.scan.eq(spectrum["scan"])].to_dict("records"):
                value = translated[row["observation_id"]] | {"precursor_mz": spectrum["precursor_mz"]}
                observation = screen.observation_from_evidence(value, row["fold"], spectrum)
                try:
                    results.validate_psm_precursor(json.loads(row["psm_raw"]), spectrum, observation, settings)
                except (ValueError, KeyError) as error:
                    invalid.append({"observation_id": row["observation_id"], "reason": str(error)})
                    continue
                observations.append(observation)
                if len(observations) == count:
                    return observations, {"raw_caches": caches, "invalid_probe_candidates": invalid}

    if not observations:
        raise ValueError("Fresh accepted cohort has no valid owner for the direct scientific comparison")
    return observations, {"raw_caches": caches, "invalid_probe_candidates": invalid}


def _export_digest(config: dict, run_root: Path, destination: Path) -> tuple[dict, dict]:
    parameters = run_root / "searches/crossfit_A_standard/fragger.params"
    inputs = {
        "engine": str(Path(config["tools"]["msfragger"])),
        "parameters": str(parameters),
        "java": str(Path(config["tools"]["java_home"]) / "bin/java"),
    }
    command = [
        str(Path(config["tools"]["java_home"]) / "bin/java"),
        "-cp",
        inputs["engine"],
        str(Path(__file__).with_name("NativeSearchSpace.java")),
        "--digest-definition",
        str(parameters),
        str(destination),
    ]
    with destination.with_suffix(".log").open("x") as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)  # noqa: S603 -- explicit native engine and generated parameters
    native = read_json(destination)
    return native, {
        "status": "complete",
        "output": str(destination),
        "inputs": inputs,
        "actual_search_parameters": inputs["parameters"],
        "only_computational_parameter_changes": [],
    }


def _validate_science(config: dict, run_root: Path, root: Path) -> Path:
    destination = root / "provenance"
    destination.mkdir()
    native, exported = _export_digest(config, run_root, destination / "NATIVE_DIGEST.json")
    settings = screen_workflow.settings(read_json(root / "preflight/COMPLETE.json"))
    screen.validate_native_digest(native, settings)
    index = root / "screen/index/reference.json"
    cached = read_json(index)["native_digest"]
    if {key: value for key, value in native.items() if key != "origin"} != {
        key: value for key, value in cached.items() if key != "origin"
    }:
        raise ValueError("Actual native chemistry differs from the complete reference definition")
    write_json(destination / "NATIVE_DIGEST_EXPORT.json", exported)
    write_json(destination / "SCIENTIFIC_DEFINITIONS.json", screen.current_scientific_definitions())
    observations, ownership = _probe_observations(root, 8)
    try:
        cohort, counters = index_io.screen_complete_cohort(observations, index, settings)
        scalar = [index_io.screen_complete_reference(owner, index, settings) for owner in observations]
        if list(map(_scientific_result, cohort)) != list(map(_scientific_result, scalar)):
            raise ValueError("Complete cohort screening differs from complete scalar screening")
    finally:
        index_io.finalize_reference(index)
    write_json(
        destination / "DIRECT_COMPARISON.json",
        {
            "passed": True,
            "observation_ids": [owner.observation_id for owner in observations],
            "ownership": ownership,
            "counters": counters,
            "cohort": cohort,
            "scalar": scalar,
        },
    )
    path = destination / "SCREEN_VALIDATION.json"
    write_json(
        path,
        {
            "status": "complete",
            "package_boundary": {
                "rewrites": "Ordered package substitutions with inert native U/O barriers",
                "chemistry": "AlphaBase fragments and enabled native chemistry",
                "ownership": "Physical native scan, charge, precursor and isotope windows",
                "coverage": "Complete occurrence/catalogue union; resources never certify absence",
            },
            "scientific_definitions": str(destination / "SCIENTIFIC_DEFINITIONS.json"),
            "native_digest": exported["output"],
            "native_digest_export": str(destination / "NATIVE_DIGEST_EXPORT.json"),
            "direct_comparison": {"passed": True, "cases": len(observations)},
            "evidence": {"direct_comparison": str(destination / "DIRECT_COMPARISON.json")},
        },
    )
    provenance.validate_screen_proof(root)
    return path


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
    _, accepted, accepted_identity = results._accepted_inputs(root)
    assessment = read_json(root / "results/assessment/COMPLETE.json")
    if assessment["accepted"] != accepted_identity:
        raise ValueError("Assessment belongs to another accepted population")
    provenance.validate_screen_proof(root)

    observations = pd.read_parquet(assessment["outputs"]["observations"])
    original = pd.read_parquet(accepted["outputs"]["observations"])

    def ordered(table: pd.DataFrame) -> pd.DataFrame:
        return table.sort_values("observation_id").reset_index(drop=True)

    if observations.observation_id.duplicated().any() or not ordered(original).equals(
        ordered(observations[list(original)])
    ):
        raise ValueError("Assessment changed accepted observation ownership or fields")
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
    results.peptide_table(observations).to_parquet(output / "peptides.parquet", index=False)
    states = plus[["reference_state", "comparison_state", "recovery_state"]]
    write_json(
        output / "COMPLETE.json",
        {
            "status": "complete",
            "acceptance": REPORTED_PSM_ACCEPTANCE,
            "scientific_coverage_complete": not bool(states.isin({"incomplete", "invalid"}).any().any()),
            "qualification": QUALIFICATION,
            "preflight": accepted["preflight"],
            "assessment": str(root / "results/assessment/COMPLETE.json"),
            "state_counts": {column: states[column].value_counts().to_dict() for column in states},
            "outputs": {path.name: str(path) for path in output.glob("*.parquet")},
            "fold_summary": str(output / "per_fold.csv"),
        },
    )
    return output / "COMPLETE.json"


def _cache_task(root: Path, run: str) -> None:
    results.cache_assessment(root=root, run=run)


def _assessment_task(  # noqa: PLR0913 -- explicit stage inputs and per-worker limits
    root: Path, index: Path, validation: Path, block_size: int, memory_bytes: int, shard: int
) -> None:
    results.assess(
        root=root, index=index, validation=validation, block_size=block_size, memory_bytes=memory_bytes, shard=shard
    )


def _worker_memory_plan(memory_bytes: int, workers: int, block_size: int) -> dict:
    """Reserve coordinator/owner working space before dividing fold-pool RAM."""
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


def run_reinjection(config: dict, run_root: Path, output: Path | None = None) -> Path:
    """Compute held-out recovery with exhaustive, observation-owned assessments.

    Parameters
    ----------
    config : dict
        Explicit raw configuration, native tools and bounded worker resources.
    run_root : Path
        Completed preparation, native searches and qualifying scientific reports.
    output : Path, optional
        New private processing directory. The workflow publishes completed bytes.

    Returns
    -------
    Path
        Completed validation family, including recovery tables and state counts.
    """
    memory_plan = _worker_memory_plan(
        config["resources"]["memory_gb"] * 1024**3,
        config["resources"]["workers"],
        config["resources"]["owner_block_size"],
    )
    root = (run_root / "validation/reinjection" if output is None else output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    accepted = prepare_validation_inputs(run_root, root)
    runs = [row["run"] for row in read_json(root / "preflight/COMPLETE.json")["runs"]]
    workers = memory_plan["workers"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _run in pool.map(partial(_cache_task, root), runs):
            logger.info("Cached a complete held-out acquisition")
    validation = _validate_science(config, run_root, root)
    index = root / "screen/index/reference.json"
    block_size = config["resources"]["owner_block_size"]
    results.prepare_assessment(
        root=root,
        index=index,
        validation=validation,
        block_size=block_size,
        memory_bytes=config["resources"]["memory_gb"] * 1024**3 // 2,
    )
    prepared = read_json(root / "results/assessment_inputs/COMPLETE.json")
    action = partial(_assessment_task, root, index, validation, block_size, memory_plan["pool_bytes_per_worker"])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _shard in pool.map(action, range(prepared["blocks"])):
            logger.info("Completed a whole held-out owner block")
    results.merge_assessment(root=root, index=index, validation=validation, block_size=block_size)
    report = _report(root)
    write_json(
        root / "COMPLETE.json",
        {
            "status": "complete",
            "acceptance": REPORTED_PSM_ACCEPTANCE,
            "execution": "fresh_raw_inputs",
            "memory_plan": memory_plan,
            "inputs": accepted,
            "report": str(report),
            "qualification": QUALIFICATION,
        },
    )
    return root
