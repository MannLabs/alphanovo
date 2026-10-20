"""Screen physical discovery owners once, then retain candidates by population."""

import json
import re
import shutil
import subprocess
from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger

from alphanovo.cli import dda_search
from alphanovo.tokenizers.tokenizers import Alphabet
from experiments.metaproteomics_explorations import figure5_search_results as reporting
from experiments.metaproteomics_explorations import reinjection_catalog as catalog
from experiments.metaproteomics_explorations import reinjection_index as indexes
from experiments.metaproteomics_explorations import reinjection_raw_cache as raw_cache
from experiments.metaproteomics_explorations import reinjection_screen as screen
from experiments.metaproteomics_explorations.figure5_inputs import read_json, write_json
from experiments.metaproteomics_explorations.reinjection_screen_workflow import settings as workflow_settings
from experiments.metaproteomics_explorations.validation import require


def source_observation(row: dict, raw: dict, alphabet: Alphabet) -> screen.ScreenObservation:
    """Bind saved token names and acquisition bytes to one physical prediction."""
    tokens = re.findall(r"\[[^\]]+\]|.", row["modified_sequence"])
    ids = [alphabet.tok_to_idx[token] for token in tokens]
    sequence, mods, sites = alphabet.tokens_to_mod_annotations(ids)
    require(
        "".join(alphabet.apply_modifications(sequence, mods, sites)) == row["modified_sequence"]
        and sequence == row["sequence"],
        "Prediction vocabulary or modified form disagrees with the package",
    )
    require(row["spec_idx"] == raw["scan"] and row["charge"] == raw["charge"], "Physical spectrum mismatch")
    require(np.float32(row["precursor_mz"]) == np.float32(raw["precursor_mz"]), "Physical precursor mismatch")
    return screen.ScreenObservation(
        row["observation_id"],
        row["fold"],
        row["run"],
        raw["scan"],
        sequence,
        mods,
        sites,
        raw["precursor_mz"],
        raw["charge"],
        raw["peak_mz"],
        raw["peak_intensity"],
    )


def _reference_part(task: tuple) -> int:
    partitioning, shard, root, settings, digest, memory_bytes = task
    stage = root / "partitions" / str(shard)
    stage.mkdir(parents=True)
    coverage = indexes.build_partition(
        partitioning,
        shard,
        stage / "reference.json",
        settings,
        native_digest=digest,
        memory_bytes=memory_bytes,
    )
    write_json(
        stage / "COMPLETE.json",
        {
            "binding": {
                "partitioning": str(partitioning),
                "shard": shard,
                "settings": asdict(settings),
            },
            "coverage": coverage,
            "outputs": {"index": str(stage / "reference.json")},
        },
    )
    return shard


def prepare_reference(config: dict, inputs: dict) -> tuple[Path, screen.ScreenSettings]:
    """Build complete native digestion and mass catalogues from explicit FASTAs.

    Parameters
    ----------
    config : dict
        Resolved raw workflow configuration and allocated CPU/memory resources.
    inputs : dict
        Completed raw-input identities.

    Returns
    -------
    tuple of Path and ScreenSettings
        Composite reference descriptor and its native scientific settings.
    """
    root = Path(config["output_root"]) / "screening" / "reference"
    root.mkdir(parents=True, exist_ok=False)
    bindings = {name: inputs["sources"][f"search.{name}"] for name in ("parameters", "workflow")}
    for name, identity in bindings.items():
        require(Path(config["search"][name]).resolve() == Path(identity), "Screen search input differs")

    bindings.update(
        java=str(Path(config["tools"]["java_home"]) / "bin/java"),
        engine=str(Path(config["tools"]["msfragger"])),
    )
    parameters = Path(config["search"]["parameters"])
    native = reporting._native_settings(parameters, parameters)
    settings = reporting._screen_settings(native)
    workflow = dda_search._workflow_fields(Path(config["search"]["workflow"]))[1]
    require(
        asdict(settings) == asdict(workflow_settings({"settings": {"workflow": workflow}})),
        "Native parameters and workflow have different scientific constraints",
    )
    expected = {
        "precursor_mass_units": "1",
        "fragment_mass_units": "1",
        "calibrate_mass": "0",
        "fragment_ion_series": "b,y",
        "search_enzyme_cut_1": "KR",
        "search_enzyme_nocut_1": "",
        "search_enzyme_sense_1": "C",
        "search_enzyme_cut_2": "",
        "num_enzyme_termini": "2",
        "clip_nTerm_M": "1",
        "override_charge": "0",
        "max_fragment_charge": "2",
        "isotope_error": "0/1/2/3",
    }
    require(all(native[key] == value for key, value in expected.items()), "Unsupported native screening chemistry")
    digest = root / "native_digest.json"
    subprocess.run(  # noqa: S603 -- explicit native tools and resolved input paths
        [
            str(Path(config["tools"]["java_home"]) / "bin/java"),
            "-cp",
            config["tools"]["msfragger"],
            str(Path(__file__).with_name("NativeSearchSpace.java")),
            "--digest-definition",
            str(parameters),
            str(digest),
        ],
        check=True,
    )
    common = root / "reference.faa"
    with common.open("xb") as destination:
        for name in ("microbial", "human", "contaminant"):
            identity = inputs["sources"][f"references.{name}"]

            with Path(identity).open("rb") as source:
                shutil.copyfileobj(source, destination, length=8 * 1024 * 1024)
            destination.write(b"\n")

    indexes.prepare_partitions(common, root, config["resources"]["reference_partitions"])
    partitioning = root / "PARTITIONS.json"
    workers = min(config["resources"]["workers"], config["resources"]["reference_partitions"])
    # Reserve the remaining stage memory for native digestion and worker runtimes.
    memory_bytes = config["resources"]["memory_gb"] * 1024**3 // (2 * workers)
    tasks = [
        (partitioning, shard, root, settings, digest, memory_bytes)
        for shard in range(config["resources"]["reference_partitions"])
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for shard in pool.map(_reference_part, tasks, chunksize=1):
            logger.info("Completed native reference partition {}", shard)
    reference = indexes.merge_partitions(partitioning, root, settings)
    metadata = read_json(reference)
    for part in metadata["partitions"]:
        stage = root / "partitions" / str(part["shard"])
        binding = stage / "catalog_source.json"
        write_json(binding, part)
        report = stage / "CATALOG.json"
        catalog.build_catalog(binding, stage / "catalog.json", report)
        part.update(catalog.validate_catalog(Path(part["index"]), report))
    complete = root / "screen_reference.json"
    metadata["native_digest_inputs"] = bindings
    write_json(complete, metadata)
    return complete, settings


def _screen_block(task: tuple) -> list[dict]:
    reference, settings, owners = task
    results, _ = indexes.screen_complete_cohort(owners, reference, settings)

    return results


def _owner_blocks(frame: pd.DataFrame, cache: Path, block_size: int) -> Iterator[list[screen.ScreenObservation]]:
    require(block_size > 0, "Owner blocks require a positive bound")
    alphabet = Alphabet()
    by_scan = defaultdict(list)
    for row in frame.to_dict("records"):
        by_scan[int(row["spec_idx"])].append(row)
    owners = []
    for raw in raw_cache.read_cached(cache, set(by_scan)):
        for row in by_scan[raw["scan"]]:
            owners.append(source_observation(row, raw, alphabet))
            if len(owners) == block_size:
                yield owners
                owners = []
    if owners:
        yield owners


def _bounded_screen(
    blocks: Iterator[list[screen.ScreenObservation]],
    reference: Path,
    settings: screen.ScreenSettings,
    pool: ProcessPoolExecutor,
    workers: int,
) -> Iterator[tuple[list[screen.ScreenObservation], list[dict]]]:
    pending = {}
    for block in blocks:
        future = pool.submit(_screen_block, (reference, settings, block))
        pending[future] = block
        if len(pending) >= workers * 2:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for finished in done:
                yield pending.pop(finished), finished.result()
    for finished, block in pending.items():
        yield block, finished.result()


def _run_screen(
    config: dict,
    run: dict,
    reference: Path,
    settings: screen.ScreenSettings,
    pool: ProcessPoolExecutor,
) -> dict:
    stage = Path(config["output_root"]) / "screening" / "runs" / run["run"]
    stage.mkdir(parents=True, exist_ok=False)

    reference_identity = str(reference)
    frame = pd.read_parquet(run["observations"])
    require(not frame["observation_id"].duplicated().any(), "Duplicate physical owner")
    cache = stage / "raw.json"
    raw_cache.build_cache(Path(run["mzml"]), set(map(int, frame["spec_idx"])), cache)
    schema = pa.schema([("observation_id", pa.string()), ("candidate_id", pa.string()), ("status", pa.string())])
    candidates = frame.set_index("observation_id")["candidate_id"].to_dict()
    seen = set()
    with (
        pq.ParquetWriter(stage / "statuses.parquet", schema, compression="zstd") as writer,
        (stage / "witnesses.jsonl").open("x") as witnesses,
    ):
        blocks = _owner_blocks(frame, cache, config["resources"]["owner_block_size"])
        for owners, results in _bounded_screen(blocks, reference, settings, pool, config["resources"]["workers"]):
            rows = []
            for owner, result in zip(owners, results, strict=True):
                require(owner.observation_id not in seen, "Screen repeated an owner")
                seen.add(owner.observation_id)
                require(
                    result["status"] != "incomplete", "Reference coverage interrupted; candidate publication refused"
                )
                rows.append(
                    {
                        "observation_id": owner.observation_id,
                        "candidate_id": candidates[owner.observation_id],
                        "status": result["status"],
                    }
                )
                witnesses.write(json.dumps({"observation_id": owner.observation_id, **result}, allow_nan=False) + "\n")
            writer.write_table(pa.Table.from_pylist(rows, schema=schema))
    require(seen == set(candidates), "Reference screen does not cover every physical owner")

    outputs = {
        name: str(stage / filename)
        for name, filename in (("statuses", "statuses.parquet"), ("witnesses", "witnesses.jsonl"), ("raw", "raw.json"))
    }
    write_json(
        stage / "COMPLETE.json",
        {
            "status": "complete",
            "run": run["run"],
            "owners": len(seen),
            "inputs": {"observations": run["observations"], "raw": run["mzml"], "reference": reference_identity},
            "outputs": outputs,
        },
    )
    return outputs


def population_candidates(runs: list[dict], screens: dict, selected: set[str]) -> pd.DataFrame:
    """Retain a sequence only when every selected owner is a complete negative."""
    known = {run["run"] for run in runs}
    require(len(known) == len(runs) and selected <= known, "Discovery population contains unknown or repeated runs")
    counts = {}
    literals = defaultdict(set)
    for run in runs:
        if run["run"] not in selected:
            continue

        owners = pd.read_parquet(
            run["observations"], columns=["observation_id", "candidate_id", "normalized_sequence", "sequence"]
        )
        statuses = pd.read_parquet(screens[run["run"]]["statuses"])
        joined = owners.merge(
            statuses, on=["observation_id", "candidate_id"], how="outer", validate="one_to_one", indicator=True
        )
        require(joined["_merge"].eq("both").all(), "Candidate screen ownership differs")
        for row in joined.itertuples():
            require(
                row.status in {"complete_hit", "complete_no_hit", "invalid"}, "Incomplete or unknown discovery state"
            )
            sequence, states, count = counts.get(row.candidate_id, (row.normalized_sequence, set(), 0))
            require(sequence == row.normalized_sequence, "Candidate ID combines distinct sequences")
            states.add(row.status)
            literals[row.candidate_id].add(row.sequence)
            counts[row.candidate_id] = sequence, states, count + 1
    return pd.DataFrame(
        [
            {
                "candidate_id": key,
                "normalized_sequence": sequence,
                "sequence": sequence,
                "literal_sequences": json.dumps(sorted(literals[key])),
                "status_set": ",".join(sorted(states)),
                "retained": states == {"complete_no_hit"},
                "observation_count": count,
            }
            for key, (sequence, states, count) in sorted(counts.items())
        ],
        columns=[
            "candidate_id",
            "normalized_sequence",
            "sequence",
            "literal_sequences",
            "status_set",
            "retained",
            "observation_count",
        ],
    )


def prepare_candidates(config: dict, inputs: dict) -> dict:
    """Screen the full cohort once and publish the five discovery populations.

    Parameters
    ----------
    config : dict
        Resolved raw workflow configuration.
    inputs : dict
        Completed physical input preparation.

    Returns
    -------
    dict
        Literal target FASTAs, retention tables and immutable owner evidence by scope.
    """
    reference, settings = prepare_reference(config, inputs)
    with ProcessPoolExecutor(max_workers=config["resources"]["workers"]) as pool:
        screens = {run["run"]: _run_screen(config, run, reference, settings, pool) for run in inputs["runs"]}
    indexes.finalize_reference(reference)
    technical = {run["run"] for run in inputs["runs"] if run["group"] == "Technical"}
    scopes = {
        "pooled": {run["run"] for run in inputs["runs"]},
        "all12": technical,
        **{fold: set(split["discovery"]) for fold, split in inputs["folds"].items()},
    }
    populations = {}
    for scope, selected in scopes.items():
        stage = Path(config["output_root"]) / "candidates" / scope
        stage.mkdir(parents=True)
        retention = population_candidates(inputs["runs"], screens, selected)
        retention["protein_id"] = retention["candidate_id"].map(lambda value: f"a|alphanovo_{scope}_{value}")
        retention.to_parquet(stage / "retention.parquet", index=False)
        with (stage / "targets.faa").open("x") as handle:
            for row in retention.loc[retention["retained"]].itertuples():
                handle.write(f">{row.protein_id}\n{row.sequence}\n")
        populations[scope] = {
            name: str(stage / filename)
            for name, filename in (("targets", "targets.faa"), ("retention", "retention.parquet"))
        }
        populations[scope]["reference"] = str(reference)
        write_json(
            stage / "COMPLETE.json",
            {
                "status": "complete",
                "scope": scope,
                "runs": sorted(selected),
                "outputs": populations[scope],
                "reference": str(reference),
                "screens": {run: screens[run] for run in sorted(selected)},
            },
        )
    write_json(
        Path(config["output_root"]) / "candidates" / "COMPLETE.json",
        {
            "status": "complete",
            "populations": populations,
            "screens": screens,
            "reference": str(reference),
            "settings": asdict(settings),
        },
    )
    return populations
