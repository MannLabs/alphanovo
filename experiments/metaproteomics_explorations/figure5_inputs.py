"""Prepare Figure 5 directly from prediction CSVs and physical acquisitions."""

import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from alphanovo.cli import dda_search
from alphanovo.utils.data import (
    PREDICTION_COLUMN_BAGS,
    PREDICTION_COLUMN_PEPTIDE_MODIFIED,
    PREDICTION_COLUMN_PEPTIDE_UNMODIFIED,
    PREDICTION_COLUMN_SCORE,
)
from alphanovo.utils.entrapment import REPORTED_PSM_ACCEPTANCE
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import file_relations as relations
from experiments.metaproteomics_explorations.manuscript import MIN_LENGTH, MIN_RESOLVED, MIN_SCORE
from scripts.dda_search import peptide_inputs

INPUT_SCHEMA = "figure5_raw_inputs/v1"
PREPARATION_SCHEMA = "fig5_intact_search_preparation/v1"
EXECUTION = "fresh_raw_inputs"
GROUPS = {"Technical": 12, "Workflow": 15, "Intra": 11, "Inter": 10}
CANDIDATE_SCOPES = ("pooled", "A", "B", "C", "all12")
SELECTION = {"min_score": MIN_SCORE, "min_length": MIN_LENGTH, "min_resolved": MIN_RESOLVED}
FOLDS = {"A": [1, 4, 7, 10], "B": [2, 5, 8, 11], "C": [3, 6, 9, 12]}
REPORT_OVERRIDES = {
    "phi-report.pep-level-summary": "true",
    "phi-report.print-decoys": "true",
    "percolator.keep-tsv-files": "true",
}
RETENTION = "retain normalized sequence only when every eligible discovery observation is complete_no_hit; any complete_hit, incomplete or invalid excludes; retain literal forms and ownership separately"
PREDICTION_COLUMNS = frozenset(
    {
        PREDICTION_COLUMN_BAGS,
        PREDICTION_COLUMN_PEPTIDE_MODIFIED,
        PREDICTION_COLUMN_PEPTIDE_UNMODIFIED,
        PREDICTION_COLUMN_SCORE,
    }
)


def read_json(path: Path) -> dict:
    """Read a required JSON object."""
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object: {path}")
    return value


def write_json(path: Path, value: dict) -> None:
    """Write a new completed record without replacing an existing artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def _path(value: str, parent: Path, *, directory: bool = False) -> str:
    path = Path(value).expanduser()
    path = (parent / path).resolve() if not path.is_absolute() else path.resolve()
    if not (path.is_dir() if directory else path.is_file()):
        raise ValueError(f"Required input {'directory' if directory else 'file'} is missing: {path}")
    return str(path)


def _resolve_paths(value: dict, parent: Path) -> None:
    groups = {
        "references": ("microbial", "human", "contaminant", "uhgp100", "uniref100"),
        "taxonomy": ("nodes", "names", "merged", "deleted"),
        "linkage": ("uhgp90", "uhgp100"),
        "search": ("workflow", "parameters"),
        "tools": ("fragpipe", "msfragger", "philosopher", "svg_renderer"),
    }
    for group, names in groups.items():
        for name in names:
            value[group][name] = _path(value[group][name], parent)
    for name in ("cohort", "food_catalogue"):
        value[name] = _path(value[name], parent)
    for name in ("tools_folder", "java_home"):
        value["tools"][name] = _path(value["tools"][name], parent, directory=True)
    for name in ("output_root", "scratch_root"):
        supplied = Path(value[name]).expanduser()
        value[name] = str((parent / supplied).resolve() if not supplied.is_absolute() else supplied.resolve())


def load_config(path: Path) -> dict:
    """Resolve explicit raw-input paths relative to a Figure 5 YAML file.

    Parameters
    ----------
    path : Path
        Configuration containing cohort, references, search, tools and resources.

    Returns
    -------
    dict
        Resolved configuration. Missing settings fail before artifact creation.
    """
    path = path.resolve(strict=True)
    value = OmegaConf.to_container(OmegaConf.load(path), resolve=True, throw_on_missing=True)
    if not isinstance(value, dict):
        raise TypeError("Figure 5 configuration must be a mapping")
    _resolve_paths(value, path.parent)
    if (
        value["search"]["experiment"] in {"", ".", ".."}
        or Path(value["search"]["experiment"]).name != value["search"]["experiment"]
    ):
        raise ValueError("Search experiment must be one relative directory name")
    validate_resources(value["resources"])
    value["configuration"] = str(path)
    return value


def validate_resources(resources: dict) -> None:
    """Require finite positive execution limits and a fitting native worker pool."""
    for name in (
        "cpus",
        "memory_gb",
        "workers",
        "ram_gb",
        "timeout_minutes",
        "inventory_workers",
        "inventory_heap_gb",
        "native_threads",
        "reference_partitions",
        "owner_block_size",
    ):
        if type(resources[name]) is not int or resources[name] < 1:
            raise ValueError(f"resources.{name} must be a positive integer")
    if resources["workers"] > resources["cpus"]:
        raise ValueError("Worker count exceeds allocated CPUs")
    if resources["ram_gb"] >= resources["memory_gb"]:
        raise ValueError("FragPipe heap must leave memory for Python and native workers")
    dda_search.protein_assignments.validate_inventory_resources(
        workers=resources["inventory_workers"],
        heap_gb=resources["inventory_heap_gb"],
        native_threads=resources["native_threads"],
        cpus=resources["cpus"],
        memory_gb=resources["memory_gb"],
    )


def _cohort_row(row: dict, parent: Path) -> None:
    sample = row["sample"]
    if not sample or Path(sample).name != sample or sample in {".", ".."}:
        raise ValueError("Sample identifiers must be unique file stems")
    row["run"] = sample
    row["prediction_csv"] = _path(row["prediction_csv"], parent)
    row["mzml"] = _path(row["mzml"], parent)
    if Path(row["mzml"]).stem != sample:
        raise ValueError(f"Acquisition stem differs from its declared sample: {sample}")
    if row["group"] == "Technical":
        row["injection"] = int(row["injection"])
    elif row["injection"]:
        raise ValueError("Only technical acquisitions have injection numbers")


def read_cohort(path: Path) -> list[dict]:
    """Validate the complete cohort and its fixed technical discovery folds.

    The CSV columns are ``sample,group,injection,prediction_csv,mzml``. Technical
    injection numbers identify the fixed folds; other groups leave injection blank.
    """
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"sample", "group", "injection", "prediction_csv", "mzml"}
        if reader.fieldnames is None or set(reader.fieldnames) != required:
            raise ValueError(f"Cohort requires exactly these columns: {sorted(required)}")
        rows = list(reader)
    if len(rows) != sum(GROUPS.values()) or len({row["sample"] for row in rows}) != len(rows):
        raise ValueError("Require the complete, unique 48-acquisition cohort")
    if {group: sum(row["group"] == group for row in rows) for group in GROUPS} != GROUPS:
        raise ValueError("Cohort group populations differ from the Figure 5 design")
    if {row["group"] for row in rows} != set(GROUPS):
        raise ValueError("Cohort contains an unknown group")
    for row in rows:
        _cohort_row(row, path.parent)
    technical = [row for row in rows if row["group"] == "Technical"]
    if len(technical) != 12 or {row["injection"] for row in technical} != set(range(1, 13)):
        raise ValueError("Require twelve unique technical injections numbered 1..12")
    return sorted(rows, key=lambda row: row["sample"])


def cohort_folds(rows: list[dict]) -> dict:
    """Return the original disjoint four-held-out/eight-discovery splits."""
    technical = sorted((row for row in rows if row["group"] == "Technical"), key=lambda row: row["injection"])
    return {
        fold: {
            "discovery": [row["sample"] for row in technical if row["injection"] not in injections],
            "heldout": [row["sample"] for row in technical if row["injection"] in injections],
        }
        for fold, injections in FOLDS.items()
    }


def search_populations(rows: list[dict]) -> list[dict]:
    """Describe the eleven independent native search and rescoring populations."""
    all_runs = [row["sample"] for row in rows]
    folds = cohort_folds(rows)
    searches = [
        {
            "name": f"pooled_{condition}",
            "run_stems": all_runs,
            "candidates": None if condition == "standard" else "pooled",
        }
        for condition in ("standard", "augmented")
    ]
    searches.extend(
        {
            "name": f"crossfit_{fold}_{condition}",
            "run_stems": split["heldout"],
            "candidates": None if condition == "standard" else fold,
        }
        for fold, split in folds.items()
        for condition in ("standard", "augmented")
    )
    searches.extend(
        {"name": f"all12_{fold}", "run_stems": split["heldout"], "candidates": "all12"} for fold, split in folds.items()
    )
    return searches


def extract_observations(row: dict, fold: str = "physical") -> pd.DataFrame:
    """Select saved predictions while preserving duplicate physical row owners.

    Eligibility uses all saved rows, the original score/length/resolved-position
    gates and I/L normalization. No beam filtering or peptide deduplication occurs.
    """
    path = Path(row["prediction"])
    frame = pd.read_csv(path)
    missing = PREDICTION_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing analysis prediction columns: {sorted(missing)}")
    frame["prediction_row"] = frame.index
    normalized = frame[PREDICTION_COLUMN_PEPTIDE_UNMODIFIED].astype(str).map(normalize_peptide_sequence)
    resolved = (
        frame[PREDICTION_COLUMN_BAGS].astype("string").str.replace(r"\[[^\]]*\]", "", regex=True).str.count(r"[A-Z]")
    )
    eligible = (
        frame[[PREDICTION_COLUMN_PEPTIDE_UNMODIFIED, PREDICTION_COLUMN_SCORE, PREDICTION_COLUMN_BAGS]]
        .notna()
        .all(axis=1)
    )
    eligible &= normalized.str.fullmatch(r"[A-Z]+", na=False) & normalized.str.len().ge(MIN_LENGTH)
    eligible &= resolved.ge(MIN_RESOLVED) & frame[PREDICTION_COLUMN_SCORE].ge(MIN_SCORE)
    frame = frame.loc[eligible].copy()
    frame["sequence"] = frame[PREDICTION_COLUMN_PEPTIDE_UNMODIFIED]
    frame["normalized_sequence"] = normalized.loc[eligible]
    frame["modified_sequence"] = frame[PREDICTION_COLUMN_PEPTIDE_MODIFIED]
    frame["resolved_positions"] = frame[PREDICTION_COLUMN_BAGS].map(
        lambda value: len(re.findall(r"[A-Z]", re.sub(r"\[[^\]]*\]", "", value)))
    )
    frame["run"], frame["fold"] = row["run"], fold
    frame["observation_id"] = [f"{fold}:{row['run']}:{index}" for index in frame["prediction_row"]]
    frame["candidate_id"] = frame["normalized_sequence"].map(lambda value: hashlib.sha256(value.encode()).hexdigest())
    frame["mzml_path"] = row["mzml"]
    frame["precursor_mz"], frame["charge"] = frame["prec_mz"], frame["prec_charge"]
    return frame


def prepare_inputs(config: dict) -> Path:
    """Extract each eligible physical prediction once and record its input paths."""
    destination = Path(config["output_root"]) / "inputs"
    rows = read_cohort(Path(config["cohort"]))
    sources = {"cohort": config["cohort"], "configuration": config["configuration"]}
    for group in ("references", "taxonomy", "linkage"):
        sources.update({f"{group}.{name}": path for name, path in config[group].items()})
    sources["food_catalogue"] = config["food_catalogue"]
    sources.update({f"search.{name}": config["search"][name] for name in ("workflow", "parameters")})
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "observations").mkdir()
    for row in rows:
        row["prediction"] = row.pop("prediction_csv")
        frame = extract_observations(row)
        target = destination / "observations" / (row["sample"] + ".parquet")
        frame.to_parquet(target, index=False)
        row["observations"] = str(target)
        row["eligible_observations"] = len(frame)
        logger.info("Prepared {}: {} eligible physical observations", row["sample"], len(frame))
    pd.DataFrame([{key: row[key] for key in ("sample", "group", "injection")} for row in rows]).to_csv(
        destination / "cohort.csv", index=False
    )
    value = {
        "schema": INPUT_SCHEMA,
        "status": "complete",
        "execution": EXECUTION,
        "sources": sources,
        "runs": rows,
        "folds": cohort_folds(rows),
        "selection": SELECTION,
        "acceptance": REPORTED_PSM_ACCEPTANCE,
        "retention": RETENTION,
        "searches": search_populations(rows),
    }
    relations.atomic_complete(destination / "COMPLETE.json", value, exclusive=True)
    return destination / "COMPLETE.json"


def _decoys(target: Path, destination: Path, philosopher: Path, scratch: Path) -> None:
    with TemporaryDirectory(prefix="figure5-decoys-", dir=scratch) as temporary:
        workspace = Path(temporary)
        copied = workspace / "targets.faa"
        shutil.copyfile(target, copied)
        for arguments in (("workspace", "--init"), ("database", "--custom", str(copied), "--prefix", "rev_")):
            subprocess.run([str(philosopher), *arguments], cwd=workspace, check=True)  # noqa: S603
        products = list(workspace.glob("*-decoys-targets.faa.fas"))
        if len(products) != 1:
            raise ValueError("Philosopher did not produce exactly one target/decoy FASTA")
        relations._publish(products[0], destination)


def _search_config(config: dict, database: Path, workflow: Path, manifest: Path, name: str) -> DictConfig:
    resources = config["resources"]
    return OmegaConf.create(
        {
            "paths": {
                "target_decoy_fasta": str(database),
                "fragpipe_workflow": str(workflow),
                "fragpipe_manifest": str(manifest),
                "output_dir": str(Path(config["output_root"]) / "searches" / name),
            },
            "tools": {
                **{key: config["tools"][key] for key in ("fragpipe", "tools_folder", "msfragger", "java_home")},
                "ram_gb": resources["ram_gb"],
            },
            "resources": {
                "cpus_per_task": resources["cpus"],
                "mem_gb": resources["memory_gb"],
                "timeout_min": resources["timeout_minutes"],
            },
            "native_inventory": {
                "workers": resources["inventory_workers"],
                "heap_gb": resources["inventory_heap_gb"],
                "native_threads": resources["native_threads"],
            },
            "workflow": {
                "launcher": {
                    "nodes": 1,
                    "tasks_per_node": 1,
                    "cpus_per_task": resources["cpus"],
                    "mem_gb": resources["memory_gb"],
                    "timeout_min": resources["timeout_minutes"],
                    "max_num_timeout": 0,
                    "gpus_per_node": 0,
                    "gpus_per_task": 0,
                    "submitit_folder": str(Path(config["output_root"]) / "logs" / name / "%j"),
                }
            },
        }
    )


def private_scratch(config: dict) -> Path:
    """Create or require a processing directory private to the current user."""
    path = Path(config["scratch_root"])
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    metadata = path.stat()
    if metadata.st_uid != os.getuid() or metadata.st_mode & 0o077:
        raise ValueError(f"Processing scratch must be owned by this user with mode 0700: {path}")
    return path


def _concatenate(paths: list[Path], destination: Path) -> None:
    with destination.open("xb") as output:
        for path in paths:
            with path.open("rb") as source:
                shutil.copyfileobj(source, output, 8 * 1024 * 1024)
            output.write(b"\n")


def _prepared_databases(config: dict, candidates: dict, stage: Path) -> dict[str, Path]:
    if set(candidates) != set(CANDIDATE_SCOPES):
        raise ValueError("Candidate construction must cover pooled, A, B, C and all12 independently")
    targets = stage / "reference_targets.faa"
    _concatenate([Path(config["references"][name]) for name in ("microbial", "human", "contaminant")], targets)
    with targets.open("rb") as handle:
        for line in handle:
            if line.startswith((b">rev_", b">a|alphanovo")):
                raise ValueError("Reference inputs must contain reference targets without AN entries or decoys")
    standard = stage / "standard.faa"
    _decoys(targets, standard, Path(config["tools"]["philosopher"]), Path(config["scratch_root"]))
    databases = {"standard": standard}
    for scope in CANDIDATE_SCOPES:
        candidate = candidates[scope]
        additions = stage / f"{scope}_additions.faa"
        if Path(candidate["targets"]).stat().st_size:
            _decoys(
                Path(candidate["targets"]),
                additions,
                Path(config["tools"]["philosopher"]),
                Path(config["scratch_root"]),
            )
        else:
            additions.touch(exist_ok=False)
        database = stage / f"{scope}.faa"
        _concatenate([standard, additions], database)
        additions.unlink()
        databases[scope] = database
    return databases


def prepare_searches(config: dict, inputs: dict, candidates: dict) -> Path:
    """Build matched target/decoy FASTAs and eleven explicit native configurations.

    Parameters
    ----------
    config, inputs : dict
        Resolved raw configuration and completed ``prepare_inputs`` record.
    candidates : dict
        Separate pooled, A/B/C discovery and all12 populations, each containing
        ``targets`` and complete ``retention`` paths.

    Returns
    -------
    Path
        Fresh ``PREPARED.json`` consumed by the native search/report stages.
    """
    root = Path(config["output_root"])
    if (root / "PREPARED.json").exists() or (root / "search_inputs").exists():
        raise FileExistsError("Prepared searches already exist; choose a fresh output generation")
    if inputs["schema"] != INPUT_SCHEMA or inputs["status"] != "complete" or inputs["selection"] != SELECTION:
        raise ValueError("Raw inputs are incomplete or use another selection policy")
    _, fields = dda_search._workflow_fields(Path(config["search"]["workflow"]))
    if fields["phi-report.filter"] != "--psm 0.01 --pep 0.01 --ion 0.01":
        raise ValueError("Figure 5 requires separate nominal PSM, peptide and ion report filters")
    fields.update(REPORT_OVERRIDES)
    raw = {row["sample"]: row for row in inputs["runs"]}
    destination = root / "search_inputs"
    destination.mkdir(parents=True, exist_ok=False)
    databases = _prepared_databases(config, candidates, destination)
    prepared_rows = []
    for population in inputs["searches"]:
        name = population["name"]
        scope = population["candidates"]
        database = databases["standard" if scope is None else scope]
        manifest = destination / f"{name}.fp-manifest"
        with manifest.open("x") as handle:
            for sample in population["run_stems"]:
                handle.write(f"{raw[sample]['mzml']}\t{config['search']['experiment']}\t\tDDA\n")
        settings = {**fields, "database.db-path": str(database)}
        workflow = destination / f"{name}.workflow"
        workflow.write_text("".join(f"{key}={value}\n" for key, value in settings.items()))
        search_config = _search_config(config, database, workflow, manifest, name)
        config_path = destination / f"{name}.yaml"
        OmegaConf.save(search_config, config_path, resolve=True)
        prepared_rows.append(
            {
                **population,
                "runs": len(population["run_stems"]),
                "rescoring_population": population["run_stems"],
                "config": str(config_path),
                "database": str(database),
                "native_parameters": inputs["sources"]["search.parameters"],
                "settings": settings,
                "prepared": {"workflow": str(workflow), "manifest": str(manifest)},
                "inputs": {key: str(path) for key, path in dda_search._input_paths(search_config).items()},
                "originals": {
                    "parameters": inputs["sources"]["search.parameters"],
                    "workflow": inputs["sources"]["search.workflow"],
                    "target_decoy": str(database),
                },
                "qualification": EXECUTION,
                "candidate_population": None if scope is None else candidates[scope],
            }
        )
    common_reference = str(destination / "reference_targets.faa")
    relations.atomic_complete(
        destination / "COMPLETE.json",
        {"status": "complete", "searches": prepared_rows, "common_reference": common_reference},
        exclusive=True,
    )
    record = {
        "schema": PREPARATION_SCHEMA,
        "status": "complete",
        "execution": EXECUTION,
        "qualification": EXECUTION,
        "catalog": str(root / "inputs" / "COMPLETE.json"),
        "raw_inputs": str(root / "inputs" / "COMPLETE.json"),
        "common_reference": common_reference,
        "searches": prepared_rows,
        "candidate_populations": candidates,
        "acceptance": REPORTED_PSM_ACCEPTANCE,
        "selection": SELECTION,
    }
    relations.atomic_complete(root / "PREPARED.json", record, exclusive=True)
    return root / "PREPARED.json"


def _checked_search_config(config: dict, row: dict) -> DictConfig:
    frozen = OmegaConf.load(row["config"])
    expected = _search_config(
        config,
        Path(frozen.paths.target_decoy_fasta),
        Path(frozen.paths.fragpipe_workflow),
        Path(frozen.paths.fragpipe_manifest),
        row["name"],
    )
    if (
        frozen.resources != expected.resources
        or frozen.native_inventory != expected.native_inventory
        or frozen.tools.ram_gb != expected.tools.ram_gb
        or frozen.workflow.launcher != expected.workflow.launcher
    ):
        raise ValueError(f"Prepared search resources differ from the current allocation: {row['name']}")
    return frozen


def validate_search_resources(config: dict, name: str | None = None) -> None:
    """Require prepared searches to match the current scheduler allocation.

    Parameters
    ----------
    config : dict
        Resolved Figure 5 configuration with the current resource limits.
    name : str or None, optional
        One search population, or every prepared population when omitted.
    """
    prepared = read_json(Path(config["output_root"]) / "PREPARED.json")
    rows = prepared["searches"]
    if name is not None:
        rows = [row for row in rows if row["name"] == name]
        if len(rows) != 1:
            raise ValueError(f"Unknown or repeated search population: {name}")
    for row in rows:
        _checked_search_config(config, row)


def search_one(config: dict, name: str) -> Path:
    """Execute one independent native batch with the configured scientific settings."""
    root = Path(config["output_root"])
    preparation = root / "PREPARED.json"
    prepared = read_json(preparation)
    matches = [row for row in prepared["searches"] if row["name"] == name]
    if len(matches) != 1:
        raise ValueError(f"Unknown or repeated search population: {name}")
    row = matches[0]
    search_config = _checked_search_config(config, row)
    completed = dda_search.run_dda_search(search_config, scratch_root=Path(config["scratch_root"]))
    original = peptide_inputs._parameters(Path(row["native_parameters"]))
    executed = peptide_inputs._parameters(Path(completed["outputs"]["parameters"]))
    for key in ("database_name", "num_threads"):
        original.pop(key)
        executed.pop(key)
    if original != executed:
        raise ValueError("Native execution changed the configured scientific parameters")
    stage = root / "searches" / name
    record = {
        "status": "complete",
        "execution": EXECUTION,
        "qualification": EXECUTION,
        "name": name,
        "runs": row["runs"],
        "preparation": str(preparation),
        "search": str(stage / "COMPLETE.json"),
        "matched_native_settings": {
            "original": row["native_parameters"],
            "executed": completed["outputs"]["parameters"],
            "equal_except": ["database_name", "num_threads"],
        },
    }
    relations.atomic_complete(stage / "MATCHED_COMPLETE.json", record, exclusive=True)
    return stage / "MATCHED_COMPLETE.json"
