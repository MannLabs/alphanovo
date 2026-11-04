"""Prepare Figure 5 inputs from AlphaNovo predictions and measured spectra."""

import csv
import json
import re
import shutil
from pathlib import Path

import pandas as pd
from hydra import compose, initialize_config_dir
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from pyprojroot import find_root

from alphanovo.cli import dda_search
from alphanovo.utils.data import (
    PREDICTION_COLUMN_BAGS,
    PREDICTION_COLUMN_PEPTIDE_MODIFIED,
    PREDICTION_COLUMN_PEPTIDE_UNMODIFIED,
    PREDICTION_COLUMN_SCORE,
)
from alphanovo.utils.entrapment import REPORTED_PSM_ACCEPTANCE
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import relations

GROUPS = {"Technical": 12, "Workflow": 15, "Intra": 11, "Inter": 10}
CANDIDATE_SCOPES = ("pooled", "A", "B", "C", "all12")
RETENTION = "retain a normalized sequence only when no eligible discovery prediction is excluded by the configured extend_fasta filters; preserve all ambiguity patterns, literal forms and acquisition assignments"
PREDICTION_COLUMNS = frozenset(
    {
        PREDICTION_COLUMN_BAGS,
        PREDICTION_COLUMN_PEPTIDE_MODIFIED,
        PREDICTION_COLUMN_PEPTIDE_UNMODIFIED,
        PREDICTION_COLUMN_SCORE,
    }
)


def read_json(path: Path) -> dict:
    """Read a required JSON object.

    Parameters
    ----------
    path : Path
        JSON file holding one object.

    Returns
    -------
    dict
        The decoded object.

    Raises
    ------
    TypeError
        If the file holds a value other than an object.
    """
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object: {path}")

    return value


def write_json(path: Path, value: dict) -> None:
    """Save the paths and settings for a completed step.

    Parameters
    ----------
    path : Path
        New JSON file; its parent directories are created and an existing file is not overwritten.
    value : dict
        Record to write.
    """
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
        "search": ("workflow",),
        "tools": ("fragpipe",),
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
    """Check that the configured workers fit the allocated CPUs and memory.

    Parameters
    ----------
    resources : dict
        ``cpus``, ``memory_gb``, ``workers``, ``ram_gb``, ``timeout_minutes`` and ``native_threads``.

    Raises
    ------
    ValueError
        If a value is not a positive integer, workers exceed CPUs, or the FragPipe heap
        leaves no memory for Python workers.
    """
    for name in (
        "cpus",
        "memory_gb",
        "workers",
        "ram_gb",
        "timeout_minutes",
        "native_threads",
    ):
        if type(resources[name]) is not int or resources[name] < 1:
            raise ValueError(f"resources.{name} must be a positive integer")

    if resources["workers"] > resources["cpus"]:
        raise ValueError("Worker count exceeds allocated CPUs")
    if resources["ram_gb"] >= resources["memory_gb"]:
        raise ValueError("FragPipe heap must leave memory for Python workers")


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
    """Read acquisition paths and check the twelve-injection split.

    The CSV columns are ``sample,group,injection,prediction_csv,mzml``. Technical
    injection numbers identify the fixed folds; other groups leave injection blank.

    Parameters
    ----------
    path : Path
        Cohort CSV; relative file paths resolve against its directory.

    Returns
    -------
    list of dict
        One record per acquisition, sorted by sample, with ``run`` set to the sample.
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


def cohort_folds(rows: list[dict], folds: dict[str, list[int]]) -> dict:
    """Return splits with eight discovery injections and four held-out injections.

    Parameters
    ----------
    rows : list of dict
        Acquisitions from :func:`read_cohort`.
    folds : dict of str to list of int
        Technical injection numbers held out in each fold.

    Returns
    -------
    dict
        For each fold, the ``discovery`` and ``heldout`` sample names.
    """
    technical = sorted((row for row in rows if row["group"] == "Technical"), key=lambda row: row["injection"])
    return {
        fold: {
            "discovery": [row["sample"] for row in technical if row["injection"] not in injections],
            "heldout": [row["sample"] for row in technical if row["injection"] in injections],
        }
        for fold, injections in folds.items()
    }


def search_populations(rows: list[dict], folds: dict[str, list[int]]) -> list[dict]:
    """List the eleven independent MSFragger searches and rescoring runs.

    Parameters
    ----------
    rows : list of dict
        Acquisitions from :func:`read_cohort`.
    folds : dict of str to list of int
        Technical injection numbers held out in each fold.

    Returns
    -------
    list of dict
        Search ``name``, searched ``run_stems`` and the ``candidates`` set appended to
        the reference (None for a reference-only search), in submission order.
    """
    all_runs = [row["sample"] for row in rows]
    folds = cohort_folds(rows, folds)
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


def extract_observations(row: dict, selection: dict, fold: str = "physical") -> pd.DataFrame:
    """Select eligible predictions and retain each prediction's spectrum identifier.

    Each saved prediction must pass the score, length and resolved-position
    thresholds. Repeated predictions are kept; I and L are treated as equivalent.

    Parameters
    ----------
    row : dict
        Acquisition record with ``prediction``, ``run`` and ``mzml``.
    selection : dict
        ``min_score``, ``min_length`` and ``min_resolved`` thresholds.
    fold : str, optional
        Label stored in ``fold`` and in each ``observation_id``.

    Returns
    -------
    pandas.DataFrame
        Eligible predictions with sequence, normalized sequence, resolved-position
        count, spectrum and acquisition columns.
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
    eligible &= normalized.str.fullmatch(r"[A-Z]+", na=False) & normalized.str.len().ge(selection["min_length"])
    eligible &= resolved.ge(selection["min_resolved"]) & frame[PREDICTION_COLUMN_SCORE].ge(selection["min_score"])

    frame = frame.loc[eligible].copy()
    frame["sequence"] = frame[PREDICTION_COLUMN_PEPTIDE_UNMODIFIED]
    frame["normalized_sequence"] = normalized.loc[eligible]
    frame["modified_sequence"] = frame[PREDICTION_COLUMN_PEPTIDE_MODIFIED]
    frame["resolved_positions"] = frame[PREDICTION_COLUMN_BAGS].map(
        lambda value: len(re.findall(r"[A-Z]", re.sub(r"\[[^\]]*\]", "", value)))
    )
    frame["run"], frame["fold"] = row["run"], fold
    frame["observation_id"] = [f"{fold}:{row['run']}:{index}" for index in frame["prediction_row"]]
    frame["candidate_id"] = frame["normalized_sequence"]
    frame["mzml_path"] = row["mzml"]
    frame["precursor_mz"], frame["charge"] = frame["prec_mz"], frame["prec_charge"]
    return frame


def prepare_inputs(config: dict) -> Path:
    """Save eligible predictions with their acquisition and prediction file paths.

    Parameters
    ----------
    config : dict
        Resolved configuration from :func:`load_config`.

    Returns
    -------
    Path
        ``inputs/COMPLETE.json`` listing acquisitions, folds, settings and searches.
    """
    destination = Path(config["output_root"]) / "inputs"
    rows = read_cohort(Path(config["cohort"]))
    sources = {"cohort": config["cohort"], "configuration": config["configuration"]}
    for group in ("references", "taxonomy", "linkage"):
        sources.update({f"{group}.{name}": path for name, path in config[group].items()})
    sources["food_catalogue"] = config["food_catalogue"]
    sources.update({f"search.{name}": config["search"][name] for name in ("workflow",)})

    destination.mkdir(parents=True, exist_ok=False)
    (destination / "observations").mkdir()

    for row in rows:
        row["prediction"] = row.pop("prediction_csv")
        frame = extract_observations(row, config["selection"])
        target = destination / "observations" / (row["sample"] + ".parquet")
        frame.to_parquet(target, index=False)
        row["observations"] = str(target)
        row["eligible_observations"] = len(frame)
        logger.info("Prepared {}: {} eligible physical observations", row["sample"], len(frame))

    pd.DataFrame([{key: row[key] for key in ("sample", "group", "injection")} for row in rows]).to_csv(
        destination / "cohort.csv", index=False
    )

    value = {
        "status": "complete",
        "sources": sources,
        "runs": rows,
        "folds": cohort_folds(rows, config["folds"]),
        "selection": config["selection"],
        "discovery": config["discovery"],
        "acceptance": REPORTED_PSM_ACCEPTANCE,
        "retention": RETENTION,
        "searches": search_populations(rows, config["folds"]),
    }

    relations.write_json(destination / "COMPLETE.json", value, exclusive=True)
    return destination / "COMPLETE.json"


def _search_config(config: dict, database: Path, workflow: Path, manifest: Path, name: str) -> DictConfig:
    resources = config["resources"]
    overrides = {
        "paths.target_decoy_fasta": str(database),
        "paths.fragpipe_workflow": str(workflow),
        "paths.fragpipe_manifest": str(manifest),
        "paths.output_dir": str(Path(config["output_root"]) / "searches" / name),
        **{f"tools.{key}": config["tools"][key] for key in ("fragpipe", "tools_folder", "java_home")},
        "msfragger.ram_gb": resources["ram_gb"],
        "msfragger.workflow_template": config["search"]["workflow"],
        "msfragger.database_slices": config["search"]["database_slices"],
        "msfragger.experiment": config["search"]["experiment"],
        "workflow.stages.search.cpus_per_task": resources["cpus"],
        "workflow.stages.search.mem_gb": resources["memory_gb"],
        "workflow.stages.search.timeout_min": resources["timeout_minutes"],
        "workflow.executor.slurm_max_num_timeout": 0,
        "workflow.executor.folder": str(Path(config["output_root"]) / "logs" / name / "%j"),
    }
    config_dir = find_root("pyproject.toml", start=Path(__file__).resolve().parent) / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        return compose(
            config_name="dda_search", overrides=[f"{key}={json.dumps(value)}" for key, value in overrides.items()]
        )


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
    dda_search.prepare_target_decoys(targets, standard)
    databases = {"standard": standard}

    for scope in CANDIDATE_SCOPES:
        additions = stage / f"{scope}_additions.faa"
        dda_search.prepare_target_decoys(Path(candidates[scope]["targets"]), additions)

        database = stage / f"{scope}.faa"
        _concatenate([standard, additions], database)
        additions.unlink()
        databases[scope] = database

    return databases


def prepare_searches(config: dict, inputs: dict, candidates: dict) -> Path:
    """Build target/decoy FASTAs and configurations for the eleven MSFragger searches.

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
        ``PREPARED.json`` listing FASTAs, settings and paths used by searches and reports.
    """
    root = Path(config["output_root"])
    if (root / "PREPARED.json").exists() or (root / "search_inputs").exists():
        raise FileExistsError("Prepared searches already exist; choose a fresh output generation")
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

        workflow = destination / f"{name}.workflow"
        search_config = _search_config(config, database, workflow, manifest, name)
        settings = dda_search.prepare_fragpipe_workflow(search_config, database, workflow)
        config_path = destination / f"{name}.yaml"
        OmegaConf.save(search_config, config_path, resolve=True)

        prepared_rows.append(
            {
                **population,
                "runs": len(population["run_stems"]),
                "rescoring_population": population["run_stems"],
                "config": str(config_path),
                "database": str(database),
                "parameters": str(root / "searches" / name / "fragger.params"),
                "settings": settings,
                "prepared": {"workflow": str(workflow), "manifest": str(manifest)},
                "inputs": {key: str(path) for key, path in dda_search._input_paths(search_config).items()},
                "candidate_population": None if scope is None else candidates[scope],
            }
        )

    common_reference = str(destination / "reference_targets.faa")
    relations.write_json(
        destination / "COMPLETE.json",
        {"status": "complete", "searches": prepared_rows, "common_reference": common_reference},
        exclusive=True,
    )

    record = {
        "status": "complete",
        "catalog": str(root / "inputs" / "COMPLETE.json"),
        "raw_inputs": str(root / "inputs" / "COMPLETE.json"),
        "common_reference": common_reference,
        "searches": prepared_rows,
        "candidate_populations": candidates,
        "acceptance": REPORTED_PSM_ACCEPTANCE,
        "selection": config["selection"],
    }

    relations.write_json(root / "PREPARED.json", record, exclusive=True)
    return root / "PREPARED.json"


def search_one(config: dict, name: str) -> Path:
    """Run one MSFragger search with the configured digestion and modification settings.

    Parameters
    ----------
    config : dict
        Resolved configuration from :func:`load_config`.
    name : str
        Search listed in ``PREPARED.json``.

    Returns
    -------
    Path
        The search's ``COMPLETE.json``.
    """
    root = Path(config["output_root"])
    preparation = root / "PREPARED.json"
    prepared = read_json(preparation)
    matches = [row for row in prepared["searches"] if row["name"] == name]
    if len(matches) != 1:
        raise ValueError(f"Unknown or repeated search population: {name}")

    row = matches[0]
    search_config = OmegaConf.load(row["config"])
    dda_search.run_dda_search(search_config, scratch_root=Path(config["scratch_root"]))
    return root / "searches" / name / "COMPLETE.json"
