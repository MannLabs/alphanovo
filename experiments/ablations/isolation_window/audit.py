"""Audit the published HDF cohort and its recorded acquisition windows."""

import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import typer
from alphabase.peptide.precursor import update_precursor_mz
from loguru import logger

app = typer.Typer()
SPECIES = {
    "Monodelphis_domestica": ("nontryptic", 9109),
    "Chromera_Velia": ("nontryptic", 11920),
    "Oryzias_latipes": ("nontryptic", 26786),
    "Phaeodactylum_tricornutum": ("tryptic", 19671),
    "N_crassa": ("phospho", 15507),
}
WINDOW_COLUMNS = (
    "isolation_window_target_mz",
    "isolation_window_lower_offset",
    "isolation_window_upper_offset",
)
FRAME_COLUMNS = (
    "spec_idx",
    "metadata_project_name",
    "raw_name",
    "source_spec_idx",
    "rt",
    "charge",
    "precursor_mz_observed",
    "precursor_mz",
    "sequence",
    "mods",
    "mod_sites",
    "nAA",
    *WINDOW_COLUMNS,
)


def sha256(path: Path) -> str:
    """Return a file's SHA-256 digest without changing its contents."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_identity(path: Path) -> dict:
    """Record a stable input's digest and modification time."""
    before = path.stat()
    digest = sha256(path)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"Input changed during audit: {path}")
    return {"path": str(path.resolve()), "sha256": digest, "bytes": after.st_size, "mtime_ns": after.st_mtime_ns}


def normalized_raw_name(value: str) -> str:
    """Normalize acquisition names while preserving all other characters."""
    return value.replace("+", "").casefold()


def arrays_equal(left: np.ndarray, right: np.ndarray) -> bool:
    """Compare arrays exactly, permitting NaNs only in matching positions."""
    if left.dtype.kind in "fc":
        return bool(np.array_equal(left, right, equal_nan=True))
    return bool(np.array_equal(left, right))


def compare_hdf(original: Path, windows: Path) -> dict:
    """Require identical HDF objects and values apart from added window columns."""
    allowed = {f"library/precursor_df/{column}" for column in WINDOW_COLUMNS}
    checked = []
    with h5py.File(original, "r") as left, h5py.File(windows, "r") as right:
        left_names, right_names = [], []
        left.visit(left_names.append)
        right.visit(right_names.append)
        if set(right_names) - set(left_names) != allowed or set(left_names) - set(right_names):
            raise ValueError("HDF mirror differs by more than the added isolation columns")
        for name in ["/", *left_names]:
            one, two = left[name], right[name]
            if set(one.attrs) != set(two.attrs):
                raise ValueError(f"HDF attribute keys differ: {name}")
            for key in one.attrs:
                if not arrays_equal(np.asarray(one.attrs[key]), np.asarray(two.attrs[key])):
                    raise ValueError(f"HDF attribute differs: {name}:{key}")
            if not isinstance(one, h5py.Dataset):
                continue
            if one.shape != two.shape or one.dtype != two.dtype:
                raise ValueError(f"HDF shape or dtype differs: {name}")
            selections = [()] if one.ndim == 0 else [slice(i, i + 65536) for i in range(0, len(one), 65536)]
            for selection in selections:
                if not arrays_equal(one[selection], two[selection]):
                    raise ValueError(f"HDF values differ: {name}")
            checked.append({"name": name, "shape": list(one.shape), "dtype": str(one.dtype)})
    return {"original_columns_and_spectral_arrays_exact": True, "datasets": checked}


def load_precursors(path: Path, dataset: str) -> pd.DataFrame:
    """Read the audit columns without loading spectral arrays."""
    with h5py.File(path, "r") as handle:
        group = handle["library/precursor_df"]
        frame = pd.DataFrame({name: group[name][:] for name in FRAME_COLUMNS})
    for column in frame.select_dtypes(include="object"):
        frame[column] = frame[column].map(lambda value: value.decode() if isinstance(value, bytes) else value)
    frame.insert(0, "dataset", dataset)
    frame.insert(1, "regime", SPECIES[dataset][0])
    frame.insert(2, "row_index", np.arange(len(frame)))
    frame["normalized_raw_name"] = frame.raw_name.map(normalized_raw_name)
    return frame


def validate_precursors(frame: pd.DataFrame) -> dict:
    """Validate complete metadata and report preserved acquisition multiplicities."""
    species = frame.dataset.iloc[0]
    if len(frame) != SPECIES[species][1] or frame.spec_idx.duplicated().any():
        raise ValueError(f"Incorrect cohort size or duplicate inference indices: {species}")
    for column in (*WINDOW_COLUMNS, "rt", "precursor_mz", "precursor_mz_observed", "charge"):
        if not np.isfinite(frame[column]).all():
            raise ValueError(f"Nonfinite {column}: {species}")
    if (frame[WINDOW_COLUMNS[0]] <= 0).any() or (frame[list(WINDOW_COLUMNS[1:])] < 0).any().any():
        raise ValueError(f"Invalid isolation window: {species}")
    names = frame[["metadata_project_name", "raw_name", "normalized_raw_name"]].drop_duplicates()
    if names.duplicated(["metadata_project_name", "normalized_raw_name"]).any():
        raise ValueError(f"Raw-name normalization collision: {species}")
    keys = ["metadata_project_name", "normalized_raw_name", "source_spec_idx"]
    multiplicities = frame.groupby(keys, sort=False).size()
    duplicates = frame[frame.duplicated(keys, keep=False)]
    agreement = {}
    for column in ("rt", "charge", "precursor_mz_observed", *WINDOW_COLUMNS):
        grouped = duplicates.groupby(keys)[column]
        agreement[column] = int((grouped.min() != grouped.max()).sum())
    return {
        "rows": len(frame),
        "unique_acquisition_keys": len(multiplicities),
        "duplicate_acquisition_keys": int((multiplicities > 1).sum()),
        "duplicate_acquisition_rows": len(duplicates),
        "maximum_multiplicity": int(multiplicities.max()),
        "duplicate_keys_with_differing_values": agreement,
        "rows_and_order_preserved": True,
    }


def theoretical_mass_check(frame: pd.DataFrame) -> dict:
    """Recalculate label masses independently from sequences and modifications."""
    reference = frame[["sequence", "mods", "mod_sites", "charge", "nAA"]].copy()
    update_precursor_mz(reference)
    delta = reference.precursor_mz.to_numpy() - frame.precursor_mz.to_numpy()
    if not np.all(np.abs(delta) <= 1e-9):
        raise ValueError(f"Stored precursor_mz disagrees with label masses: {np.max(np.abs(delta))}")
    return {
        "producer": "alphabase.peptide.precursor.update_precursor_mz",
        "alphabase_version": importlib.metadata.version("alphabase"),
        "absolute_tolerance_th": 1e-9,
        "maximum_absolute_difference_th": float(np.max(np.abs(delta))),
        "tolerance_reason": "Floating-point summation ordering only; below the precision of all stored m/z values.",
    }


def acquisition_tasks(frame: pd.DataFrame, copy_plan: dict, staged_root: Path) -> list[dict]:
    """Resolve unique acquisition files using project and normalized raw name."""
    tasks = []
    for dataset, subset in frame.groupby("dataset", sort=False):
        paths = [Path(value) for value in copy_plan[dataset]["files"]]
        lookup = {}
        for path in paths:
            project = path.parts[path.parts.index("projects") + 1]
            key = (project, normalized_raw_name(path.stem))
            if key in lookup:
                raise ValueError(f"Source normalization collision: {key}")
            lookup[key] = path
        for (project, raw_name), rows in subset.groupby(["metadata_project_name", "normalized_raw_name"], sort=True):
            source = lookup[(project, raw_name)]
            raw_root = Path(*source.parts[: source.parts.index("raw_data") + 1])
            relative = source.relative_to(raw_root)
            staged = staged_root / project / relative
            if not staged.is_file():
                raise FileNotFoundError(staged)
            tasks.append(
                {
                    "task": len(tasks),
                    "dataset": dataset,
                    "project": project,
                    "normalized_raw_name": raw_name,
                    "source": str(source),
                    "staged": str(staged),
                    "source_spec_idx": sorted(int(value) for value in rows.source_spec_idx.unique()),
                }
            )
    return tasks


@app.command()
def prepare(original_cell: Path, window_cell: Path, staged_root: Path, output: Path) -> None:
    """Audit unchanged HDF contents and write a bounded acquisition manifest."""
    output.mkdir(parents=True, exist_ok=False)
    logger.remove()
    logger.add(sys.stdout)
    logger.add(output / "audit.log")
    metadata_path = original_cell / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    recorded = {item["species"]: item for item in metadata["species"]}
    copy_plan_path = staged_root / "copy_plan.json"
    report = {
        "reference_cohort": str(original_cell),
        "window_cohort": str(window_cell),
        "dais_reference_equivalence": "unverified; inaccessible remote cohort",
        "metadata": file_identity(metadata_path),
        "copy_plan": file_identity(copy_plan_path),
        "producer": file_identity(Path(__file__)),
        "species": {},
    }
    frames = []
    for dataset in SPECIES:
        original, windows = (root / "hdf" / f"{dataset}.hdf" for root in (original_cell, window_cell))
        identity = file_identity(original)
        if identity["sha256"] != recorded[dataset]["output_hdf_sha256"]:
            raise ValueError(f"Published HDF digest changed: {dataset}")
        paired = compare_hdf(original, windows)
        frame = load_precursors(windows, dataset)
        cohort = validate_precursors(frame)
        cohort.update(
            {
                "source_hdf": identity,
                "window_hdf": file_identity(windows),
                "mirror_comparison": paired,
                "theoretical_mass": theoretical_mass_check(frame),
            }
        )
        report["species"][dataset] = cohort
        frame["observed_offset_th"] = frame.precursor_mz_observed - frame.isolation_window_target_mz
        frame["theoretical_offset_th"] = frame.precursor_mz - frame.isolation_window_target_mz
        frames.append(frame)
        logger.info("Audited {}: {} rows", dataset, len(frame))
    all_rows = pd.concat(frames, ignore_index=True)
    all_rows.to_csv(output / "source_offsets.csv", index=False, mode="x")
    tasks = acquisition_tasks(all_rows, json.loads(copy_plan_path.read_text()), staged_root)
    (output / "acquisition_tasks.json").write_text(json.dumps(tasks, indent=2) + "\n")
    report["acquisition_count"] = len(tasks)
    report["total_rows"] = len(all_rows)
    (output / "cohort_audit.json").write_text(json.dumps(report, indent=2) + "\n")


def _run_raw_task(raw_python: Path, output: Path, task: int) -> None:
    env = os.environ.copy()
    env["PATH"] = f"{raw_python.parent}:{env['PATH']}"
    env["LD_LIBRARY_PATH"] = str(raw_python.parent.parent / "lib")
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[3])
    command = [
        str(raw_python),
        "-c",
        "import sys; from pathlib import Path; "
        "from experiments.ablations.isolation_window.audit_raw import extract_task; "
        "extract_task(Path(sys.argv[1]), int(sys.argv[2]))",
        str(output),
        str(task),
    ]
    with (output / "raw" / f"{task:03d}.log").open("x") as log:
        subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1200)  # noqa: S603


@app.command()
def acquisitions(output: Path, raw_python: Path, workers: int = 8) -> None:
    """Re-extract all requested scans from hashed original Thermo acquisitions."""
    if not 1 <= workers <= 32:
        raise ValueError("Workers must be between 1 and 32")
    output = output.resolve()
    tasks = json.loads((output / "acquisition_tasks.json").read_text())
    (output / "raw").mkdir(exist_ok=False)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_run_raw_task, raw_python, output, item["task"]) for item in tasks]
        for future in futures:
            future.result()


@app.command()
def finalize(output: Path) -> None:
    """Join acquisition evidence without changing the cohort or its ordering."""
    for filename in ("offsets.csv", "audit.json"):
        if (output / filename).exists():
            raise FileExistsError(f"Completed audit outputs must be preserved: {output / filename}")
    tasks = json.loads((output / "acquisition_tasks.json").read_text())
    report = json.loads((output / "cohort_audit.json").read_text())
    frames, raw_reports = [], []
    for task in tasks:
        prefix = output / "raw" / f"{task['task']:03d}"
        frames.append(pd.read_csv(prefix.with_suffix(".csv"), float_precision="round_trip"))
        raw_reports.append(json.loads(prefix.with_suffix(".json").read_text()))
    raw = pd.concat(frames, ignore_index=True)
    rows = pd.read_csv(output / "source_offsets.csv", keep_default_na=False, float_precision="round_trip")
    keys = ["dataset", "metadata_project_name", "normalized_raw_name", "source_spec_idx"]
    joined = rows.merge(raw, on=keys, how="left", validate="many_to_one", sort=False, indicator=True)
    if not (joined._merge == "both").all() or len(joined) != len(rows):
        raise ValueError("Incomplete acquisition coverage")
    for column, raw_column in [(name, f"raw_{name}") for name in WINDOW_COLUMNS] + [("rt", "raw_rt")]:
        if not np.array_equal(joined[column], joined[raw_column]):
            raise ValueError(f"Recorded acquisition differs from HDF: {column}")
    joined = joined.drop(columns="_merge")
    joined.to_csv(output / "offsets.csv", index=False, mode="x")
    for dataset, frame in joined.groupby("dataset", sort=False):
        report["species"][dataset]["raw_acquisition"] = {
            "all_window_values_exact": True,
            "all_retention_times_exact": True,
            "all_scans_ms2": bool((frame.raw_ms_order == 2).all()),
            "observed_mz_equals_recorded_centre_rows": int(
                (frame.precursor_mz_observed == frame.raw_recorded_centre).sum()
            ),
            "observed_mz_equals_recorded_centre_float32_rows": int(
                (frame.precursor_mz_observed == frame.raw_recorded_centre.astype(np.float32).astype(float)).sum()
            ),
            "label_charge_equals_recorded_charge_rows": int((frame.charge == frame.raw_charge).sum()),
            "observed_offset_min_th": float(frame.observed_offset_th.min()),
            "observed_offset_max_th": float(frame.observed_offset_th.max()),
            "theoretical_offset_min_th": float(frame.theoretical_offset_th.min()),
            "theoretical_offset_max_th": float(frame.theoretical_offset_th.max()),
        }
    report["acquisitions"] = raw_reports
    report["join"] = {
        "keys": keys,
        "validation": "many_to_one",
        "coverage": 1.0,
        "duplicate_label_rows": "preserved; each acquisition has one independent metadata row",
    }
    report["offsets"] = file_identity(output / "offsets.csv")
    report["acquisition_verified"] = True
    with (output / "audit.json").open("x") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    app()
