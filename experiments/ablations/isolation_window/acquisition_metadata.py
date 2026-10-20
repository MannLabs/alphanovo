"""Extract recorded acquisition metadata and preserve spectrum-label alignment."""

import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import typer
from alphabase.peptide.precursor import update_precursor_mz
from loguru import logger
from pyprojroot import find_root

from alphanovo.utils.logging import configure_logging
from experiments.ablations.inference.validation import validate_output_root

app = typer.Typer(no_args_is_help=True)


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
    """Read precursor and window metadata without loading spectral arrays."""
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
        "n_spectrum_labels": len(frame),
        "unique_acquisition_keys": len(multiplicities),
        "duplicate_acquisition_keys": int((multiplicities > 1).sum()),
        "n_labels_on_repeated_acquisitions": len(duplicates),
        "maximum_multiplicity": int(multiplicities.max()),
        "duplicate_keys_with_differing_values": agreement,
        "spectrum_labels_and_order_preserved": True,
    }


def theoretical_mass_check(frame: pd.DataFrame) -> dict:
    """Recalculate label masses independently from sequences and modifications."""
    reference = frame[["sequence", "mods", "mod_sites", "charge", "nAA"]].copy()
    update_precursor_mz(reference)
    delta = reference.precursor_mz.to_numpy() - frame.precursor_mz.to_numpy()
    if not np.all(np.abs(delta) <= 1e-9):
        raise ValueError(f"Stored precursor_mz disagrees with label masses: {np.max(np.abs(delta))}")
    return {
        "mass_calculation": "alphabase.peptide.precursor.update_precursor_mz",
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
                    "source": str(staged),
                    "source_spec_idx": sorted(int(value) for value in rows.source_spec_idx.unique()),
                }
            )
    return tasks


@app.command()
def prepare(original_cell: Path, window_cell: Path, staged_root: Path, output: Path) -> None:
    """Check spectral preservation and prepare recorded acquisition scan extraction."""
    original_cell, window_cell, staged_root = (path.resolve() for path in (original_cell, window_cell, staged_root))
    datasets = [{"path": str(path)} for path in (original_cell, window_cell, staged_root)]
    output = validate_output_root(output, datasets)
    output.mkdir(parents=True, exist_ok=False)
    configure_logging(output / "preparation.log")
    frames, cohorts = [], {}
    for dataset in SPECIES:
        original, windows = (base / "hdf" / f"{dataset}.hdf" for base in (original_cell, window_cell))
        comparison = compare_hdf(original, windows)
        frame = load_precursors(windows, dataset)
        cohorts[dataset] = {
            **validate_precursors(frame),
            "spectral_preservation": comparison,
            "theoretical_mass": theoretical_mass_check(frame),
        }
        frame["observed_offset_th"] = frame.precursor_mz_observed - frame.isolation_window_target_mz
        frame["theoretical_offset_th"] = frame.precursor_mz - frame.isolation_window_target_mz
        frames.append(frame)
        logger.info("Prepared {}: {} spectrum-label entries", dataset, len(frame))
    spectra = pd.concat(frames, ignore_index=True)
    spectra.to_csv(output / "source_offsets.csv", index=False)
    copy_plan = json.loads((staged_root / "copy_plan.json").read_text())
    tasks = acquisition_tasks(spectra, copy_plan, staged_root)
    (output / "acquisition_tasks.json").write_text(json.dumps(tasks, indent=2) + "\n")
    (output / "cohorts.json").write_text(json.dumps(cohorts, indent=2) + "\n")


def _run_raw_task(raw_python: Path, output: Path, task: int) -> None:
    env = os.environ.copy()
    env["PATH"] = f"{raw_python.parent}:{env['PATH']}"
    env["LD_LIBRARY_PATH"] = str(raw_python.parent.parent / "lib")
    env["PYTHONPATH"] = str(find_root("pyproject.toml", start=Path(__file__).resolve()))
    command = [
        str(raw_python),
        "-c",
        "import sys; from pathlib import Path; "
        "from experiments.ablations.isolation_window.raw_metadata import extract_task; "
        "extract_task(Path(sys.argv[1]), int(sys.argv[2]))",
        str(output),
        str(task),
    ]
    with (output / "raw" / f"{task:03d}.log").open("x") as log:
        subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1200)  # noqa: S603


@app.command()
def acquisitions(output: Path, raw_python: Path, workers: int = 8) -> None:
    """Extract the recorded precursor, window and retention time for each scan."""
    if not 1 <= workers <= 32:
        raise ValueError("Workers must be between 1 and 32")
    output = output.resolve()
    tasks = json.loads((output / "acquisition_tasks.json").read_text())
    (output / "raw").mkdir(exist_ok=False)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_run_raw_task, raw_python, output, task["task"]) for task in tasks]
        for future in futures:
            future.result()


@app.command()
def finalize(output: Path) -> None:
    """Join recorded scan metadata while retaining every spectrum-label entry."""
    configure_logging(output / "finalization.log")
    tasks = json.loads((output / "acquisition_tasks.json").read_text())
    raw = pd.concat(
        [pd.read_csv(output / "raw" / f"{task['task']:03d}.csv", float_precision="round_trip") for task in tasks],
        ignore_index=True,
    )
    spectra = pd.read_csv(output / "source_offsets.csv", keep_default_na=False, float_precision="round_trip")
    keys = ["dataset", "metadata_project_name", "normalized_raw_name", "source_spec_idx"]
    joined = spectra.merge(raw, on=keys, how="left", validate="many_to_one", sort=False, indicator=True)
    if not joined.pop("_merge").eq("both").all() or len(joined) != len(spectra):
        raise ValueError("Every spectrum-label entry requires recorded acquisition metadata.")
    if not joined[["dataset", "spec_idx"]].equals(spectra[["dataset", "spec_idx"]]):
        raise ValueError("Spectrum-label order changed while joining scan metadata.")
    for column, raw_column in [(name, f"raw_{name}") for name in WINDOW_COLUMNS] + [("rt", "raw_rt")]:
        if not np.array_equal(joined[column], joined[raw_column]):
            raise ValueError(f"Recorded acquisition differs from HDF: {column}")
    joined.to_csv(output / "offsets.csv", index=False, mode="x")
    logger.info("Joined acquisition metadata for {} spectrum-label entries", len(joined))


if __name__ == "__main__":
    app()
