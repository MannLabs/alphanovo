"""Add recorded windows to the frozen full-spectrum PXD006939 input cohort."""

import json
import shutil
from pathlib import Path
from typing import Annotated

import h5py
import numpy as np
import typer
from loguru import logger

from alphanovo.utils.logging import configure_logging
from experiments.ablations.isolation_window.audit import WINDOW_COLUMNS, compare_hdf, file_identity
from experiments.ablations.isolation_window.mzml_windows import read_mzml_metadata

app = typer.Typer(no_args_is_help=True)
COHORT_RUNS = {"hla1_pxd6939": 31, "hla2_pxd6939": 39}


def _local_output(path: Path) -> Path:
    root = Path(__file__).resolve().parents[3] / "logs/ablations/isolation_window"
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"HLA derivatives must stay inside this worktree's experiment outputs: {root}.")
    return resolved


def _task(key: str, run: str, source: Path, acquisitions: Path, output: Path) -> dict:
    hdf = source / key / "hdf" / f"{run}.hdf"
    mzml = (
        acquisitions / "pxd6939_hla1_bench/mzml" / f"{run}.mzML"
        if key == "hla1_pxd6939"
        else acquisitions / "PXD006939" / f"{run}_uncalibrated.mzML"
    )
    raw = acquisitions / "PXD006939" / f"{run}.raw"
    for path in (hdf, mzml, raw):
        if not path.is_file():
            raise FileNotFoundError(path)
    with h5py.File(hdf, "r") as handle:
        rows = len(handle["library/precursor_df/spec_idx"])
    return {
        "dataset": key,
        "rawbase": run,
        "source_hdf": str(hdf.resolve()),
        "source_mzml": str(mzml.resolve()),
        "source_raw": str(raw.resolve()),
        "n_spectra": rows,
        "output_hdf": str(output / key / "hdf" / hdf.name),
        "receipt": str(output / key / "audit" / f"{run}.json"),
    }


@app.command()
def plan(
    campaign_inputs: Annotated[Path, typer.Option()],
    acquisition_root: Annotated[Path, typer.Option()],
    output: Annotated[Path, typer.Option()],
) -> None:
    """Freeze the existing run lists and candidate mzML paths without changing sources."""
    output = _local_output(output)
    if output.exists():
        raise FileExistsError(f"Use a fresh HLA output directory: {output}.")
    tasks, cohorts = [], {}
    for key, expected in COHORT_RUNS.items():
        runs_file = campaign_inputs / key / "runs.txt"
        runs = runs_file.read_text().split()
        if len(runs) != expected or len(set(runs)) != expected:
            raise ValueError(f"The frozen {key} run list must contain {expected} unique acquisitions.")
        tasks.extend(_task(key, run, campaign_inputs, acquisition_root, output) for run in runs)
        cohorts[key] = {
            "runs": file_identity(runs_file),
            "cohort": file_identity(campaign_inputs / key / "cohort.json"),
            "n_runs": len(runs),
            "n_spectra": sum(task["n_spectra"] for task in tasks if task["dataset"] == key),
        }
    output.mkdir(parents=True)
    for key in COHORT_RUNS:
        (output / key / "hdf").mkdir(parents=True)
        (output / key / "audit").mkdir()
    manifest = {"cohorts": cohorts, "tasks": tasks, "producer": file_identity(Path(__file__))}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    logger.info("Planned {} preserved full-spectrum HDFs under {}", len(tasks), output)


def _source_columns(path: Path) -> dict[str, np.ndarray]:
    names = ("scan_id", "spec_idx", "rt", "charge", "precursor_mz")
    with h5py.File(path, "r") as handle:
        frame = {name: handle[f"library/precursor_df/{name}"][:] for name in names}
    if not np.array_equal(frame["scan_id"], frame["spec_idx"]):
        raise ValueError("The frozen HLA inference scan_id and spec_idx must agree.")
    scans = frame["scan_id"]
    if len(np.unique(scans)) != len(scans) or not (scans > 0).all():
        raise ValueError("HLA inference inputs require unique positive acquisition scans.")
    return frame


def _compare_metadata(frame: dict[str, np.ndarray], rows: dict[int, dict]) -> dict:
    ordered = [rows[int(scan)] for scan in frame["scan_id"]]
    units = {row["rt_unit"] for row in ordered}
    if units != {"minute"}:
        raise ValueError(f"The frozen HLA HDF stores minutes; encountered source units {units}.")
    comparisons = {}
    for stored, recorded in (("rt", "rt"), ("charge", "charge"), ("precursor_mz", "observed_mz")):
        values = np.asarray([row[recorded] for row in ordered])
        comparisons[stored] = {
            "mismatching_rows": int(np.count_nonzero(frame[stored] != values)),
            "maximum_absolute_difference": float(np.max(np.abs(frame[stored] - values))),
        }
    return comparisons


@app.command()
def extract(
    manifest: Annotated[Path, typer.Option()],
    task_index: Annotated[int, typer.Option()],
) -> None:
    """Verify exact acquisition metadata and append windows to one fresh HDF copy."""
    manifest = _local_output(manifest)
    task = json.loads(manifest.read_text())["tasks"][task_index]
    output, receipt_path = _local_output(Path(task["output_hdf"])), _local_output(Path(task["receipt"]))
    log_path = receipt_path.with_suffix(".log")
    if any(path.exists() for path in (output, receipt_path, log_path)):
        raise FileExistsError("Existing HLA derivatives and receipts must not be overwritten.")
    configure_logging(log_path)
    source = Path(task["source_hdf"])
    identity = file_identity(source)
    frame = _source_columns(source)
    rows, mzml_receipt = read_mzml_metadata(Path(task["source_mzml"]), set(map(int, frame["scan_id"])))
    comparisons = _compare_metadata(frame, rows)
    receipt = {
        "dataset": task["dataset"],
        "rawbase": task["rawbase"],
        "n_spectra": len(frame["scan_id"]),
        "source_hdf": identity,
        "source_mzml": mzml_receipt,
        "metadata_comparisons": comparisons,
        "producer": file_identity(Path(__file__)),
        "reader": file_identity(Path(read_mzml_metadata.__code__.co_filename)),
    }
    if any(value["mismatching_rows"] for value in comparisons.values()):
        receipt["status"] = "metadata_mismatch"
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
        raise ValueError(f"Candidate mzML is not an exact match to the original HDF: {comparisons}.")
    with source.open("rb") as source_handle, output.open("xb") as target_handle:
        shutil.copyfileobj(source_handle, target_handle)
    with h5py.File(output, "a") as handle:
        group = handle["library/precursor_df"]
        for column, field in zip(WINDOW_COLUMNS, ("target_mz", "lower_offset", "upper_offset"), strict=True):
            group.create_dataset(column, data=np.asarray([rows[int(scan)][field] for scan in frame["scan_id"]]))
    receipt["preservation"] = compare_hdf(source, output)
    if source.stat().st_mtime_ns != identity["mtime_ns"]:
        raise ValueError("The source HDF changed during extraction.")
    receipt.update(status="verified", output_hdf=file_identity(output))
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    logger.info("Verified {} spectra and preserved every original HDF value: {}", len(rows), output)


if __name__ == "__main__":
    app()
