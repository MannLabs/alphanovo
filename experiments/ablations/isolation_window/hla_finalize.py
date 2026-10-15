"""Copy HLA inputs and add only independently verified raw isolation windows."""

import json
import shutil
from pathlib import Path
from typing import Annotated

import h5py
import numpy as np
import typer
from loguru import logger

from experiments.ablations.isolation_window.audit import WINDOW_COLUMNS, compare_hdf, file_identity
from experiments.ablations.isolation_window.hla_inputs import _local_output

app = typer.Typer(no_args_is_help=True)


@app.command()
def run(manifest: Annotated[Path, typer.Option()], task_index: Annotated[int, typer.Option()]) -> None:
    """Preserve every source HDF field and reject stale or incomplete raw receipts."""
    manifest = _local_output(manifest)
    task = json.loads(manifest.read_text())["tasks"][task_index]
    target, receipt_path = _local_output(Path(task["output_hdf"])), _local_output(Path(task["receipt"]))
    if target.exists() or receipt_path.exists():
        raise FileExistsError("Existing HLA derivatives and audits must not be overwritten.")
    raw_receipt = json.loads(receipt_path.with_suffix(".raw.json").read_text())
    if raw_receipt["status"] != "verified":
        raise ValueError("Raw metadata extraction has not verified every requested spectrum.")
    source = Path(task["source_hdf"])
    identity = file_identity(source)
    if identity["sha256"] != raw_receipt["source_hdf"]["sha256"]:
        raise ValueError("The frozen HDF changed after raw extraction.")
    arrays_path = Path(raw_receipt["arrays"]["path"])
    if file_identity(arrays_path)["sha256"] != raw_receipt["arrays"]["sha256"]:
        raise ValueError("Verified window arrays changed after raw extraction.")
    with np.load(arrays_path) as arrays, h5py.File(source, "r") as handle:
        if not np.array_equal(arrays["scan_id"], handle["library/precursor_df/scan_id"][:]):
            raise ValueError("Raw isolation windows must follow the original input row order.")
        windows = {column: arrays[column] for column in WINDOW_COLUMNS}
    with source.open("rb") as source_handle, target.open("xb") as target_handle:
        shutil.copyfileobj(source_handle, target_handle)
    with h5py.File(target, "a") as handle:
        for column, values in windows.items():
            handle["library/precursor_df"].create_dataset(column, data=values)
    preserved = compare_hdf(source, target)
    if source.stat().st_mtime_ns != identity["mtime_ns"]:
        raise ValueError("The source HDF changed while preparing its derivative.")
    receipt = {
        **raw_receipt,
        "preservation": preserved,
        "output_hdf": file_identity(target),
        "finalizer": file_identity(Path(__file__)),
    }
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    logger.info("Verified full preservation and recorded windows for {} spectra: {}", receipt["n_spectra"], target)


if __name__ == "__main__":
    app()
