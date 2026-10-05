"""Create separate plasma HDF derivatives with acquisition-recorded windows."""

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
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


def prepare_file(source: Path, mzml_root: Path, output: Path) -> dict:
    """Copy one unchanged spectral library and append audited window metadata.

    Parameters
    ----------
    source : pathlib.Path
        Read-only original plasma HDF.
    mzml_root : pathlib.Path
        Directory containing the mzML named by the original HDF.
    output : pathlib.Path
        Fresh destination HDF.

    Returns
    -------
    dict
        Input identities, exact field comparisons and derivative provenance.
    """
    if output.exists() or output.resolve().is_relative_to(source.parent.resolve()):
        raise ValueError("The derivative must be a fresh path outside the source directory.")
    identity = file_identity(source)
    with h5py.File(source, "r") as handle:
        group = handle["library/precursor_df"]
        fields = {
            key: group[key][:]
            for key in ("spec_idx", "scan_id", "source_file", "rt", "charge", "precursor_mz", "sequence")
        }
        if any(column in group for column in WINDOW_COLUMNS):
            raise ValueError(f"Input already contains window columns: {source}")
    names = {value.decode() if isinstance(value, bytes) else str(value) for value in fields["source_file"]}
    if len(names) != 1 or any(value not in (b"", "") for value in fields["sequence"]):
        raise ValueError(f"Require one source acquisition and unlabelled spectra: {source}")
    scan_ids = fields["scan_id"]
    if len(np.unique(scan_ids)) != len(scan_ids) or not np.array_equal(scan_ids, fields["spec_idx"]):
        raise ValueError(f"Plasma spectrum identifiers are not unique acquisition scan numbers: {source}")
    metadata, acquisition = read_mzml_metadata(mzml_root / next(iter(names)), set(map(int, scan_ids)))
    ordered = [metadata[int(scan)] for scan in scan_ids]
    for column, raw_column in (("rt", "rt"), ("charge", "charge"), ("precursor_mz", "observed_mz")):
        values = np.asarray([row[raw_column] for row in ordered])
        if not np.array_equal(fields[column], values):
            raise ValueError(f"Acquisition {column} differs from the original HDF: {source}")
    shutil.copyfile(source, output)
    with h5py.File(output, "a") as handle:
        for column, raw_column in zip(WINDOW_COLUMNS, ("target_mz", "lower_offset", "upper_offset"), strict=True):
            handle.create_dataset(f"library/precursor_df/{column}", data=[row[raw_column] for row in ordered])
    comparison = compare_hdf(source, output)
    if file_identity(source) != identity:
        raise ValueError(f"Source changed during preparation: {source}")
    receipt = {
        "application": "plasma",
        "rows": len(scan_ids),
        "source_hdf": identity,
        "mzml": acquisition,
        "window_hdf": file_identity(output),
        "comparison": comparison,
        "source_fields_exact": ["scan_id", "rt", "charge", "precursor_mz"],
        "observed_mz_column": "precursor_mz",
        "rt_units": sorted({row["rt_unit"] for row in ordered}),
    }
    (output.parent.parent / "receipts" / f"{source.stem}.json").write_text(json.dumps(receipt, indent=2) + "\n")
    logger.info("Prepared {} unchanged plasma spectra: {}", len(scan_ids), output.name)
    return receipt


@app.command()
def prepare(
    source_root: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    mzml_root: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    output_root: Annotated[Path, typer.Option()],
    workers: Annotated[int, typer.Option(min=1, max=18)] = 8,
) -> None:
    """Prepare the complete donor cohort in a new directory.

    Parameters
    ----------
    source_root, mzml_root : pathlib.Path
        Explicit original HDF and mzML directories.
    output_root : pathlib.Path
        Fresh local derivative and audit directory.
    workers : int
        Bounded number of parallel acquisition readers.
    """
    if output_root.resolve().is_relative_to(source_root.resolve()) or output_root.resolve().is_relative_to(
        mzml_root.resolve()
    ):
        raise ValueError("Source directories are read-only.")
    sources = sorted(source_root.glob("*.hdf"))
    if len(sources) != 18:
        raise ValueError("Require the complete plasma donor cohort.")
    output_root.mkdir(parents=True, exist_ok=False)
    (output_root / "hdf").mkdir()
    (output_root / "receipts").mkdir()
    configure_logging(output_root / "preparation.log")
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(prepare_file, source, mzml_root, output_root / "hdf" / source.name) for source in sources
        ]
        receipts = [future.result() for future in futures]
    (output_root / "audit.json").write_text(json.dumps({"application": "plasma", "files": receipts}, indent=2) + "\n")


if __name__ == "__main__":
    app()
