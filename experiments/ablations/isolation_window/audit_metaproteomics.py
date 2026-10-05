"""Authenticate existing metaproteomics HDF inputs against recorded mzML metadata."""

import hashlib
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import typer
import yaml
from loguru import logger

from experiments.ablations.isolation_window.mzml_windows import read_mzml_metadata

app = typer.Typer()
WINDOWS = {
    "isolation_window_target_mz": "target_mz",
    "isolation_window_lower_offset": "lower_offset",
    "isolation_window_upper_offset": "upper_offset",
}


def _identity(path: Path) -> dict:
    before = path.stat()
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"Source changed: {path}")
    return {"path": str(path.resolve()), "sha256": digest, "bytes": after.st_size, "mtime_ns": after.st_mtime_ns}


def _audit_run(task: dict) -> dict:
    hdf, source, output = (Path(task[key]) for key in ("input_hdf", "source_mzml", "output"))
    input_identity = _identity(hdf)
    columns = ["spec_idx", "scan_id", "rt", "charge", "precursor_mz", *WINDOWS]
    with h5py.File(hdf, "r") as handle:
        group = handle["library/precursor_df"]
        frame = pd.DataFrame({name: group[name][:] for name in columns})
        labels = group["sequence"][:]
        names = set(group["source_file"][:])
    if names != {source.name.encode()}:
        raise ValueError(f"HDF source file differs from acquisition: {hdf}")
    if not np.array_equal(frame.spec_idx, frame.scan_id) or frame.scan_id.duplicated().any():
        raise ValueError(f"Ambiguous acquisition scan mapping: {hdf}")
    records, source_identity = read_mzml_metadata(source, {int(value) for value in frame.scan_id})
    raw = pd.DataFrame.from_records(list(records.values())).set_index("scan_id").loc[frame.scan_id].reset_index()
    checked = {"rt": "rt", "charge": "charge", "precursor_mz": "observed_mz", **WINDOWS}
    for stored, recorded in checked.items():
        if not np.array_equal(frame[stored], raw[recorded]):
            delta = np.abs(frame[stored].to_numpy() - raw[recorded].to_numpy())
            raise ValueError(f"Acquisition differs: {hdf.name} {stored}, max absolute difference {delta.max()}")
    frame.insert(0, "dataset", task["dataset"])
    frame.insert(1, "row_index", np.arange(len(frame)))
    frame["observed_offset_th"] = frame.precursor_mz - frame.isolation_window_target_mz
    offsets = output / "offsets" / f"{task['dataset']}.parquet"
    frame.to_parquet(offsets, index=False)
    if hdf.stat().st_mtime_ns != input_identity["mtime_ns"]:
        raise ValueError(f"HDF changed during audit: {hdf}")
    receipt = {
        "dataset": task["dataset"],
        "rows": len(frame),
        "input_hdf": input_identity,
        "source_mzml": source_identity,
        "columns_checked_exact": list(checked),
        "nonempty_label_rows": int(np.count_nonzero(labels != b"")),
        "retention_time_units": sorted(set(raw.rt_unit)),
        "input_semantics": "precursor_mz is recorded selected-ion m/z; no label-derived theoretical precursor",
        "scan_key": "spec_idx == scan_id == native mzML scan number; no index shift",
        "rows_and_order_preserved": True,
        "offsets": _identity(offsets),
        "observed_offset_min_th": float(frame.observed_offset_th.min()),
        "observed_offset_max_th": float(frame.observed_offset_th.max()),
    }
    (output / "runs" / f"{task['dataset']}.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def _historical_provenance(logs: Path, runs: list[str]) -> list[dict]:
    wanted = set(runs)
    found = []
    for path in sorted(logs.glob("mp_infer_jbd_*.log")):
        content = path.read_text()
        first = content.splitlines()[0]
        if not first.startswith("inferring on "):
            continue
        input_path = first.removeprefix("inferring on ").split(" -> ")[0]
        if Path(input_path).stem not in wanted:
            continue
        fields = ("checkpoint:", "precursor_match_mode:", "varlen:", "min_intensity:", "n_peaks:", "n_beams:")
        settings = [
            line.strip() for line in content.splitlines() if any(line.strip().startswith(key) for key in fields)
        ]
        found.append({"log": _identity(path), "input_path": input_path, "settings": settings})
    if {Path(item["input_path"]).stem for item in found} != wanted:
        raise ValueError("Historical inference logs do not cover every requested run")
    return found


@app.command()
def main(input_root: Path, source_root: Path, historical_logs: Path, output: Path, workers: int = 8) -> None:
    """Audit all historical runs into a fresh directory without copying their HDFs."""
    if not 1 <= workers <= 16:
        raise ValueError("Workers must be between 1 and 16")
    output.mkdir(parents=True, exist_ok=False)
    (output / "runs").mkdir()
    (output / "offsets").mkdir()
    logger.remove()
    logger.add(sys.stdout)
    logger.add(output / "audit.log")
    runs_path = input_root / "runs.txt"
    runs = runs_path.read_text().splitlines()
    if not runs or len(set(runs)) != len(runs):
        raise ValueError("Run manifest must be nonempty and unique")
    provenance = _historical_provenance(historical_logs, runs)
    tasks = [
        {
            "dataset": run,
            "input_hdf": str(input_root / "hdf" / f"{run}.hdf"),
            "source_mzml": str(source_root / f"{run}.mzML"),
            "output": str(output),
        }
        for run in runs
    ]
    (output / "tasks.json").write_text(json.dumps(tasks, indent=2) + "\n")
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as executor:
        receipts = []
        for receipt in executor.map(_audit_run, tasks):
            receipts.append(receipt)
            logger.info("Authenticated {}: {} spectra", receipt["dataset"], receipt["rows"])
    report = {
        "acquisition_verified": True,
        "run_manifest": _identity(runs_path),
        "producer": _identity(Path(__file__)),
        "mzml_reader": _identity(Path(__file__).with_name("mzml_windows.py")),
        "runs": receipts,
        "total_rows": sum(item["rows"] for item in receipts),
        "nonempty_label_rows": sum(item["nonempty_label_rows"] for item in receipts),
        "historical_inference_logs": provenance,
        "new_comparison_settings": {"varlen": True, "min_intensity": 0.01, "n_peaks": 800, "n_beams": 10},
        "comparison_scope": "new window versus new ppm inference; historical predictions remain separate",
    }
    (output / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    inputs = {
        "datasets": [
            {
                "name": task["dataset"],
                "regime": "tryptic",
                "application": "metaproteomics",
                "smoke_group": "metaproteomics",
                "path": task["input_hdf"],
                "dataset_type": "in_memory",
                "is_preprocessed": False,
            }
            for task in tasks
        ]
    }
    (output / "INPUTS.yaml").write_text(yaml.safe_dump(inputs, sort_keys=False))


if __name__ == "__main__":
    app()
