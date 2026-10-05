"""Audit direct raw monoisotopic trailer metadata without substituting masses."""

import hashlib
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer
from loguru import logger

app = typer.Typer(no_args_is_help=True)
JOIN_KEYS = ["dataset", "metadata_project_name", "normalized_raw_name", "source_spec_idx"]


def identity(path: Path) -> dict:
    """Return a stable read-only artifact identity."""
    before = path.stat()
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"Source changed during hashing: {path}")
    return {"path": str(path.resolve()), "sha256": digest, "bytes": after.st_size, "mtime_ns": after.st_mtime_ns}


def parse_trailer(value: str, *, present: bool) -> dict:
    """Distinguish undefined raw fields while preserving a valid direct value.

    Parameters
    ----------
    value : str
        Original trailer text, including any whitespace.
    present : bool
        Whether the original trailer explicitly contains the field.

    Returns
    -------
    dict
        Direct m/z, validity, parse status and legacy helper fallback state.
        The direct mass is NaN for absent, malformed, nonfinite or nonpositive
        fields. The helper fallback flag is descriptive and never substitutes.
    """
    number = math.nan
    status = "missing" if not present else "empty" if not value.strip() else "valid"
    if status == "valid":
        try:
            number = float(value.strip())
        except ValueError:
            status = "unparseable"
        else:
            if not math.isfinite(number):
                status = "nonfinite"
            elif number <= 0:
                status = "nonpositive"
    fallback = math.isfinite(number) and number < 1
    return {
        "raw_monoisotopic_mz": number if status == "valid" else math.nan,
        "raw_monoisotopic_mz_valid": status == "valid",
        "raw_monoisotopic_status": status,
        "legacy_helper_would_fallback": fallback,
    }


def _extract(task: dict, output: Path, python: Path) -> pd.DataFrame:
    prefix = output / "raw" / f"{task['task']:03d}"
    task_path = output / "tasks" / f"{task['task']:03d}.json"
    with task_path.open("x") as stream:
        json.dump(task, stream, indent=2)
    env = os.environ.copy()
    env["PATH"] = f"{python.parent}:{env['PATH']}"
    env["LD_LIBRARY_PATH"] = str(python.parent.parent / "lib")
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[3])
    code = "import sys; from experiments.ablations.isolation_window.direct_monoisotopic_raw import extract; extract(*sys.argv[1:])"
    with prefix.with_suffix(".log").open("x") as log:
        subprocess.run(  # noqa: S603 - configured interpreter; arguments never pass through a shell.
            [str(python), "-c", code, str(task_path), str(prefix)],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=300,
        )
    frame = pd.read_csv(
        prefix.with_suffix(".csv"),
        keep_default_na=False,
        float_precision="round_trip",
        dtype={"raw_trailer_monoisotopic_value": str, "raw_trailer_charge_value": str},
    )
    frame["dataset"] = task["dataset"]
    frame["metadata_project_name"] = task["project"]
    frame["normalized_raw_name"] = task["normalized_raw_name"]
    logger.info("Verified direct trailer fields: task {} ({} scans)", task["task"], len(frame))
    return frame


def join_rows(original: pd.DataFrame, direct: pd.DataFrame) -> pd.DataFrame:
    """Retain original rows and duplicates while requiring unique raw scan joins."""
    if original.duplicated(["dataset", "spec_idx"]).any():
        raise ValueError("Original dataset/spec_idx keys must be unique.")
    direct = direct.drop(columns="raw_scan_number")
    joined = original.merge(direct, on=JOIN_KEYS, how="left", validate="many_to_one", sort=False, indicator=True)
    if len(joined) != len(original) or not (joined._merge == "both").all():
        raise ValueError("Every original row must have a direct acquisition lookup.")
    if not joined[["dataset", "spec_idx"]].equals(original[["dataset", "spec_idx"]]):
        raise ValueError("Original source row order changed.")
    for actual, expected in (("direct_raw_rt", "raw_rt"), ("direct_raw_centre", "raw_recorded_centre")):
        if not np.array_equal(joined[actual], joined[expected]):
            raise ValueError(f"Direct acquisition differs from original audit: {actual}")
    parsed = [
        parse_trailer(str(value), present=bool(present))
        for value, present in zip(
            joined.raw_trailer_monoisotopic_value, joined.raw_trailer_monoisotopic_present, strict=True
        )
    ]
    joined = joined.rename(columns={"raw_monoisotopic_mz": "legacy_helper_monoisotopic_mz"})
    for key in parsed[0]:
        joined[key] = [row[key] for row in parsed]
    valid = joined.raw_monoisotopic_mz_valid & ~joined.legacy_helper_would_fallback
    if not np.array_equal(joined.loc[valid, "raw_monoisotopic_mz"], joined.loc[valid, "legacy_helper_monoisotopic_mz"]):
        raise ValueError("Direct valid monoisotopic values differ from the previous helper extraction.")
    joined["raw_monoisotopic_offset_th"] = joined.raw_monoisotopic_mz - joined.isolation_window_target_mz
    return joined.drop(columns="_merge")


@app.command()
def run(
    acquisition_audit: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    raw_python: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output: Annotated[Path, typer.Option()],
    workers: Annotated[int, typer.Option(min=1, max=8)] = 8,
) -> None:
    """Create an immutable direct-trailer audit within this worktree's logs."""
    output = output.resolve()
    if not output.is_relative_to(Path(__file__).resolve().parents[3] / "logs"):
        raise ValueError("Outputs must stay inside this worktree's logs.")
    output.mkdir(parents=True, exist_ok=False)
    for name in ("raw", "tasks", "producer"):
        (output / name).mkdir()
    logger.remove()
    logger.add(sys.stdout)
    logger.add(output / "audit.log", mode="x")
    for name in ("direct_monoisotopic.py", "direct_monoisotopic_raw.py"):
        (output / "producer" / name).write_bytes(Path(__file__).with_name(name).read_bytes())
    audit_identity = identity(acquisition_audit)
    prior = json.loads(acquisition_audit.read_text())
    if not prior["acquisition_verified"]:
        raise ValueError("The original acquisition audit must be complete.")
    original_path = Path(prior["offsets"]["path"])
    if identity(original_path)["sha256"] != prior["offsets"]["sha256"]:
        raise ValueError("Audited source rows changed.")
    original = pd.read_csv(original_path, keep_default_na=False, float_precision="round_trip")
    manifest = acquisition_audit.parent / "acquisition_tasks.json"
    tasks = json.loads(manifest.read_text())
    receipts = {row["task"]: row for row in prior["acquisitions"]}
    if {task["task"] for task in tasks} != set(receipts):
        raise ValueError("Raw task coverage differs from the completed audit.")
    for task in tasks:
        task["prior_source_identity"] = receipts[task["task"]]["source"]
        if task["source"] != task["prior_source_identity"]["path"]:
            raise ValueError("Original raw path differs from its pinned identity.")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        direct = pd.concat(pool.map(lambda task: _extract(task, output, raw_python), tasks), ignore_index=True)
    joined = join_rows(original, direct)
    joined.to_csv(output / "offsets.csv", index=False, na_rep="NaN", mode="x")
    report = {
        "status": "verified",
        "rows": len(joined),
        "valid_rows": int(joined.raw_monoisotopic_mz_valid.sum()),
        "undefined_rows": int((~joined.raw_monoisotopic_mz_valid).sum()),
        "status_counts": joined.raw_monoisotopic_status.value_counts().to_dict(),
        "legacy_helper_fallback_rows": int(joined.legacy_helper_would_fallback.sum()),
        "species": {
            name: {
                "rows": len(group),
                "valid_rows": int(group.raw_monoisotopic_mz_valid.sum()),
                "status_counts": group.raw_monoisotopic_status.value_counts().to_dict(),
            }
            for name, group in joined.groupby("dataset", sort=False)
        },
        "source_acquisition_audit": audit_identity,
        "source_offsets": identity(original_path),
        "task_manifest": identity(manifest),
        "offsets": identity(output / "offsets.csv"),
        "acquisitions": [json.loads(path.read_text()) for path in sorted((output / "raw").glob("*.json"))],
        "producer": identity(Path(__file__)),
        "join_keys": JOIN_KEYS,
        "rows_and_duplicate_acquisitions_preserved": True,
        "missing_policy": "Direct absent, empty, unparseable, nonfinite or nonpositive trailer fields become NaN; no substitution",
    }
    if identity(acquisition_audit) != audit_identity:
        raise ValueError("Original acquisition audit changed during extraction.")
    with (output / "audit.json").open("x") as stream:
        json.dump(report, stream, indent=2)
    logger.info(
        "Verified {} rows: {} valid, {} undefined", report["rows"], report["valid_rows"], report["undefined_rows"]
    )


if __name__ == "__main__":
    app()
