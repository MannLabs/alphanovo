"""Record retained duplicate-label spectra and the completed audit's producers."""

import json
from pathlib import Path

import h5py
import pandas as pd
import typer

from experiments.ablations.isolation_window.audit import arrays_equal, file_identity

app = typer.Typer()


def duplicate_spectra(path: Path, rows: pd.DataFrame) -> dict:
    """Compare observed spectral arrays across labels of the same acquisition.

    Parameters
    ----------
    path : Path
        Read-only audited HDF containing flat observed spectral arrays.
    rows : pandas.DataFrame
        Ordered precursor audit rows for this HDF.

    Returns
    -------
    dict
        Per-acquisition duplicate-label comparisons, retaining every label.
    """
    keys = ["metadata_project_name", "normalized_raw_name", "source_spec_idx"]
    duplicates = rows[rows.duplicated(keys, keep=False)]
    findings = []
    with h5py.File(path, "r") as handle:
        precursors = handle["library/precursor_df"]
        fragments = handle["library/fragment_df"]
        for key, group in duplicates.groupby(keys, sort=False):
            spectra = []
            for index in group.row_index:
                start = int(precursors["flat_frag_start_idx"][index])
                stop = int(precursors["flat_frag_stop_idx"][index])
                spectra.append({name: fragments[name][start:stop] for name in ("mz", "intensity")})
            exact = all(
                arrays_equal(first[name], other[name])
                for first in spectra[:1]
                for other in spectra[1:]
                for name in ("mz", "intensity")
            )
            findings.append(
                {
                    "project": key[0],
                    "normalized_raw_name": key[1],
                    "source_spec_idx": int(key[2]),
                    "row_indices": group.row_index.tolist(),
                    "sequences": group.sequence.tolist(),
                    "mods": group.mods.tolist(),
                    "charges": group.charge.tolist(),
                    "observed_spectral_arrays_exact": exact,
                }
            )
    return {
        "duplicate_keys": len(findings),
        "keys_with_identical_observed_spectra": sum(item["observed_spectral_arrays_exact"] for item in findings),
        "keys": findings,
    }


@app.command()
def main(audit: Path, output: Path) -> None:
    """Verify duplicate spectral contents without rewriting the completed audit."""
    if output.exists():
        raise FileExistsError(output)
    report = json.loads(audit.read_text())
    rows = pd.read_csv(report["offsets"]["path"], keep_default_na=False, float_precision="round_trip")
    findings = {}
    for dataset, identity in report["species"].items():
        for key in ("source_hdf", "window_hdf"):
            path = Path(identity[key]["path"])
            if path.stat().st_mtime_ns != identity[key]["mtime_ns"]:
                raise ValueError(f"Input changed after audit: {path}")
        findings[dataset] = duplicate_spectra(Path(identity["window_hdf"]["path"]), rows[rows.dataset == dataset])
    producers = {path.name: file_identity(path) for path in sorted((audit.parent / "producer").glob("*.py"))}
    result = {
        "audit": file_identity(audit),
        "producer": file_identity(Path(__file__)),
        "completed_audit_producer_snapshots": producers,
        "duplicate_spectra": findings,
        "input_mtimes_unchanged_after_audit": True,
        "label_mass_recomputation_exact": all(
            item["theoretical_mass"]["maximum_absolute_difference_th"] == 0 for item in report["species"].values()
        ),
    }
    output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    app()
