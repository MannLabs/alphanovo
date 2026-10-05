"""Summarize raw prediction, precursor and recorded isolation-window offsets."""

import hashlib
import json
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.logging import configure_logging

app = typer.Typer(no_args_is_help=True)
MODES = ("ppm", "window")
KEYS = ["dataset", "spec_idx"]


def digest(path: Path) -> str:
    """Return a file's SHA-256 content digest."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verified(identity: dict) -> Path:
    """Verify an artifact against its producing audit's content digest."""
    path = Path(identity["path"])
    if digest(path) != identity["sha256"]:
        raise ValueError(f"Audited content changed: {path}")
    return path


def quantities(frame: pd.DataFrame) -> pd.DataFrame:
    """Calculate signed raw offsets and the two distinct ppm quantities.

    Parameters
    ----------
    frame : pandas.DataFrame
        Exactly paired rows containing recorded precursor/window metadata and
        saved prediction m/z and emission flags for both inference modes.

    Returns
    -------
    pandas.DataFrame
        A copy with unshifted offsets in Th, window-centre-normalized half-widths
        in ppm and observed-precursor-normalized prediction errors in ppm.
    """
    result = frame.copy()
    centre = result["isolation_window_target_mz"].to_numpy(dtype=float)
    observed = result["precursor_mz_observed"].to_numpy(dtype=float)
    if not np.isfinite(centre).all() or not np.isfinite(observed).all():
        raise ValueError("Recorded centres and observed precursor m/z must be finite.")
    if (centre <= 0).any() or (observed <= 0).any():
        raise ValueError("Recorded centres and observed precursor m/z must be positive.")
    result["observed_offset_th"] = observed - centre
    raw = result["raw_monoisotopic_mz"].to_numpy(dtype=float)
    valid = result["raw_monoisotopic_mz_valid"].to_numpy()
    if valid.dtype != bool or not np.array_equal(valid, np.isfinite(raw) & (raw > 0)):
        raise ValueError("Direct trailer masses must agree with their explicit validity flags.")
    result["raw_monoisotopic_offset_th"] = np.where(valid, raw - centre, np.nan)
    for side in ("lower", "upper"):
        width = result[f"isolation_window_{side}_offset"].to_numpy(dtype=float)
        if not np.isfinite(width).all() or (width < 0).any():
            raise ValueError("Recorded half-widths must be finite and nonnegative.")
        result[f"window_{side}_half_width_ppm"] = 1e6 * width / centre
    for mode in MODES:
        emitted = result[f"{mode}_emitted"].to_numpy()
        if emitted.dtype != bool:
            raise ValueError("Emission flags must be explicit booleans.")
        predicted = result[f"{mode}_predicted_mz"].to_numpy(dtype=float)
        if not np.isfinite(predicted[emitted]).all() or (predicted[emitted] <= 0).any():
            raise ValueError("Emitted peptides require finite positive predicted m/z.")
        result[f"{mode}_predicted_offset_th"] = np.where(emitted, predicted - centre, np.nan)
        result[f"{mode}_prediction_observed_error_ppm"] = np.where(
            emitted, 1e6 * (predicted - observed) / observed, np.nan
        )
        result[f"{mode}_prediction_raw_mono_error_ppm"] = np.where(
            emitted & valid, 1e6 * (predicted - raw) / raw, np.nan
        )
    return result


def summaries(frame: pd.DataFrame) -> pd.DataFrame:
    """Summarize every spectrum, including repeated peptide sequences.

    Parameters
    ----------
    frame : pandas.DataFrame
        Per-spectrum quantities returned by ``quantities``.

    Returns
    -------
    pandas.DataFrame
        Pooled and per-dataset signed/absolute means, medians and full ranges.
        Non-emissions and missing direct raw masses retain their source rows.
        A quantity with no valid measurements has zero values and NaN statistics.
    """
    columns = [
        "observed_offset_th",
        "raw_monoisotopic_offset_th",
        "window_lower_half_width_ppm",
        "window_upper_half_width_ppm",
    ]
    columns.extend(
        f"{mode}_{quantity}"
        for mode in MODES
        for quantity in ("predicted_offset_th", "prediction_observed_error_ppm", "prediction_raw_mono_error_ppm")
    )
    rows = []
    groups = [("all_spectra", frame), *list(frame.groupby("dataset", sort=False))]
    for dataset, group in groups:
        for column in columns:
            values = group[column].dropna().to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite measurements: {dataset}: {column}")
            rows.append(
                {
                    "dataset": dataset,
                    "quantity": column,
                    "n_spectra": len(group),
                    "n_values": len(values),
                    "mean_signed": float(values.mean()) if len(values) else float("nan"),
                    "mean_absolute": float(np.abs(values).mean()) if len(values) else float("nan"),
                    "median_signed": float(np.median(values)) if len(values) else float("nan"),
                    "median_absolute": float(np.median(np.abs(values))) if len(values) else float("nan"),
                    "minimum": float(values.min()) if len(values) else float("nan"),
                    "maximum": float(values.max()) if len(values) else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def load_paired(audit_path: Path, raw_audit_path: Path) -> tuple[pd.DataFrame, dict]:
    """Load content-verified acquisition and prediction data from completed analysis."""
    audit = json.loads(audit_path.read_text())
    acquisition_path = verified(audit["acquisition_audit"])
    acquisition = json.loads(acquisition_path.read_text())
    offsets_path = verified(acquisition["offsets"])
    columns = [
        *KEYS,
        "charge",
        "precursor_mz_observed",
        "isolation_window_target_mz",
        "isolation_window_lower_offset",
        "isolation_window_upper_offset",
    ]
    offsets = pd.read_csv(offsets_path, usecols=columns, float_precision="round_trip")
    paired_path = verified(
        {"path": str(audit_path.parent / "paired_spectra.csv"), "sha256": audit["artifacts"]["paired_spectra.csv"]}
    )
    paired = pd.read_csv(paired_path, usecols=[*KEYS, "ppm_emitted", "window_emitted"])
    result = offsets.merge(paired, on=KEYS, how="outer", validate="one_to_one", indicator=True)
    if not result.pop("_merge").eq("both").all():
        raise ValueError("Acquisition and analysed predictions must contain identical spectrum IDs.")
    raw_audit = json.loads(raw_audit_path.read_text())
    if verified(raw_audit["source_acquisition_audit"]).resolve() != acquisition_path.resolve():
        raise ValueError("Direct trailer audit must use the same authenticated acquisitions.")
    raw = pd.read_csv(verified(raw_audit["offsets"]), float_precision="round_trip")
    raw = raw[[*KEYS, "raw_monoisotopic_mz", "raw_monoisotopic_mz_valid"]]
    result = result.merge(raw, on=KEYS, how="outer", validate="one_to_one", indicator=True)
    if not result.pop("_merge").eq("both").all():
        raise ValueError("Direct trailer extraction must retain every original spectrum.")
    identities = []
    for dataset in audit["datasets"]:
        for mode in MODES:
            identity = dataset["modes"][mode]["predictions"]
            path = verified(identity)
            predictions = pd.read_csv(path, usecols=["spec_idx", "predicted_mz"], float_precision="round_trip")
            predictions["dataset"] = dataset["name"]
            predictions = predictions.rename(columns={"predicted_mz": f"{mode}_predicted_mz"})
            selected = result["dataset"].eq(dataset["name"])
            joined = result.loc[selected, KEYS].merge(
                predictions, on=KEYS, how="outer", validate="one_to_one", indicator=True
            )
            if not joined.pop("_merge").eq("both").all():
                raise ValueError(f"Prediction spectrum coverage changed: {path}")
            lookup = joined.set_index("spec_idx")[f"{mode}_predicted_mz"]
            result.loc[selected, f"{mode}_predicted_mz"] = result.loc[selected, "spec_idx"].map(lookup)
            identities.append(identity)
    expected = sum(dataset["n_spectra"] for dataset in audit["datasets"])
    if len(result) != expected:
        raise ValueError("Every originally evaluated spectrum must enter the offset comparison.")
    provenance = {
        "pairing_audit": {"path": str(audit_path), "sha256": digest(audit_path)},
        "acquisition_audit": audit["acquisition_audit"],
        "offsets": acquisition["offsets"],
        "predictions": identities,
        "checkpoint_sha256": audit["checkpoint_sha256"],
        "direct_raw_audit": {"path": str(raw_audit_path), "sha256": digest(raw_audit_path)},
    }
    return quantities(result), provenance


@app.command()
def run(
    pairing_audit: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    direct_raw_audit: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output_root: Annotated[Path, typer.Option()],
) -> None:
    """Write all-spectrum offset measurements and descriptive summaries to a fresh path."""
    output_root = output_root.resolve()
    repository = Path(__file__).resolve().parents[3]
    if not output_root.is_relative_to(repository) or output_root == repository:
        raise ValueError("Write the new measurement under this repository, separate from shared inputs.")
    output_root.mkdir(parents=True, exist_ok=False)
    configure_logging(output_root / "analysis.log")
    frame, provenance = load_paired(pairing_audit.resolve(), direct_raw_audit.resolve())
    frame.to_csv(output_root / "per_spectrum_offsets.csv", index=False)
    summary = summaries(frame)
    summary.to_csv(output_root / "summary.csv", index=False)
    provenance["producer"] = {
        "path": str(Path(__file__).resolve()),
        "sha256": digest(Path(__file__)),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    provenance["measurement"] = {
        "population": "every original spectrum; repeated peptides retained; no score or correctness filter",
        "isotope_correction": "none; raw unshifted monoisotopic prediction m/z",
        "predicted_mz": "saved production predicted_mz, calculated with float32 token masses",
        "prediction_offset_th": "predicted_mz - isolation_window_target_mz",
        "observed_offset_th": "precursor_mz_observed - isolation_window_target_mz",
        "observed_precursor_definition": "model input; historical dda=False isolation centre, not direct raw mono",
        "raw_monoisotopic_offset_th": "direct raw trailer Monoisotopic M/Z - isolation_window_target_mz",
        "raw_monoisotopic_missing": "retained source rows with undefined direct trailer values; no fallback",
        "window_half_width_ppm": "1e6 * recorded half-width / isolation_window_target_mz",
        "prediction_observed_error_ppm": "1e6 * (predicted_mz - precursor_mz_observed) / precursor_mz_observed",
        "prediction_raw_mono_error_ppm": "1e6 * (predicted_mz - direct raw trailer m/z) / direct raw trailer m/z",
        "average": "arithmetic mean of per-spectrum values, spectrum-weighted",
        "configured_ppm_half_tolerance": 50,
    }
    (output_root / "audit.json").write_text(json.dumps(provenance, indent=2) + "\n")
    logger.info("Summarized {} paired spectra in {}", len(frame), output_root)


if __name__ == "__main__":
    app()
