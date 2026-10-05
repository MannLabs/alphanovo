"""Paired native-emission diagnostics for cohorts without peptide ground truth."""

import csv
import json
import multiprocessing
import os
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import h5py
import numpy as np
import torch
import typer
from loguru import logger
from omegaconf import OmegaConf

from alphanovo.dataset.column_config import ColumnConfig
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.data_tensors import coerce_token_sequences
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.metrics import MassRecallAtFDR
from alphanovo.utils.window_scoring import compute_isotope_adjusted_precursor_bounds
from experiments.ablations.inference.run import validate_output_root, verify_input_identity
from experiments.ablations.isolation_window.analysis import MODES, _prediction_rows, _scientific_settings, sha256
from experiments.ablations.isolation_window.application_reporting import (
    aggregate_applications,
    input_audit_provenance,
    write_application_report,
)
from experiments.ablations.isolation_window.run import _write_csv

SOURCE_COLUMNS = (
    "spec_idx",
    "charge",
    "precursor_mz_observed",
    "isolation_window_target_mz",
    "isolation_window_lower_offset",
    "isolation_window_upper_offset",
)
CHANGE_STATES = ("both_retained_unchanged", "both_retained_changed", "ppm_only", "window_only", "neither_retained")
app = typer.Typer(no_args_is_help=True)


def _completed_unlabelled(record: dict, job: dict) -> dict:
    dataset = verify_input_identity(record, job)
    directory = Path(job["destination"])
    config_path = directory / "config.yaml"
    if sha256(config_path) != job["config_sha256"]:
        raise ValueError(f"Inference configuration changed: {directory}")
    execution = json.loads((directory / "execution.json").read_text())
    if (
        execution["returncode"] != 0
        or execution["checkpoint"] != record["checkpoints"]["baseline"]
        or execution["dataset"] != dataset
        or execution["config_sha256"] != job["config_sha256"]
    ):
        raise ValueError(f"Incomplete or mismatched inference receipt: {directory}")
    config = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
    if (
        config["ablation"]["name"] != "baseline"
        or config["inference_ablation"]["name"] != job["profile"]
        or config["inference"]["model"]["checkpoint"] != record["checkpoints"]["baseline"]["path"]
        or config["inference"]["peak_path"] != dataset["path"]
        or config["inference"]["output_path"] != str(directory / "results")
    ):
        raise ValueError(f"Inference configuration disagrees with manifested inputs: {directory}")
    if config["debug"]["enable"] or config["inference"]["compute_metrics"]:
        raise ValueError("Unlabelled diagnostics require full inference with compute_metrics=false.")
    return config


def _source_metadata(dataset: dict) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    columns = {name: [] for name in SOURCE_COLUMNS}
    selected_columns = {}
    for identity in dataset["files"]:
        path = Path(identity["path"])
        if path.suffix != ".hdf":
            raise ValueError("Unlabelled paired diagnostics require explicit HDF inputs.")
        with h5py.File(path, "r") as handle:
            precursor = handle["library/precursor_df"]
            mz_column = ColumnConfig.resolve_precursor_mz_column(sorted(precursor.keys()))
            selected_columns[str(path)] = mz_column
            for name in SOURCE_COLUMNS:
                original_name = mz_column if name == "precursor_mz_observed" else name
                columns[name].append(precursor[original_name][:])
    if len(set(selected_columns.values())) != 1:
        raise ValueError("Paired files must use the same production precursor m/z column.")
    merged = {name: np.concatenate(values) for name, values in columns.items()}
    identifiers = merged["spec_idx"]
    if not len(identifiers) or len(np.unique(identifiers)) != len(identifiers):
        raise ValueError(f"Require nonempty unique source spectrum IDs: {dataset['name']}")
    order = np.argsort(identifiers, kind="stable")
    return {name: values[order] for name, values in merged.items()}, selected_columns


def precursor_diagnostics(tokens: list[torch.Tensor], source: dict, settings: dict, alphabet: Alphabet) -> dict:
    """Use production float32 mass and isotope bounds for both precursor rules.

    Parameters
    ----------
    tokens : list of torch.Tensor
        Paired prediction tokens in source spectrum order.
    source : dict
        Observed precursor, charge and recorded isolation-window arrays.
    settings : dict
        Resolved inference configuration, including ppm and isotope limits.
    alphabet : Alphabet
        The inference alphabet used to calculate peptide precursor masses.

    Returns
    -------
    dict
        Predicted m/z and per-mode boolean isotope-match matrices. Empty
        predictions have no accepted isotope, regardless of their empty mass.
    """
    charges = torch.as_tensor(source["charge"], dtype=torch.float32)
    observed = torch.as_tensor(source["precursor_mz_observed"], dtype=torch.float32)
    windows = torch.as_tensor(np.column_stack([source[name] for name in SOURCE_COLUMNS[3:]]), dtype=torch.float32)
    width = max(1, *(len(row) for row in tokens))
    predictions = alphabet.pad_to_length(tokens, width)
    mass = alphabet.calc_mass_batch_from_tokens(predictions, charges)
    emitted = torch.tensor([any(int(token) not in alphabet.special_indices for token in row) for row in tokens])
    result = {"predicted_mz": np.where(emitted.numpy(), mass.numpy(), np.nan)}
    precursor = torch.stack([torch.zeros_like(charges), charges, observed], dim=-1)
    for mode in MODES:
        lower, upper = compute_isotope_adjusted_precursor_bounds(
            precursors=precursor,
            isolation_windows=windows,
            precursor_mass_tol=settings["precursor_mass_tol"],
            isotope_error_range=tuple(settings["isotope_error_range"]),
            precursor_match_mode=mode,
            device=torch.device("cpu"),
            dtype=mass.dtype,
        )
        result[mode] = (((mass[:, None] >= lower) & (mass[:, None] <= upper)) & emitted[:, None]).numpy()
    return result


def _mode_predictions(job: dict, source: dict, config: dict, alphabet: Alphabet) -> dict:
    rows, identity = _prediction_rows(job)
    mapped = {int(row["spec_idx"]): row for row in rows}
    identifiers = source["spec_idx"]
    if set(mapped) != set(identifiers):
        raise ValueError(f"Prediction/source spectrum coverage differs: {job['destination']}")
    rows = [mapped[int(identifier)] for identifier in identifiers]
    tokens = coerce_token_sequences(row["peptide_prediction"] for row in rows)
    if any(int(token) not in alphabet.idx_to_tok for row in tokens for token in row):
        raise ValueError("A prediction token is outside the inference alphabet.")
    canonical = [tuple(int(token) for token in row if int(token) not in alphabet.special_indices) for row in tokens]
    emitted = np.asarray([bool(row) for row in canonical])
    scores = np.asarray([float(row["score"]) for row in rows], dtype=np.float64)
    if not np.isfinite(scores[emitted]).all():
        raise ValueError("Emitted predictions require finite native scores.")
    return {
        "scores": scores,
        "emitted": emitted,
        "tokens": canonical,
        "identity": identity,
        "diagnostics": precursor_diagnostics(tokens, source, config["inference"], alphabet),
    }


def _load_dataset(record: dict, dataset: dict, jobs: dict, alphabet: Alphabet) -> tuple[dict, dict, dict]:
    configs = {mode: _completed_unlabelled(record, jobs[(dataset["name"], mode)]) for mode in MODES}
    settings = {mode: _scientific_settings(configs[mode], mode) for mode in MODES}
    if settings["ppm"] != settings["window"]:
        raise ValueError(f"Paired scientific settings differ beyond precursor mode: {dataset['name']}")
    source, mz_columns = _source_metadata(dataset)
    hashes = {item["path"]: sha256(Path(item["path"])) for item in dataset["files"]}
    identity = dataset["audit_hdf"]
    if len(hashes) != 1 or Path(next(iter(hashes))).resolve() != Path(identity["path"]).resolve():
        raise ValueError("Application inference must use its independently audited HDF.")
    if next(iter(hashes.values())) != identity["sha256"]:
        raise ValueError("Application HDF differs from its independently audited content.")
    predictions = {
        mode: _mode_predictions(jobs[(dataset["name"], mode)], source, configs[mode], alphabet) for mode in MODES
    }
    predictions["agreement"] = prediction_agreement(predictions, alphabet)
    audit = {
        "dataset": dataset,
        "source_sha256": hashes,
        "observed_precursor_source_columns": mz_columns,
        "settings": settings["ppm"],
        "n_spectra": len(source["spec_idx"]),
        "predictions": {mode: predictions[mode]["identity"] for mode in MODES},
    }
    return source, predictions, audit


def prediction_agreement(predictions: dict, alphabet: Alphabet) -> dict[str, np.ndarray]:
    """Compare paired emissions by exact tokens and production peptide mass matching.

    Parameters
    ----------
    predictions : dict
        Paired canonical token tuples under the ppm and window mode keys.
    alphabet : Alphabet
        Inference alphabet and its residue/modification masses.

    Returns
    -------
    dict of numpy.ndarray
        Exact-token and confidence-independent NOVOR peptide agreement vectors.
        Production matching retains its residue-count and mass tolerances.
    """
    ppm, window = (predictions[mode]["tokens"] for mode in MODES)
    exact = np.asarray([a == b for a, b in zip(ppm, window, strict=True)], dtype=bool)
    width = max(1, *(len(row) for mode in (ppm, window) for row in mode))
    metric = MassRecallAtFDR(alphabet=alphabet, max_len=width)
    left, right = metric.pad_and_stack_sequences(coerce_token_sequences(ppm), coerce_token_sequences(window))
    matched = np.asarray(metric._get_peptide_matches(left, right), dtype=bool)
    return {"token_exact": exact, "mass_matched": matched}


def _paired_rows(dataset: dict, source: dict, predictions: dict, settings: dict) -> Iterator[dict]:
    isotope_errors = range(settings["isotope_error_range"][0], settings["isotope_error_range"][1] + 1)
    for index, identifier in enumerate(source["spec_idx"]):
        row = {
            "dataset": dataset["name"],
            "application": dataset.get("application"),
            "spec_idx": int(identifier),
            "same_prediction_tokens": predictions["ppm"]["tokens"][index] == predictions["window"]["tokens"][index],
            "same_prediction_mass_matched": bool(predictions["agreement"]["mass_matched"][index]),
        }
        row.update({name: source[name][index].item() for name in SOURCE_COLUMNS[1:]})
        for mode in MODES:
            prediction = predictions[mode]
            row.update(
                {
                    f"{mode}_score": float(prediction["scores"][index]),
                    f"{mode}_emitted": bool(prediction["emitted"][index]),
                    f"{mode}_tokens": json.dumps(prediction["tokens"][index]),
                    f"{mode}_predicted_mz": float(prediction["diagnostics"]["predicted_mz"][index]),
                }
            )
            for rule in MODES:
                matched = prediction["diagnostics"][rule][index]
                row[f"{mode}_matches_{rule}"] = bool(matched.any())
                row[f"{mode}_{rule}_isotopes"] = ";".join(
                    str(error) for error, value in zip(isotope_errors, matched, strict=True) if value
                )
        yield row


def emission_summary(dataset: dict, predictions: dict) -> tuple[list[dict], list[dict]]:
    """Summarize paired emissions with explicit all-spectrum and retained denominators.

    Parameters
    ----------
    dataset : dict
        Manifest dataset identity and optional application label.
    predictions : dict
        Native scores, emissions, canonical tokens and precursor diagnostics.

    Returns
    -------
    tuple of list
        Per-mode emission/precursor rates and paired transition-state counts.
        These describe inference outputs and do not estimate peptide correctness.
    """
    base = {"dataset": dataset["name"], "application": dataset.get("application")}
    size = len(predictions["ppm"]["scores"])
    summary, changes = [], []
    for point in ("all_emitted", "score_ge_zero"):
        retained = {
            mode: predictions[mode]["emitted"]
            & ((predictions[mode]["scores"] >= 0) if point == "score_ge_zero" else True)
            for mode in MODES
        }
        for mode in MODES:
            mask = retained[mode]
            count = int(mask.sum())
            row = base | {
                "mode": mode,
                "operating_point": point,
                "n_spectra": size,
                "n_emitted": int(predictions[mode]["emitted"].sum()),
                "n_retained": count,
                "coverage": count / size,
            }
            for rule in MODES:
                matched = int((predictions[mode]["diagnostics"][rule].any(axis=1) & mask).sum())
                row[f"n_matches_{rule}"] = matched
                row[f"{rule}_match_fraction_of_retained"] = matched / count if count else float("nan")
            summary.append(row)
        ppm, window = retained["ppm"], retained["window"]
        for agreement, equal in predictions["agreement"].items():
            states = [ppm & window & equal, ppm & window & ~equal, ppm & ~window, ~ppm & window, ~ppm & ~window]
            if sum(int(mask.sum()) for mask in states) != size:
                raise ValueError("Paired transition states must partition every source spectrum.")
            changes.extend(
                base
                | {
                    "operating_point": point,
                    "agreement_definition": agreement,
                    "state": name,
                    "n_spectra": size,
                    "count": int(mask.sum()),
                    "fraction_of_all_spectra": float(mask.mean()),
                }
                for name, mask in zip(CHANGE_STATES, states, strict=True)
            )
    return summary, changes


def _select_jobs(record: dict) -> dict:
    names = [dataset["name"] for dataset in record["datasets"]]
    if len(set(names)) != len(names) or any(Path(name).name != name or name in {".", ".."} for name in names):
        raise ValueError("Dataset names must be unique safe output filenames.")
    jobs = {}
    for job in record["jobs"]:
        if job["variant"] != "baseline" or job["profile"] not in {f"metadata_{mode}" for mode in MODES}:
            continue
        key = (job["dataset"], job["profile"].removeprefix("metadata_"))
        if key in jobs:
            raise ValueError(f"Duplicate paired evaluation: {key}")
        jobs[key] = job
    expected = {(dataset["name"], mode) for dataset in record["datasets"] for mode in MODES}
    if not expected or set(jobs) != expected:
        raise ValueError("Require both metadata modes for every manifested dataset.")
    return jobs


def _configure_worker(threads: int) -> None:
    if threads < 1:
        raise ValueError("Each analysis worker requires a positive thread count.")
    torch.set_num_threads(threads)


def _sample_task(task: tuple[dict, dict, dict, Path]) -> tuple[list[dict], list[dict], dict]:
    record, dataset, jobs, output = task
    logger.info("Loading paired unlabelled emissions: {}", dataset["name"])
    source, predictions, audit = _load_dataset(record, dataset, jobs, Alphabet())
    path = output / f"{dataset['name']}_paired_emissions.csv"
    rows = _paired_rows(dataset, source, predictions, audit["settings"]["inference"])
    first = next(rows)
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)
    summary, changes = emission_summary(dataset, predictions)
    return summary, changes, audit | {"artifact": {"path": str(path), "sha256": sha256(path)}}


def _sample_results(record: dict, jobs: dict, output: Path, workers: int, threads: int) -> list[tuple]:
    tasks = []
    for dataset in record["datasets"]:
        pair = {(dataset["name"], mode): jobs[(dataset["name"], mode)] for mode in MODES}
        subset = {"datasets": [dataset], "checkpoints": record["checkpoints"]}
        tasks.append((subset, dataset, pair, output))
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(threads)
    if workers == 1:
        _configure_worker(threads)
        return [_sample_task(task) for task in tasks]
    results: list[tuple | None] = [None] * len(tasks)
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_configure_worker,
        initargs=(threads,),
    ) as executor:
        next_index = min(workers, len(tasks))
        pending = {executor.submit(_sample_task, tasks[index]): index for index in range(next_index)}
        for _ in range(len(tasks)):
            future = next(as_completed(pending))
            index = pending.pop(future)
            results[index] = future.result()
            if next_index < len(tasks):
                pending[executor.submit(_sample_task, tasks[next_index])] = next_index
                next_index += 1
    if any(result is None for result in results):
        raise RuntimeError("Every sample must finish before application aggregation.")
    return [result for result in results if result is not None]


def analyze_emissions(manifest: Path, output: Path, *, workers: int = 1, threads_per_worker: int = 4) -> Path:
    """Write matched unlabelled emission diagnostics into a fresh output directory.

    Parameters
    ----------
    manifest : pathlib.Path
        Completed standard inference manifest with compute_metrics disabled.
    output : pathlib.Path
        Fresh destination outside source directories.
    workers, threads_per_worker : int, default=1, 4
        Bounded spawned sample workers and threads per worker.

    Returns
    -------
    pathlib.Path
        Audit linking all per-sample and combined diagnostic artifacts.
    """
    record = json.loads(manifest.read_text())
    if not 1 <= workers <= 4 or not 1 <= threads_per_worker <= 16:
        raise ValueError("Use one to four workers with one to sixteen threads each.")
    output = validate_output_root(output, record["datasets"])
    jobs = _select_jobs(record)
    acquisition = input_audit_provenance(manifest)
    output.mkdir(parents=True, exist_ok=False)
    configure_logging(output / "emissions.log")
    summary, changes, audits = [], [], []
    for point_rows, change_rows, audit in _sample_results(record, jobs, output, workers, threads_per_worker):
        summary.extend(point_rows)
        changes.extend(change_rows)
        audits.append(audit)
    _write_csv(output / "emission_summary.csv", summary)
    _write_csv(output / "prediction_changes.csv", changes)
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "manifest": str(manifest.resolve()),
        "manifest_sha256": sha256(manifest),
        "checkpoint": record["checkpoints"]["baseline"],
        "checkpoint_sha256": sha256(Path(record["checkpoints"]["baseline"]["path"])),
        "alphabet_tokens": Alphabet().tokens,
        "execution": {
            "workers": workers,
            "threads_per_worker": threads_per_worker,
            "start_method": "spawn",
            "sample_outputs": "streamed_csv",
        },
        "datasets": audits,
        "input_provenance": acquisition,
        "interpretation": "paired_inference_outputs_without_correctness_ground_truth",
        "diagnostics": {
            "mass_and_bounds_dtype": "float32",
            "mass_producer": "Alphabet.calc_mass_batch_from_tokens",
            "bounds_producer": "compute_isotope_adjusted_precursor_bounds",
            "scores": "native_with_precursor_penalty",
            "thresholds": ["all_emitted", "score>=0"],
            "prediction_agreement": "token_exact_and_production_NOVOR_peptide_mass_matching",
        },
    }
    path = output / "emissions_audit.json"
    write_application_report(output, aggregate_applications(summary, changes), report)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    logger.info("Wrote paired unlabelled diagnostics: {}", path)
    return path


@app.command()
def run(
    manifest: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output: Annotated[Path, typer.Option()],
    workers: Annotated[int, typer.Option(min=1, max=4)] = 1,
    threads_per_worker: Annotated[int, typer.Option(min=1, max=16)] = 4,
) -> None:
    """Analyze paired metadata profiles without using peptide truth or benchmark metrics."""
    analyze_emissions(manifest, output, workers=workers, threads_per_worker=threads_per_worker)


if __name__ == "__main__":
    app()
