"""Shared chemical scoring and annotation exports for external peptide predictions."""

import glob
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pandas as pd
import torch
from loguru import logger
from pyteomics import mgf

from alphanovo.peptides import parse_modified_sequence, reference_residue_masses
from alphanovo.tokenizers import Alphabet, BatchConverter
from alphanovo.utils.metrics import MassAUC, MassPrecisionRecallBatched, MassRecallAtFDR

PredictionData = tuple[list[str], list[str], list[str], torch.Tensor | None]
PredictionLoader = Callable[[str], PredictionData | None]


def extract_aa_sequence_and_mod_details(
    sequences: list[str], *, source: str = "predictions"
) -> tuple[list[str], list[str], list[str]]:
    """Parse peptide annotations without discarding unresolved labels.

    Parameters
    ----------
    sequences : list[str]
        Raw peptide labels.
    source : str
        Input path or description used in parsing errors.

    Returns
    -------
    tuple[list[str], list[str], list[str]]
        Residue sequences, semicolon-separated modifications, and sites.

    Raises
    ------
    ValueError
        If a label cannot be parsed, with its source and zero-based row index.
    """
    processed_sequences, processed_mods, processed_mod_sites = [], [], []
    for index, sequence in enumerate(sequences):
        try:
            aa_sequence, mods, mod_sites, _ = parse_modified_sequence(sequence)
        except ValueError as error:
            raise ValueError(f"{source}: spectrum_index={index}, label={sequence!r}: {error}") from error
        processed_sequences.append(aa_sequence)
        processed_mods.append(";".join(mods))
        processed_mod_sites.append(";".join(map(str, mod_sites)))
    return processed_sequences, processed_mods, processed_mod_sites


def tokenize_sequences(sequences: list[str], mods: list[str], mod_sites: list[str]) -> torch.Tensor:
    """Tokenize processed sequences for the immunopeptidomics workflow.

    Parameters
    ----------
    sequences : list[str]
        List of amino acid sequences.
    mods, mod_sites : list[str]
        Semicolon-separated modifications and corresponding sites.

    Returns
    -------
    torch.Tensor
        Tokenized sequences in the model alphabet.
    """
    batch = {"sequence": sequences, "mods": mods, "mod_sites": mod_sites}
    batch_converter = BatchConverter(Alphabet())
    _, tokenized = batch_converter.process_batch(batch)
    return tokenized


@dataclass
class PreparedPredictions:
    """Aligned annotations and chemical masses shared by scoring and export."""

    rows: pd.DataFrame
    prediction_masses: list[list[float]]
    reference_masses: list[list[float]]
    confidence: torch.Tensor | None


def _resolve_mass_rows(
    annotations: tuple[list[str], list[str], list[str]], *, source: str, allow_empty: bool
) -> list[list[float]]:
    masses = []
    for index, (sequence, mods, sites) in enumerate(zip(*annotations, strict=True)):
        if allow_empty and not sequence and not mods and not sites:
            masses.append([])
            continue
        try:
            masses.append(reference_residue_masses(sequence, mods, sites).tolist())
        except ValueError as error:
            raise ValueError(
                f"{source}: spectrum_index={index}, sequence={sequence!r}, mods={mods!r}, sites={sites!r}: {error}"
            ) from error
    return masses


def prepare_file_pair(
    pred_path: str, mgf_path: str, load_predictions_func: PredictionLoader
) -> PreparedPredictions | None:
    """Load aligned predictions and resolve every prediction and reference once.

    Parameters
    ----------
    pred_path, mgf_path : str
        Prediction file and corresponding ground-truth MGF file.
    load_predictions_func : callable
        Baseline-specific loader returning sequences, modifications, sites, and scores.

    Returns
    -------
    PreparedPredictions | None
        Annotation rows and explicit residue masses, or None if loading failed.

    Raises
    ------
    ValueError
        If row counts differ or reference/prediction chemistry cannot be resolved.
    """
    pred_data = load_predictions_func(pred_path)
    if pred_data is None:
        return None
    pred_sequences, pred_mods, pred_mod_sites, confidence = pred_data
    raw_references = [spectrum["params"].get("seq", "") for spectrum in mgf.read(mgf_path, use_index=False)]
    reference_annotations = extract_aa_sequence_and_mod_details(raw_references, source=mgf_path)
    if len(pred_sequences) != len(raw_references):
        raise ValueError(
            f"Sequence count mismatch: {pred_path} has {len(pred_sequences)} predictions; "
            f"{mgf_path} has {len(raw_references)} references"
        )
    rows = pd.DataFrame(
        {
            "species": extract_species_name(pred_path),
            "spectrum_index": range(len(raw_references)),
            "prediction_sequence": pred_sequences,
            "prediction_mods": pred_mods,
            "prediction_mod_sites": pred_mod_sites,
            "reference_sequence": reference_annotations[0],
            "reference_mods": reference_annotations[1],
            "reference_mod_sites": reference_annotations[2],
        }
    )
    if confidence is not None:
        rows["score"] = confidence.detach().cpu().numpy()
    return PreparedPredictions(
        rows=rows,
        prediction_masses=_resolve_mass_rows(
            (pred_sequences, pred_mods, pred_mod_sites), source=pred_path, allow_empty=True
        ),
        reference_masses=_resolve_mass_rows(reference_annotations, source=mgf_path, allow_empty=False),
        confidence=confidence,
    )


def calculate_metrics(prepared: PreparedPredictions) -> dict[str, Any]:
    """Score all aligned PSMs through the existing explicit-mass metrics.

    Parameters
    ----------
    prepared : PreparedPredictions
        Complete aligned population, including empty predictions.

    Returns
    -------
    dict[str, Any]
        Chemical precision/recall, and AUC and recall at FDR when scores exist.
    """
    alphabet = Alphabet()
    precision_recall = MassPrecisionRecallBatched(alphabet)
    precision_recall.update_masses(prepared.prediction_masses, prepared.reference_masses)
    results: dict[str, Any] = {
        "test/mass_precision_recall": {key: float(value) for key, value in precision_recall.compute().items()}
    }
    if prepared.confidence is not None:
        results["test/mass_auc"] = MassAUC(alphabet).compute_masses(
            prepared.prediction_masses, prepared.reference_masses, prepared.confidence
        )
        results["test/mass_recall_at_fdr"] = MassRecallAtFDR(alphabet).compute_masses(
            prepared.prediction_masses, prepared.reference_masses, prepared.confidence
        )
    return results


def _export_rows(prepared: PreparedPredictions) -> pd.DataFrame:
    metric = MassPrecisionRecallBatched(Alphabet())
    rows = prepared.rows.copy()
    rows["is_correct"] = [
        bool(metric.aa_pep_matching_masses([pred], [ref], conf=None, threshold=None)[4])
        for pred, ref in zip(prepared.prediction_masses, prepared.reference_masses, strict=True)
    ]
    return rows


def extract_species_name(filename: str) -> str:
    """Extract species name from the filename."""
    base_name = os.path.basename(filename)
    species_name = os.path.splitext(base_name)[0]
    species_name = species_name.removesuffix("_predictions")
    species_name = species_name.removesuffix("_reverse_false")
    return species_name.removesuffix("_default")


def process_prediction_folder(  # noqa: PLR0913
    pred_dir: str,
    mgf_dir: str,
    output_csv: str | None,
    file_extension: str,
    load_predictions_func: PredictionLoader,
    *,
    output_predictions: str | None = None,
) -> None:
    """Prepare each file pair once for chemical metrics and annotation exports.

    Parameters
    ----------
    pred_dir, mgf_dir : str
        Directories containing predictions and corresponding reference MGF files.
    output_csv : str | None
        Metrics summary destination; None skips metrics.
    file_extension : str
        Prediction filename suffix.
    load_predictions_func : callable
        Baseline-specific prediction loader.
    output_predictions : str | None
        Optional CSV destination for every aligned PSM and its chemical correctness.
    """
    pred_files = sorted(glob.glob(os.path.join(pred_dir, f"*{file_extension}")))
    results, exports = [], []
    for pred_path in pred_files:
        species_name = extract_species_name(pred_path)
        mgf_path = os.path.join(mgf_dir, f"{species_name}.mgf")
        if not os.path.exists(mgf_path):
            logger.warning(f"Corresponding MGF file not found for {species_name}")
            continue
        logger.info(f"Processing {species_name}...")
        prepared = prepare_file_pair(pred_path, mgf_path, load_predictions_func)
        if prepared is None:
            continue
        if output_csv is not None:
            results.append({"species": species_name, **calculate_metrics(prepared)})
        if output_predictions is not None:
            exports.append(_export_rows(prepared))
    if results:
        pd.DataFrame(results).to_csv(output_csv, index=False)
        logger.info(f"Results saved to {output_csv}")
    if exports:
        pd.concat(exports, ignore_index=True).to_csv(output_predictions, index=False)
        logger.info(f"Predictions exported to {output_predictions}")
