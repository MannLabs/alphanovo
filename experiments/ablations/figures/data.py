"""Load and align completed inference outputs for ablation analysis."""

import csv
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
from omegaconf import OmegaConf
from pyarrow import ipc

from alphanovo.dataset.dataset import BaseSpectraDataset
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.data_tensors import coerce_token_sequences
from alphanovo.utils.metrics import MassRecallAtFDR


@dataclass(frozen=True)
class InferenceSelection:
    """Select one explicit inference profile from a completed manifest.

    Parameters
    ----------
    manifest : pathlib.Path
        Existing evaluation manifest.
    variant : str
        Actual checkpoint variant recorded in the manifest, independent of its
        figure row alias.
    profile : str
        Scientific profile whose outputs enter the comparison.
    """

    manifest: Path
    variant: str
    profile: str = "holdouts"


@dataclass(frozen=True)
class PanelData:
    """Retain paired correctness and reference identities for one figure panel.

    Parameters
    ----------
    name : str
        Explicit panel label.
    variants : tuple of str
        Column order of ``correctness``.
    spectrum_ids : tuple
        Unique ``(dataset, spec_idx)`` row identities.
    backbone_ids : numpy.ndarray
        Unmodified I/L-normalized reference sequences, shared across species.
    correctness : numpy.ndarray
        Boolean array shaped ``(spectra, variants)`` using the recorded metric.
    metadata : dict
        Source identities and effective decoding settings.
    """

    name: str
    variants: tuple[str, ...]
    spectrum_ids: tuple[tuple[str, int], ...]
    backbone_ids: np.ndarray
    correctness: np.ndarray
    metadata: dict
    reference: str = "baseline"


def numeric_metric(value: str) -> float:
    """Parse scalar representations emitted by the existing metrics CSV writer."""
    wrapped = re.fullmatch(r"(?:tensor|np\.float\d+)\(([^,)]+)(?:,.*)?\)", value)
    result = float(wrapped.group(1) if wrapped else value)
    if not math.isfinite(result):
        raise ValueError(f"Nonfinite recorded metric: {value}")
    return result


def score_predictions(rows: list[dict], alphabet: Alphabet) -> tuple[np.ndarray, tuple[tuple[int, ...], ...]]:
    """Reconstruct recorded peptide success, including its existing confidence gate.

    Parameters
    ----------
    rows : list of dict
        Best-beam prediction CSV rows with truth, prediction and score fields.
    alphabet : Alphabet
        The same tokenizer used by the current inference implementation.

    Returns
    -------
    numpy.ndarray
        Per-spectrum success according to the existing mass metric.
    tuple
        Reference token sequences with production padding/truncation applied.
    """
    metric = MassRecallAtFDR(alphabet=alphabet)
    predictions = coerce_token_sequences(row["peptide_prediction"] for row in rows)
    targets = coerce_token_sequences(row["truth"] for row in rows)
    predictions, targets = metric.pad_and_stack_sequences(predictions, targets)
    scores = np.asarray([float(row["score"]) for row in rows])
    if not np.isfinite(scores).all():
        raise ValueError("Prediction scores must be finite.")
    matches = np.asarray(metric._get_peptide_matches(targets, predictions), dtype=bool)
    matches &= scores >= 0
    references = tuple(tuple(row) for row in targets.tolist())
    return matches, references


def _source_references(dataset: dict, alphabet: Alphabet) -> tuple[dict[int, str], dict[int, tuple[int, ...]]]:
    backbones, references = {}, {}
    for identity in dataset["files"]:
        path = Path(identity["path"])
        if not path.is_file():
            raise FileNotFoundError(path)
        stat = path.stat()
        if stat.st_size != identity["size_bytes"] or stat.st_mtime_ns != identity["mtime_ns"]:
            raise ValueError(f"Source input changed since evaluation: {path}")
        if path.suffix != ".arrow":
            continue
        with pa.memory_map(str(path), "r") as handle:
            for batch in ipc.open_stream(handle):
                for row in batch.select(["spec_idx", "sequence", "mods", "mod_sites"]).to_pylist():
                    identifier = int(row["spec_idx"])
                    sequence, mods, sites = (
                        BaseSpectraDataset._normalize_value(row[field]) for field in ("sequence", "mods", "mod_sites")
                    )
                    if identifier in backbones or not re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]+", sequence):
                        raise ValueError(f"Invalid or duplicate source reference identity: {identifier}")
                    backbones[identifier] = sequence.replace("I", "L")
                    # Encoding retains production chemical aliases; decoding cannot recover
                    # original N/Q backbones after deamidation maps their tokens to D/E.
                    references[identifier] = (
                        alphabet.cls_idx,
                        *alphabet.encode(sequence, mods, sites),
                        alphabet.eos_idx,
                    )
    if not backbones:
        raise ValueError("Backbone comparisons require explicit manifested Arrow references.")
    return backbones, references


def _measurement_settings(config: dict) -> dict:
    inference = dict(config["inference"])
    for name in ("model", "peak_path", "output_path", "decoder_directions"):
        inference.pop(name)
    decode_fields = ("prediction_method", "num_return_sequences", "use_constraints", "do_sample", "use_kv_cache")
    return {
        "inference": inference,
        "preprocessing": config["preprocessing"],
        "augmentation": config["augmentation"],
        "decode": {name: config["model"][name] for name in decode_fields},
        "is_preprocessed": config["loaders"]["is_preprocessed"],
    }


def validate_measurement_settings(reference: dict, current: dict, variant: str) -> None:
    """Permit only the declared peak-limit intervention in its training comparison."""
    expected = reference
    if variant == "peaks_200":
        if reference["preprocessing"]["n_peaks"] != 800:
            raise ValueError("The 200-peak ablation requires the recorded 800-peak reference.")
        expected = {**reference, "preprocessing": {**reference["preprocessing"], "n_peaks": 200}}
    if current != expected:
        raise ValueError(f"Measurement settings differ for {variant}.")


def _completed_job(record: dict, job: dict) -> dict:
    directory = Path(job["destination"])
    config_text = (directory / "config.yaml").read_text()
    if hashlib.sha256(config_text.encode()).hexdigest() != job["config_sha256"]:
        raise ValueError(f"Evaluation configuration changed: {directory}")
    execution = json.loads((directory / "execution.json").read_text())
    dataset = next(item for item in record["datasets"] if item["name"] == job["dataset"])
    if (
        execution["returncode"] != 0
        or execution["checkpoint"] != record["checkpoints"][job["variant"]]
        or execution["dataset"] != dataset
        or execution["config_sha256"] != job["config_sha256"]
    ):
        raise ValueError(f"Incomplete or mismatched evaluation evidence: {directory}")
    config = OmegaConf.to_container(OmegaConf.create(config_text), resolve=True)
    if (
        config["ablation"]["name"] != job["variant"]
        or config["inference_ablation"]["name"] != job["profile"]
        or config["inference"]["model"]["checkpoint"] != record["checkpoints"][job["variant"]]["path"]
        or config["inference"]["peak_path"] != dataset["path"]
        or config["inference"]["output_path"] != str(directory / "results")
    ):
        raise ValueError(f"Evaluation configuration does not match its declared inputs: {directory}")
    if config["debug"]["enable"] or not config["inference"]["compute_metrics"]:
        raise ValueError(f"Comparison requires full metric-enabled inference: {directory}")
    return config


def _load_predictions(job: dict, alphabet: Alphabet) -> tuple[list[int], np.ndarray, tuple]:
    directory = Path(job["destination"]) / "results"
    predictions, metrics = list(directory.glob("*_predictions.csv")), list(directory.glob("*_metrics.csv"))
    if len(predictions) != 1 or len(metrics) != 1:
        raise ValueError(f"Expected one predictions and metrics file: {directory}")
    with predictions[0].open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or any(int(row["beam_rank"]) != 0 for row in rows):
        raise ValueError("Comparison requires nonempty best-beam predictions.")
    identifiers = [int(row["spec_idx"]) for row in rows]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Prediction spectrum IDs must be unique.")
    matches, references = score_predictions(rows, alphabet)
    with metrics[0].open(newline="") as handle:
        recorded = {row[""]: numeric_metric(row["value"]) for row in csv.DictReader(handle)}
    point = recorded["test/mass_precision_recall_pep_recall"]
    if not math.isclose(matches.mean(), point, rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"Reconstructed correctness differs from recorded peptide recall: {directory}")
    return identifiers, matches, references


def _selection_jobs(selection: InferenceSelection) -> tuple[dict, dict[str, dict]]:
    record = json.loads(selection.manifest.read_text())
    jobs = {}
    for job in record["jobs"]:
        if job["variant"] == selection.variant and job["profile"] == selection.profile:
            if job["dataset"] in jobs:
                raise ValueError(f"Duplicate selected evaluation for {selection.variant}/{job['dataset']}.")
            jobs[job["dataset"]] = job
    if not jobs:
        raise ValueError(f"No {selection.variant}/{selection.profile} evaluations in {selection.manifest}.")
    return record, jobs


def _load_dataset_pair(
    name: str, variants: tuple[str, ...], selections: dict, alphabet: Alphabet
) -> tuple[list[tuple[str, int]], list[str], np.ndarray, dict]:
    reference_record, _reference_jobs = selections[variants[0]]
    source = next(item for item in reference_record["datasets"] if item["name"] == name)
    backbones, source_tokens = _source_references(source, alphabet)
    order = sorted(backbones)
    reference_tokens = None
    measurement = None
    columns, settings = [], {}
    for variant in variants:
        record, jobs = selections[variant]
        dataset = next(item for item in record["datasets"] if item["name"] == name)
        if dataset != source:
            raise ValueError(f"Models do not share source provenance for {name}.")
        config = _completed_job(record, jobs[name])
        current_settings = _measurement_settings(config)
        if measurement is None:
            measurement = current_settings
        else:
            validate_measurement_settings(measurement, current_settings, variant)
        identifiers, correct, tokens = _load_predictions(jobs[name], alphabet)
        positions = {identifier: index for index, identifier in enumerate(identifiers)}
        if set(positions) != set(backbones):
            raise ValueError(f"Prediction/reference spectrum coverage differs for {variant}/{name}.")
        aligned_tokens = tuple(tokens[positions[identifier]] for identifier in order)
        if reference_tokens is not None and aligned_tokens != reference_tokens:
            raise ValueError(f"Reference truths differ for {variant}/{name}.")
        reference_tokens = aligned_tokens
        columns.append(correct[[positions[identifier] for identifier in order]])
        directions = config["inference"]["decoder_directions"] or config["model"]["decoder_directions"]
        settings[variant] = {
            "profile": jobs[name]["profile"],
            "beams_per_decoder": config["model"]["n_beams"],
            "decoder_directions": directions,
            "total_beams": len(directions) * config["model"]["n_beams"],
            "training_seed": config["training"]["seed"]["random_seed"],
            "manifest_checkpoint": record["checkpoints"][jobs[name]["variant"]],
            "measurement": current_settings,
            "source_provenance": dataset,
            "evaluation_directory": jobs[name]["destination"],
            "config_sha256": jobs[name]["config_sha256"],
        }
    for identifier, tokens in zip(order, reference_tokens, strict=True):
        expected = source_tokens[identifier]
        expected += (alphabet.padding_idx,) * (len(tokens) - len(expected))
        if tokens != expected:
            raise ValueError(f"Prediction truth differs from the encoded source reference: {name}/{identifier}")
    return (
        [(name, identifier) for identifier in order],
        [backbones[i] for i in order],
        np.column_stack(columns),
        settings,
    )


def load_aligned_panel(
    selections: dict[str, InferenceSelection],
    *,
    name: str,
    datasets: list[str] | None = None,
    reference: str = "baseline",
) -> PanelData:
    """Load a paired panel with strict spectrum, truth, metric and source alignment.

    Parameters
    ----------
    selections : dict
        Variant names mapped to explicit manifests and inference profiles.
    name : str
        Human-readable panel label.
    datasets : list of str, optional
        Explicit dataset subset; otherwise require identical complete coverage.
    reference : str, default="baseline"
        Row alias used as the paired reference, independent of its checkpoint
        variant and inference profile.

    Returns
    -------
    PanelData
        Spectrum-weighted correctness and global reference backbone identities.
    """
    if reference not in selections:
        raise ValueError("A paired ablation panel requires its explicit reference.")
    variants = (reference, *(variant for variant in selections if variant != reference))
    parsed = {variant: _selection_jobs(selections[variant]) for variant in variants}
    names = sorted(parsed[reference][1]) if datasets is None else datasets
    if not names or len(set(names)) != len(names):
        raise ValueError("Panel datasets must be nonempty and unique.")
    for variant, (_record, jobs) in parsed.items():
        if (datasets is None and set(jobs) != set(names)) or not set(names).issubset(jobs):
            raise ValueError(f"Dataset coverage differs for {variant}.")
    alphabet = Alphabet()
    identities, backbones, matrices, metadata = [], [], [], {}
    for dataset in names:
        ids, groups, correct, settings = _load_dataset_pair(dataset, variants, parsed, alphabet)
        identities.extend(ids)
        backbones.extend(groups)
        matrices.append(correct)
        metadata[dataset] = settings
    return PanelData(
        name, variants, tuple(identities), np.asarray(backbones), np.concatenate(matrices), metadata, reference
    )
