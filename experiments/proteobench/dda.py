"""Preserve ProteoBench spectrum identity and evaluate with its pinned official code."""

import ast
import csv
import gzip
import hashlib
import importlib
import json
import re
import subprocess
import sys
from array import array
from importlib.metadata import version
from itertools import islice
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
import typer
from alphabase.constants.modification import MOD_DF
from loguru import logger
from pyteomics import mgf

from alphanovo.constants import MODIFICATION_ALIASES
from alphanovo.tokenizers.tokenizers import Alphabet
from alphanovo.utils.converters.base_converter import BaseSpectrumConverter

PROTEOBENCH_COMMIT = "cdbbe5506b1a23206a043ea36d88de08963233fd"
SCAN_PATTERN = re.compile(r"(?:^|\s)scan=(\d+)(?=$|\s)")
app = typer.Typer(no_args_is_help=True)


def file_sha256(path: Path) -> str:
    """Hash an artifact without loading it into memory.

    Parameters
    ----------
    path : Path
        Input artifact.

    Returns
    -------
    str
        SHA-256 hexadecimal digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def spectrum_scan(params: dict) -> int:
    """Extract the official scan identifier and require agreement with SCANS.

    Parameters
    ----------
    params : dict
        Pyteomics MGF parameters.

    Returns
    -------
    int
        Official globally unique scan identifier, including zero.
    """
    matches = SCAN_PATTERN.findall(params["title"])
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one scan identifier: {params['title']!r}")
    scan = int(matches[0])
    if int(params["scans"]) != scan:
        raise ValueError(f"TITLE/SCANS disagreement for {params['title']!r}")
    assert scan >= 0
    return scan


def _precursor(spectrum: dict, scan: int, start: int, stop: int) -> dict:
    params = spectrum["params"]
    charge = list(params["charge"])
    if len(charge) != 1 or int(charge[0]) <= 0:
        raise ValueError(f"Expected one positive precursor charge for scan {scan}")
    # Labels are scored separately: tokenizer and length filters must never remove a spectrum.
    return {
        "spec_idx": scan,
        "charge": int(charge[0]),
        "precursor_mz": float(params["pepmass"][0]),
        "rt": float(params["rtinseconds"]),
        "sequence": "",
        "mods": "",
        "mod_sites": "",
        "nAA": 0,
        "flat_frag_start_idx": start,
        "flat_frag_stop_idx": stop,
    }


def _save_shard(rows: list[dict], buffers: tuple[array, array], output: Path, species: str, index: int) -> dict:
    name = f"{species}_{index:04d}.hdf"
    path = output / name
    if path.exists():
        raise FileExistsError(path)
    BaseSpectrumConverter.save_results(rows, *buffers, output, name)
    return {"path": str(path), "species": species, "spectra": len(rows), "sha256": file_sha256(path)}


def prepare_dataset(mgf_path: Path, ground_truth: Path, output: Path, shard_size: int) -> dict:
    """Convert every official spectrum into deterministic bounded HDF shards.

    Parameters
    ----------
    mgf_path : Path
        Official MGF, optionally gzip compressed.
    ground_truth : Path
        Independent official ground-truth CSV.
    output : Path
        Empty output directory.
    shard_size : int
        Maximum spectra in one HDF shard.

    Returns
    -------
    dict
        Input digests, shard inventory with absolute paths, and retained spectrum count.
    """
    if shard_size < 2:
        raise ValueError("Use at least two spectra per shard to preserve legitimate scan zero")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Preparation output must be empty: {output}")
    gt = pd.read_csv(ground_truth, usecols=["spectrum_id", "collection", "peptidoform"])
    if gt["spectrum_id"].duplicated().any():
        raise ValueError("Ground truth contains duplicate spectrum identifiers")
    species_by_scan = gt.set_index("spectrum_id")["collection"].to_dict()
    seen: set[int] = set()
    rows, mz, intensity = [], array("d"), array("d")
    inventory, species, shard_index = [], "", 0
    opener = gzip.open if mgf_path.suffix == ".gz" else open
    with opener(mgf_path, "rt") as source, (output / "spectrum_identity.csv").open("w") as sidecar:
        writer = csv.writer(sidecar)
        writer.writerow(["source_position", "spectrum_id", "title", "species", "source_sequence"])
        for position, spectrum in enumerate(mgf.read(source, use_index=False)):
            scan = spectrum_scan(spectrum["params"])
            if scan in seen or scan not in species_by_scan:
                raise ValueError(f"Duplicate or unlabelled source scan: {scan}")
            next_species = species_by_scan[scan]
            if rows and (len(rows) == shard_size or species != next_species):
                inventory.append(_save_shard(rows, (mz, intensity), output, species, shard_index))
                rows, mz, intensity = [], array("d"), array("d")
                shard_index += 1
            species = next_species
            peaks, values = spectrum["m/z array"], spectrum["intensity array"]
            if len(peaks) != len(values) or not len(peaks):
                raise ValueError(f"Missing or mismatched peaks for scan {scan}")
            start, stop = BaseSpectrumConverter.create_fragment_data(peaks, values, mz, intensity)
            rows.append(_precursor(spectrum, scan, start, stop))
            writer.writerow([position, scan, spectrum["params"]["title"], species, spectrum["params"]["seq"]])
            seen.add(scan)
    if rows:
        inventory.append(_save_shard(rows, (mz, intensity), output, species, shard_index))
    if seen != set(species_by_scan):
        raise ValueError(f"Missing {len(set(species_by_scan) - seen)} official ground-truth spectra")
    result = {
        "mgf_sha256": file_sha256(mgf_path),
        "ground_truth_sha256": file_sha256(ground_truth),
        "spectra": len(seen),
        "shard_size": shard_size,
        "shards": inventory,
    }
    (output / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def tokens_to_proforma(tokens: list[str]) -> str:
    """Translate AlphaNovo tokens without dropping their modified residues.

    Parameters
    ----------
    tokens : list of str
        Canonical decoded tokens with special tokens removed.

    Returns
    -------
    str
        ProForma peptidoform without precursor charge.
    """
    prefix, residues, suffix = [], [], []
    for token in tokens:
        if not token.startswith("["):
            if not re.fullmatch("[A-Z]", token):
                raise ValueError(f"Unsupported decoded token {token!r}")
            residues.append(token)
            continue
        modification = MODIFICATION_ALIASES.get(token[1:-1], token[1:-1])
        accession = int(MOD_DF.loc[modification, "unimod_id"])
        # Custom vocabulary modifications have no UniMod accession; preserve their recorded mass.
        tag = f"[UNIMOD:{accession}]" if accession > 0 else f"[{float(MOD_DF.loc[modification, 'mass']):+.12f}]"
        location = modification.split("@", 1)[1].split("^", 1)[0]
        if location in {"Any_N-term", "Protein_N-term"}:
            if residues:
                raise ValueError("N-terminal token occurs after an amino acid")
            prefix.append(tag)
        elif location in {"Any_C-term", "Protein_C-term"}:
            suffix.append(tag)
        elif re.fullmatch("[A-Z]", location):
            residues.append(location + tag)
        else:
            raise ValueError(f"Unsupported modification location {modification}")
    return ("".join(prefix) + "-" if prefix else "") + "".join(residues) + ("-" + "".join(suffix) if suffix else "")


def adapt_predictions(predictions: pd.DataFrame, token_map: dict[int, str]) -> pd.DataFrame:
    """Retain beam zero and align native confidence values with ProForma tokens.

    Parameters
    ----------
    predictions : pd.DataFrame
        AlphaNovo prediction CSV contents.
    token_map : dict of int to str
        Actual inference Alphabet mapping recorded with the checkpoint.

    Returns
    -------
    pd.DataFrame
        Official Custom-format predictions, with scalar scores unchanged.
        Positional scores retain residue and N-terminal annotation confidences;
        standalone C-terminal annotations remain in ProForma but have no score
        because the native AA tokenizer omits those annotations.
    """
    selected = predictions.loc[predictions["beam_rank"] == 0].copy()
    if selected["spec_idx"].duplicated().any():
        raise ValueError("Multiple beam-zero predictions for a spectrum")
    output = []
    for row in selected.itertuples(index=False):
        ids = (
            ast.literal_eval(row.peptide_prediction)
            if isinstance(row.peptide_prediction, str)
            else row.peptide_prediction
        )
        scores = ast.literal_eval(row.aa_scores) if isinstance(row.aa_scores, str) else row.aa_scores
        if len(ids) != len(scores):
            raise ValueError(f"Token/score length mismatch for scan {row.spec_idx}")
        mapped_pairs = [(token_map[int(index)], float(score)) for index, score in zip(ids, scores, strict=True)]
        eos_positions = [index for index, (symbol, _) in enumerate(mapped_pairs) if symbol == "<eos>"]
        if eos_positions:
            mapped_pairs = mapped_pairs[: eos_positions[0]]
        display = "".join(token for token, _ in mapped_pairs if token not in {"<cls>", "<pad>"})
        decoded = row.peptide_prediction_detokenized
        if pd.isna(decoded):
            decoded = ""
        if display != decoded:
            raise ValueError(f"Token map disagrees with inference decode for scan {row.spec_idx}")
        pairs = [(token, score) for token, score in mapped_pairs if token not in Alphabet.SPECIAL_TOKENS]
        tokens = [token for token, _ in pairs]
        native_scores = [score for token, score in pairs if not token.endswith(("@Any_C-term]", "@Protein_C-term]"))]
        output.append(
            {
                "spectrum_id": f"scan={int(row.spec_idx)}",
                "sequence": tokens_to_proforma(tokens),
                "score": float(row.score),
                "aa_scores": native_scores,
            }
        )
    return pd.DataFrame(output)


def _official_modules(source: Path, commit: str) -> tuple:
    actual = subprocess.check_output(  # noqa: S603
        ["git", "-C", str(source), "rev-parse", "HEAD"],  # noqa: S607
        text=True,
    ).strip()
    if actual != commit:
        raise ValueError(f"ProteoBench source mismatch: expected {commit}, found {actual}")
    sys.path.insert(0, str(source.resolve()))
    names = [
        "proteobench.io.parsing.parse_settings",
        "proteobench.score.denovoscores",
        "proteobench.datapoint.denovo_datapoint",
    ]
    modules = tuple(importlib.import_module(name) for name in names)
    for module in modules:
        if not Path(module.__file__).resolve().is_relative_to(source.resolve()):
            raise ValueError(f"Imported ProteoBench outside the pinned source: {module.__file__}")
    return modules


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def score_official(custom_csv: Path, inputs: Path, source: Path, output: Path, commit: str) -> dict:
    """Run the official full-denominator parser, match logic, and metric aggregation.

    Parameters
    ----------
    custom_csv : Path
        Adapted predictions.
    inputs : Path
        Official ground truth and species peptide sets.
    source : Path
        Pinned official ProteoBench git checkout.
    output : Path
        Output directory for metrics and intermediate table.
    commit : str
        Required ProteoBench commit.

    Returns
    -------
    dict
        All official mass/exact variants and species metrics.
    """
    parsing, scoring, datapoints = _official_modules(source, commit)
    parsing.GROUND_TRUTH_DIR_SERVER = str(inputs.resolve())
    scoring.PEPTIDE_SETS_DIR_SERVER = str(inputs.resolve())
    settings = source / "proteobench/io/parsing/io_parse_settings/denovo/DDA/HCD"
    parser = parsing.ParseSettingsBuilder(str(settings), "denovo_DDA_HCD").build_parser("Custom")
    predictions = pd.read_csv(custom_csv, keep_default_na=False)
    if predictions["spectrum_id"].duplicated().any():
        raise ValueError("Duplicate official prediction identifiers")
    standard = parser.convert_to_standard_format(predictions)
    intermediate = scoring.DenovoScores().generate_intermediate(standard)
    aggregator = datapoints.DenovoDatapoint()
    metrics = {"official_commit": commit, "spectra": len(intermediate), "prediction_sha256": file_sha256(custom_csv)}
    metrics["environment"] = {
        "python": sys.version,
        "packages": {
            name: version(name) for name in ("proteobench", "numpy", "pandas", "scipy", "pyteomics", "psm-utils")
        },
    }
    for level in ("peptide", "aa"):
        metrics[level] = {"mass": aggregator.get_metrics(intermediate, level=level, evaluation="mass")}
        for suffix, flags in scoring.AMBIGUITY_COMBOS.items():
            metrics[level]["exact" + suffix] = aggregator.get_metrics(
                intermediate, level=level, evaluation="exact", **flags
            )
    metrics["species"] = {
        name: {"spectra": len(group), "mass": aggregator.get_metrics(group, "peptide", "mass")}
        for name, group in intermediate.groupby("collection", sort=True)
    }
    metrics["in_depth"] = aggregator.get_indepth_metrics(intermediate)
    output.mkdir(parents=True, exist_ok=True)
    intermediate.to_pickle(output / "official_intermediate.pkl.gz", compression="gzip")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, default=_json_value) + "\n")
    return metrics


def _logging(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stdout)
    logger.add(output / "dda.log")


@app.command()
def prepare(
    mgf_path: Annotated[Path, typer.Option(exists=True)],
    ground_truth: Annotated[Path, typer.Option(exists=True)],
    output: Path = Path("outputs/proteobench/prepared/dda"),
    shard_size: int = 20_000,
) -> None:
    """Prepare every official MGF spectrum, preserving scan identity and raw peaks."""
    _logging(output.parent)
    manifest = prepare_dataset(mgf_path, ground_truth, output, shard_size)
    logger.info("Prepared {} spectra in {} shards", manifest["spectra"], len(manifest["shards"]))


@app.command()
def pilot(
    mgf_path: Annotated[Path, typer.Option(exists=True)],
    ground_truth: Annotated[Path, typer.Option(exists=True)],
    output: Path = Path("outputs/proteobench/pilot/dda"),
    spectra: int = 1024,
) -> None:
    """Prepare a bounded prefix exclusively for inference and adapter smoke testing."""
    if spectra < 2:
        raise ValueError("Pilot requires at least two spectra")
    _logging(output.parent)
    pilot_inputs = output.parent / "dda_inputs"
    pilot_inputs.mkdir(parents=True, exist_ok=False)
    pilot_mgf = pilot_inputs / "pilot.mgf"
    scans = []
    opener = gzip.open if mgf_path.suffix == ".gz" else open
    with opener(mgf_path, "rt") as handle, pilot_mgf.open("w") as destination:
        for spectrum in islice(mgf.read(handle, use_index=False), spectra):
            scans.append(spectrum_scan(spectrum["params"]))
            mgf.write([spectrum], output=destination, write_charges=False)
    if len(scans) != spectra:
        raise ValueError(f"Requested {spectra} pilot spectra, found {len(scans)}")
    gt = pd.read_csv(ground_truth)
    pilot_gt = pilot_inputs / "ground_truth.csv.gz"
    gt.loc[gt["spectrum_id"].isin(scans)].to_csv(pilot_gt, index=False)
    prepare_dataset(pilot_mgf, pilot_gt, output, spectra)
    logger.info("Prepared {} pilot spectra; this prefix is not a benchmark result", spectra)


@app.command()
def adapt(
    predictions: Annotated[list[Path], typer.Option(exists=True)],
    token_map: Annotated[Path, typer.Option(exists=True)],
    output: Path = Path("outputs/proteobench/predictions/dda_custom.csv"),
) -> None:
    """Convert beam-zero predictions into the official Custom CSV format."""
    _logging(output.parent)
    mapping = {int(key): value for key, value in json.loads(token_map.read_text()).items()}
    frame = pd.concat([pd.read_csv(path) for path in predictions], ignore_index=True)
    adapt_predictions(frame, mapping).to_csv(output, index=False)


@app.command()
def score(
    custom_csv: Annotated[Path, typer.Option(exists=True)],
    inputs: Annotated[Path, typer.Option(exists=True)],
    source: Annotated[Path, typer.Option(exists=True)],
    output: Path = Path("outputs/proteobench/results/dda"),
    commit: str = PROTEOBENCH_COMMIT,
) -> None:
    """Calculate official metrics with the complete fixed ground-truth denominator."""
    _logging(output)
    metrics = score_official(custom_csv, inputs, source, output, commit)
    logger.info("Official peptide mass metrics: {}", metrics["peptide"]["mass"])


if __name__ == "__main__":
    app()
