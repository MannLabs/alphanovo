"""Calibrate de novo scores against reference labels, pooled or by group.
Apply the resulting cutoffs to all predictions and optionally extend a FASTA.
"""

from collections.abc import Iterable
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer
from alphabase.psm_reader.msfragger_reader import MSFraggerModificationTranslator
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from alphanovo.cli.dda_search import DDASearchStep, find_psm_reports, run_dda_search
from alphanovo.cli.extend_fasta import FilterOptions, extend_fasta
from alphanovo.cli.search import submit_stages
from alphanovo.constants import METAPTCM_MODIFICATIONS, MODIFICATION_ALIASES, normalize_mod_names
from alphanovo.constants.search import APPENDED_PREFIX
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.data import (
    PREDICTION_COLUMN_BAGS,
    PREDICTION_COLUMN_PEPTIDE_MODIFIED,
    PREDICTION_COLUMN_PEPTIDE_UNMODIFIED,
    PREDICTION_COLUMN_SCORE,
    canonicalize_predictions,
)
from alphanovo.utils.data_tensors import coerce_token_sequences
from alphanovo.utils.entrapment import iter_accepted_psms
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.metrics import MassRecallAtFDR

PRECURSOR_MZ_TOLERANCE = 0.01
PREDICTION_COLUMNS = [
    "source_file",
    "spec_idx",
    PREDICTION_COLUMN_SCORE,
    "beam_rank",
    "prec_mz",
    "peptide_prediction",
    PREDICTION_COLUMN_PEPTIDE_MODIFIED,
    PREDICTION_COLUMN_PEPTIDE_UNMODIFIED,
    PREDICTION_COLUMN_BAGS,
]


def _translate_modifications(assigned: pd.Series) -> pd.DataFrame:
    """Translate each distinct MSFragger modification string once into AlphaBase names and sites."""
    modification_mapping = {MODIFICATION_ALIASES.get(name, name): name for name in METAPTCM_MODIFICATIONS}
    translator = MSFraggerModificationTranslator(
        mass_mapped_mods=list(modification_mapping), mod_mass_tol=0.0001, rev_mod_mapping={}
    )
    modifications = translator.translate(pd.DataFrame({"_tmp_mods": assigned.unique()}))
    for assignment, mod_sites in modifications[["_tmp_mods", "mod_sites"]].itertuples(index=False, name=None):
        sites = mod_sites.split(";") if mod_sites else []
        if len(sites) != len(set(sites)):
            raise ValueError(f"Several modifications on one residue are not supported: {assignment}")
    modifications["mods"] = modifications.mods.map(lambda mods: normalize_mod_names(mods, modification_mapping))
    return modifications.rename(columns={"_tmp_mods": "Assigned Modifications"})


def _read_labels(reports: Iterable[str | Path], alphabet: Alphabet) -> pd.DataFrame:
    """Read accepted reference labels with the shared PSM acceptance rule.

    Retain actual scan numbers and acquisition names containing dots. Reject labels on appended
    entries, unsupported tokens and conflicting labels for one scan.
    """
    columns = ["Spectrum", "Peptide", "Assigned Modifications", "Observed M/Z"]
    rows = []
    for match, targets in iter_accepted_psms(reports, columns):
        appended = [protein for protein in targets if protein.startswith(APPENDED_PREFIX)]
        if appended:
            raise ValueError(
                f"Labels must come from a reference-only search: {match['Spectrum']} maps to {appended[0]}"
            )
        rows.append([match[column] for column in columns])
    labels = pd.DataFrame(rows, columns=columns)
    labels = labels.merge(_translate_modifications(labels["Assigned Modifications"]), on="Assigned Modifications")

    peptidoform_columns = ["Peptide", "mods", "mod_sites"]
    encoded = {}
    for peptidoform in labels[peptidoform_columns].drop_duplicates().itertuples(index=False, name=None):
        target = alphabet.encode(*peptidoform)
        if alphabet.unk_idx in target:
            raise ValueError(f"Unsupported peptide label: {peptidoform}")
        encoded[peptidoform] = tuple(target)
    labels["target"] = [encoded[key] for key in labels[peptidoform_columns].itertuples(index=False, name=None)]

    spectrum = labels.Spectrum.str.rsplit(".", n=3)
    labels["raw_name"] = spectrum.str[0]
    labels["spec_idx"] = spectrum.str[1].astype(int)
    labels["observed_mz"] = labels["Observed M/Z"].astype(float)
    labels = labels[["raw_name", "spec_idx", "target", "observed_mz"]].drop_duplicates(
        ["raw_name", "spec_idx", "target"]
    )
    conflicts = labels[labels.duplicated(["raw_name", "spec_idx"], keep=False)]
    if len(conflicts):
        scans = sorted(set(zip(conflicts.raw_name, conflicts.spec_idx, strict=True)))
        raise ValueError(f"Conflicting labels for {len(scans)} scans, for example {scans[:5]}")
    return labels


def _read_predictions(acquisitions: DictConfig) -> pd.DataFrame:
    """Read each CSV once and keep its top prediction per acquisition and scan."""
    sources = pd.DataFrame.from_dict(OmegaConf.to_container(acquisitions), orient="index")
    sources = sources.reset_index(names="raw_name")
    frames = []
    for path, acquisition_sources in sources.groupby("predictions", sort=False):
        predictions = pd.read_csv(path, usecols=PREDICTION_COLUMNS, engine="pyarrow")
        source_files = acquisition_sources[["source_file", "raw_name"]]
        predictions = predictions.merge(source_files, on="source_file", validate="many_to_one")
        frames.append(canonicalize_predictions(predictions, spectrum_columns=("raw_name", "spec_idx")))
    return pd.concat(frames, ignore_index=True)


def _join_labels(predictions: pd.DataFrame, labels: pd.DataFrame, acquisitions: Iterable[str]) -> pd.DataFrame:
    """Attach labels to predictions and require every acquisition to be present with matching precursors."""
    for name, found in (("predictions", predictions.raw_name), ("accepted labels", labels.raw_name)):
        missing = sorted(set(acquisitions) - set(found))
        if missing:
            raise ValueError(f"No {name} for configured acquisitions: {missing}")
    predictions = predictions.merge(labels, on=["raw_name", "spec_idx"], how="left")
    offset = (predictions.prec_mz - predictions.observed_mz).abs() > PRECURSOR_MZ_TOLERANCE
    if offset.any():
        first = predictions[offset].iloc[0]
        raise ValueError(
            f"{int(offset.sum())} labelled scans differ from their prediction precursor by more than "
            f"{PRECURSOR_MZ_TOLERANCE} m/z, for example {first.raw_name} scan {first.spec_idx}"
        )
    return predictions.drop(columns="observed_mz")


def _calibrate(
    predictions: pd.DataFrame, metric: MassRecallAtFDR, groups: DictConfig
) -> tuple[pd.DataFrame, np.ndarray]:
    """Match labelled spectra once, then calculate pooled and group cutoffs and counts."""
    scores = predictions.score.to_numpy()
    labelled = predictions.target.notna().to_numpy()
    matches = np.zeros(len(predictions), dtype=bool)
    if labelled.any():
        matches[labelled] = metric.get_peptide_matches(
            coerce_token_sequences(predictions.target[labelled]),
            coerce_token_sequences(predictions.peptide_prediction[labelled]),
        )
    group_indices = predictions.groupby("group", sort=False).indices
    rows = []
    for group in ["pooled", *groups]:
        indices = slice(None) if group == "pooled" else group_indices[group]
        group_scores = scores[indices]
        group_matches = matches[indices]
        group_labelled = labelled[indices]
        _, threshold = metric.find_recall_at_fdr(group_matches[group_labelled], group_scores[group_labelled])
        accepted_labelled = (group_scores >= threshold) & group_labelled
        rows.append(
            {
                "group": group,
                "threshold": threshold,
                "total": len(group_scores),
                "labelled": int(group_labelled.sum()),
                "accepted": int(((group_scores >= threshold) & ~(group_labelled & ~group_matches)).sum()),
                "accepted_labelled": int(accepted_labelled.sum()),
                "agreement": group_matches[accepted_labelled].mean() if accepted_labelled.any() else np.nan,
            }
        )
    return pd.DataFrame(rows).set_index("group"), matches


def _validate_config(config: DictConfig) -> None:
    """Reject inconsistent settings before any search is submitted."""
    members = [name for acquisitions in config.groups.values() for name in acquisitions]
    if config.groups and (len(members) != len(set(members)) or set(members) != set(config.acquisitions)):
        raise ValueError("Groups must partition the configured acquisitions exactly once")
    if "pooled" in config.groups:
        raise ValueError("Group name 'pooled' is reserved for the combined calculation")
    if config.filtering not in ("pooled", "group"):
        raise ValueError("filtering must be 'pooled' or 'group'")
    if config.filtering == "group" and not config.groups:
        raise ValueError("Group filtering requires configured groups")
    if config.search is not None:
        if "psm_reports" in config:
            raise ValueError("Reports come from the configured search; remove psm_reports")
        if Path(config.search.paths.output_dir).resolve() == Path(config.paths.output_dir).resolve():
            raise ValueError("The search and pseudo-FDR output directories must differ")


def _label_reports(config: DictConfig) -> Iterable[str | Path]:
    """Return the configured reports, or run the configured search and return its reports."""
    if config.search is None:
        return config.psm_reports
    scratch_root = config.search.paths.scratch_root
    run_dda_search(config.search, scratch_root=None if scratch_root is None else Path(scratch_root))
    return find_psm_reports(Path(config.search.paths.output_dir))


def _run_pseudo_fdr(config: DictConfig) -> None:
    """Run the configured search, calibrate predictions and optionally extend the FASTA."""
    output = Path(config.paths.output_dir)
    configure_logging(output / "pseudo_fdr.log")
    alphabet = Alphabet()
    metric = MassRecallAtFDR(alphabet, fdr=config.fdr)
    predictions = _read_predictions(config.acquisitions)
    labels = _read_labels(_label_reports(config), alphabet)
    predictions = _join_labels(predictions, labels, config.acquisitions)
    group_names = {name: group for group, acquisitions in config.groups.items() for name in acquisitions}
    predictions["group"] = predictions.raw_name.map(group_names)
    summary, matches = _calibrate(predictions, metric, config.groups)
    thresholds = (
        predictions.group.map(summary.threshold) if config.filtering == "group" else summary.threshold["pooled"]
    )
    contradicted = predictions.target.notna().to_numpy() & ~matches
    accepted = predictions[(predictions.score >= thresholds) & ~contradicted].drop(columns="target")
    accepted.to_csv(output / "accepted_predictions.csv", index=False)
    summary.to_csv(output / "thresholds.csv")
    OmegaConf.save(config, output / "pseudo_fdr.yaml", resolve=True)
    logger.info("{}\nAccepted {} predictions using {} thresholds", summary.to_string(), len(accepted), config.filtering)
    if "extend_fasta" in config:
        extension = config.extend_fasta
        result = extend_fasta(
            [str(output / "accepted_predictions.csv")],
            [Path(path) for path in extension.reference_fastas],
            output / "extended.fasta",
            FilterOptions(score_min=float("-inf"), **extension.options),
            workers=extension.workers,
        )
        logger.info("Appended {} peptides to {}", result.stats.appended, output / "extended.fasta")


def main(config: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    """Run pseudo-FDR filtering and optional FASTA extension.

    Parameters
    ----------
    config : pathlib.Path
        YAML specifying acquisitions, PSM reports, groups and output directory.
    """
    defaults = {"fdr": 0.05, "filtering": "pooled", "groups": {}, "search": None}
    configuration = OmegaConf.merge(defaults, OmegaConf.load(config))
    if configuration.search is not None:
        configuration.search = OmegaConf.to_container(OmegaConf.load(configuration.search), resolve=True)
    _validate_config(configuration)
    if configuration.search is None:
        _run_pseudo_fdr(configuration)
    else:
        configuration.workflow = configuration.search.workflow
        submit_stages(
            configuration,
            (DDASearchStep.SEARCH,),
            {"search": (_run_pseudo_fdr, ())},
            "pseudo_fdr_jobs.json",
        )


if __name__ == "__main__":
    typer.run(main)
