"""Calibrate de novo scores against reference labels, pooled or by group.
Apply the resulting cutoffs to all predictions and optionally extend a FASTA.
"""

from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer
from alphabase.psm_reader.msfragger_reader import MSFraggerModificationTranslator
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from alphanovo.cli.dda_search import DDASearchStep, run_dda_search
from alphanovo.cli.extend_fasta import FilterOptions, extend_fasta
from alphanovo.cli.search import submit_stages
from alphanovo.constants import METAPTCM_MODIFICATIONS, MODIFICATION_ALIASES, normalize_mod_names
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.data import canonicalize_predictions
from alphanovo.utils.data_tensors import coerce_token_sequences
from alphanovo.utils.entrapment import passes_percolator_probability
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.metrics import MassRecallAtFDR


def _read_labels(reports: list[str], alphabet: Alphabet) -> pd.DataFrame:
    """Read accepted target labels without loading protein annotations.

    Retain actual scan numbers and acquisition names containing dots; reject unsupported tokens.
    """
    columns = ["Spectrum", "Peptide", "Assigned Modifications", "Probability", "Is Decoy"]
    labels = pd.concat(
        pd.read_csv(report, sep="\t", usecols=columns, keep_default_na=False, dtype={"Is Decoy": bool})
        for report in reports
    )
    accepted = labels.Probability.map(passes_percolator_probability) & ~labels["Is Decoy"]
    labels = labels[accepted].copy()

    spectrum = labels.Spectrum.str.rsplit(".", n=3)
    labels["raw_name"] = spectrum.str[0]
    labels["spec_idx"] = spectrum.str[1].astype(int)

    modification_mapping = {MODIFICATION_ALIASES.get(name, name): name for name in METAPTCM_MODIFICATIONS}
    translator = MSFraggerModificationTranslator(
        mass_mapped_mods=list(modification_mapping), mod_mass_tol=0.0001, rev_mod_mapping={}
    )
    labels["_tmp_mods"] = labels["Assigned Modifications"]
    labels = translator.translate(labels)
    labels["mods"] = labels.mods.map(lambda mods: normalize_mod_names(mods, modification_mapping))

    targets = []
    for sequence, mods, mod_sites in labels[["Peptide", "mods", "mod_sites"]].itertuples(index=False, name=None):
        target = alphabet.encode(sequence, mods, mod_sites)
        if alphabet.unk_idx in target:
            raise ValueError(f"Unsupported peptide label: {sequence}, {mods}, {mod_sites}")
        targets.append(tuple(target))
    labels["target"] = targets
    return labels[["raw_name", "spec_idx", "target"]].drop_duplicates()


def _read_predictions(acquisitions: DictConfig) -> pd.DataFrame:
    """Read each CSV once and keep its top prediction per acquisition and scan."""
    sources = pd.DataFrame.from_dict(OmegaConf.to_container(acquisitions), orient="index")
    sources = sources.reset_index(names="raw_name")
    frames = []
    for path, acquisition_sources in sources.groupby("predictions", sort=False):
        predictions = pd.read_csv(path)
        source_files = acquisition_sources[["source_file", "raw_name"]]
        predictions = predictions.merge(source_files, on="source_file", validate="many_to_one")
        frames.append(canonicalize_predictions(predictions, spectrum_columns=("raw_name", "spec_idx")))
    return pd.concat(frames, ignore_index=True)


def _calibrate(predictions: pd.DataFrame, metric: MassRecallAtFDR, groups: DictConfig) -> pd.DataFrame:
    """Match labelled spectra once, then calculate pooled and group cutoffs and counts."""
    scores = predictions.score.to_numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Prediction scores must be finite")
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
        indices = slice(None) if group == "pooled" else group_indices.get(group, [])
        group_scores = scores[indices]
        group_matches = matches[indices]
        group_labelled = labelled[indices]
        _, threshold = metric.find_recall_at_fdr(group_matches[group_labelled], group_scores[group_labelled])
        accepted = group_scores >= threshold
        accepted_labelled = accepted & group_labelled
        labelled_count = int(group_labelled.sum())
        accepted_count = int(accepted.sum())
        accepted_labelled_count = int(accepted_labelled.sum())
        status = "ok" if np.isfinite(threshold) else "no_valid_cutoff"
        if not labelled_count:
            status = "no_labels"
        rows.append(
            {
                "group": group,
                "threshold": threshold,
                "total": len(group_scores),
                "labelled": labelled_count,
                "accepted": accepted_count,
                "accepted_labelled": accepted_labelled_count,
                "accepted_unlabelled": accepted_count - accepted_labelled_count,
                "agreement": group_matches[accepted_labelled].mean() if accepted_labelled_count else np.nan,
                "status": status,
            }
        )
    return pd.DataFrame(rows).set_index("group")


def _run_pseudo_fdr(config: DictConfig) -> None:
    """Run the configured search, calibrate predictions and optionally extend the FASTA."""
    output = Path(config.paths.output_dir)
    configure_logging(output / "pseudo_fdr.log")
    members = [name for acquisitions in config.groups.values() for name in acquisitions]
    if config.groups and (len(members) != len(set(members)) or set(members) != set(config.acquisitions)):
        raise ValueError("Groups must partition the configured acquisitions exactly once")
    if "pooled" in config.groups or config.filtering not in ("pooled", "group"):
        raise ValueError("Reserve 'pooled' for the combined calculation; filtering must be 'pooled' or 'group'")
    if config.filtering == "group" and not config.groups:
        raise ValueError("Group filtering requires configured groups")
    alphabet = Alphabet()
    metric = MassRecallAtFDR(alphabet, fdr=config.fdr)
    if config.search is not None:
        scratch_root = config.search.paths.scratch_root
        if scratch_root is not None:
            scratch_root = Path(scratch_root)
        run_dda_search(config.search, scratch_root=scratch_root)
    predictions = _read_predictions(config.acquisitions)
    labels = _read_labels(config.psm_reports, alphabet)
    predictions = predictions.merge(labels, on=["raw_name", "spec_idx"], how="left", validate="one_to_one")
    group_names = {name: group for group, acquisitions in config.groups.items() for name in acquisitions}
    predictions["group"] = predictions.raw_name.map(group_names)
    summary = _calibrate(predictions, metric, config.groups)
    thresholds = summary.threshold["pooled"]
    if config.filtering == "group":
        thresholds = predictions.group.map(summary.threshold)
    accepted = predictions[predictions.score >= thresholds].drop(columns="target")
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
    if configuration.search is None:
        _run_pseudo_fdr(configuration)
    else:
        configuration.search = OmegaConf.to_container(OmegaConf.load(configuration.search), resolve=True)
        configuration.workflow = configuration.search.workflow
        submit_stages(
            configuration,
            (DDASearchStep.SEARCH,),
            {"search": (_run_pseudo_fdr, ())},
            "pseudo_fdr_jobs.json",
        )


if __name__ == "__main__":
    typer.run(main)
