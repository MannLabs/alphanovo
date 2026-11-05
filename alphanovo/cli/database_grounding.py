"""Calibrate de novo scores against reference-search labels and filter predictions.

Read each prediction file once and match its labelled spectra once. Pooled and
group cutoffs use row indices into the score and match arrays.
Apply the selected cutoffs to both labelled and unlabelled spectra.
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
from alphanovo.cli.search import submit_stages
from alphanovo.constants import METAPTCM_MODIFICATIONS, MODIFICATION_ALIASES, normalize_mod_names
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.data import canonicalize_predictions
from alphanovo.utils.data_tensors import coerce_token_sequences
from alphanovo.utils.entrapment import iter_accepted_psms
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.metrics import MassRecallAtFDR


def _read_labels(reports: list[str], alphabet: Alphabet) -> pd.DataFrame:
    """Convert accepted DDA matches into modified peptide labels.

    Keep the actual scan number from Spectrum, including acquisition names
    containing dots. Encode supported modifications without substituting
    unknown tokens, and collapse identical labels before the spectrum join.
    """
    rows = []
    for match, _ in iter_accepted_psms(reports):
        rows.append((match["Spectrum"], match["Peptide"], match["Assigned Modifications"]))
    labels = pd.DataFrame(rows, columns=["Spectrum", "Peptide", "Assigned Modifications"])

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
    sources = sources.rename_axis("raw_name").reset_index()
    frames = []
    for path, acquisition_sources in sources.groupby("predictions", sort=False):
        predictions = pd.read_csv(path).merge(
            acquisition_sources[["source_file", "raw_name"]], on="source_file", validate="many_to_one"
        )
        if predictions.empty:
            frames.append(canonicalize_predictions(predictions))
        frames.extend(canonicalize_predictions(frame) for _, frame in predictions.groupby("raw_name", sort=False))
    return pd.concat(frames, ignore_index=True)


def _calibrate(predictions: pd.DataFrame, metric: MassRecallAtFDR, groups: DictConfig) -> pd.DataFrame:
    """Match labelled spectra once, then calculate pooled and group cutoffs and counts."""
    scores = predictions.score.to_numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Prediction scores must be finite")
    labelled_predictions = predictions.dropna(subset="target")
    matches = np.full(len(predictions), np.nan)
    if not labelled_predictions.empty:
        matches[labelled_predictions.index] = metric.get_peptide_matches(
            coerce_token_sequences(labelled_predictions.target),
            coerce_token_sequences(labelled_predictions.peptide_prediction),
        )
    group_indices = predictions.groupby("group", sort=False).indices
    rows = []
    for group in ["pooled", *groups]:
        indices = np.arange(len(predictions)) if group == "pooled" else group_indices.get(group, [])
        group_scores, group_matches = scores[indices], matches[indices]
        labelled = np.isfinite(group_matches)
        recall, threshold = metric.find_recall_at_fdr(group_matches[labelled], group_scores[labelled], metric.fdr)
        accepted = group_scores >= threshold
        labelled_count = int(labelled.sum())
        accepted_count = int(accepted.sum())
        accepted_labelled = int((accepted & labelled).sum())
        status = "ok" if np.isfinite(threshold) else "no_valid_cutoff"
        if not labelled_count:
            status = "no_labels"
        rows.append(
            {
                "group": group,
                "threshold": threshold,
                "total": len(indices),
                "labelled": labelled_count,
                "accepted": accepted_count,
                "accepted_labelled": accepted_labelled,
                "accepted_unlabelled": accepted_count - accepted_labelled,
                "agreement": recall * labelled_count / accepted_labelled if accepted_labelled else np.nan,
                "status": status,
            }
        )
    return pd.DataFrame(rows).set_index("group")


def _filter(config: DictConfig) -> None:
    """Join reference labels, calibrate scores and write the accepted predictions and summary."""
    output = Path(config.paths.output_dir)
    configure_logging(output / "database_grounding.log")
    members = [name for acquisitions in config.groups.values() for name in acquisitions]
    if config.groups and (len(members) != len(set(members)) or set(members) != set(config.acquisitions)):
        raise ValueError("Groups must partition the configured acquisitions exactly once")
    if "pooled" in config.groups or config.filtering not in ("pooled", "group"):
        raise ValueError("Reserve 'pooled' for the combined calculation; filtering must be 'pooled' or 'group'")
    if config.filtering == "group" and not config.groups:
        raise ValueError("Group filtering requires configured groups")
    alphabet = Alphabet()
    predictions = _read_predictions(config.acquisitions)
    labels = _read_labels(config.psm_reports, alphabet)
    predictions = predictions.merge(labels, on=["raw_name", "spec_idx"], how="left", validate="one_to_one")
    group_names = {name: group for group, acquisitions in config.groups.items() for name in acquisitions}
    predictions["group"] = predictions.raw_name.map(group_names)
    summary = _calibrate(predictions, MassRecallAtFDR(alphabet, fdr=config.fdr), config.groups)
    thresholds = summary.threshold["pooled"]
    if config.filtering == "group":
        thresholds = predictions.group.map(summary.threshold)
    accepted = predictions[predictions.score >= thresholds].drop(columns="target")
    accepted.to_csv(output / "accepted_predictions.csv", index=False)
    summary.to_csv(output / "thresholds.csv")
    OmegaConf.save(config, output / "database_grounding.yaml", resolve=True)
    logger.info("{}\nAccepted {} predictions using {} thresholds", summary.to_string(), len(accepted), config.filtering)


def _search_and_filter(config: DictConfig) -> None:
    """Run the configured reference DDA search before calibrating its prediction scores."""
    scratch = config.search.paths.scratch_root
    run_dda_search(config.search, scratch_root=Path(scratch) if scratch is not None else None)
    _filter(config)


def main(config: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    """Filter existing predictions, optionally submitting a reference DDA search first.

    Parameters
    ----------
    config : pathlib.Path
        YAML specifying acquisitions, PSM reports, groups and output directory.
    """
    configuration = OmegaConf.merge(
        {"fdr": 0.05, "filtering": "pooled", "groups": {}, "search": None}, OmegaConf.load(config)
    )
    if configuration.search is None:
        _filter(configuration)
    else:
        configuration.search = OmegaConf.to_container(OmegaConf.load(configuration.search), resolve=True)
        configuration.workflow = configuration.search.workflow
        submit_stages(
            configuration, (DDASearchStep.SEARCH,), {"search": (_search_and_filter, ())}, "database_grounding_jobs.json"
        )


if __name__ == "__main__":
    typer.run(main)
