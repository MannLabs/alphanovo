"""Calibrate de novo scores against reference-search labels and filter predictions."""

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
from alphanovo.utils.entrapment import passes_percolator_probability, target_proteins
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.metrics import MassRecallAtFDR


def _read_labels(reports: list[str], alphabet: Alphabet) -> pd.DataFrame:
    labels = pd.concat([pd.read_csv(path, sep="\t", keep_default_na=False) for path in reports], ignore_index=True)
    targets = labels.apply(target_proteins, axis=1, result_type="reduce").map(bool)
    labels = labels.loc[targets & labels.Probability.map(passes_percolator_probability)].copy()
    spectrum = labels.Spectrum.str.rsplit(".", n=3)
    labels["raw_name"] = spectrum.str[0]
    labels["spec_idx"] = spectrum.str[1].astype(int)
    modifications = {MODIFICATION_ALIASES.get(name, name): name for name in METAPTCM_MODIFICATIONS}
    translator = MSFraggerModificationTranslator(list(modifications), 0.0001, {})
    labels = translator.translate(labels.assign(_tmp_mods=labels["Assigned Modifications"]))
    labels["mods"] = labels.mods.map(lambda mods: normalize_mod_names(mods, modifications))
    labels["target"] = [
        tuple(alphabet.tok_to_idx[token] for token in alphabet.tokenize(sequence, mods, sites))
        for sequence, mods, sites in zip(labels.Peptide, labels.mods, labels.mod_sites, strict=True)
    ]
    return labels[["raw_name", "spec_idx", "target"]].drop_duplicates()


def _filter(config: DictConfig) -> None:
    output = Path(config.paths.output_dir)
    configure_logging(output / "database_grounding.log")
    members = [name for acquisitions in config.groups.values() for name in acquisitions]
    if config.groups and (len(members) != len(set(members)) or set(members) != set(config.acquisitions)):
        raise ValueError("Groups must partition the configured acquisitions exactly once")
    if "pooled" in config.groups or config.filtering not in ("pooled", "group"):
        raise ValueError("Reserve 'pooled' for the combined calculation; filtering must be 'pooled' or 'group'")
    if config.filtering == "group" and not config.groups:
        raise ValueError("Group filtering requires configured groups")
    frames = []
    for raw_name, acquisition in config.acquisitions.items():
        predictions = pd.read_csv(acquisition.predictions)
        predictions = predictions.loc[predictions.source_file == acquisition.source_file]
        frames.append(canonicalize_predictions(predictions).assign(raw_name=raw_name))
    predictions = pd.concat(frames, ignore_index=True)
    if not np.isfinite(predictions.score).all():
        raise ValueError("Prediction scores must be finite")
    alphabet = Alphabet()
    labels = _read_labels(config.psm_reports, alphabet)
    predictions = predictions.merge(labels, on=["raw_name", "spec_idx"], how="left", validate="one_to_one")
    group_names = {name: group for group, acquisitions in config.groups.items() for name in acquisitions}
    predictions["group"] = predictions.raw_name.map(group_names)
    populations = {"pooled": predictions}
    populations.update({group: predictions.loc[predictions.group == group] for group in config.groups})
    metric = MassRecallAtFDR(alphabet, fdr=config.fdr)
    rows = []
    for group, frame in populations.items():
        labelled = frame.loc[frame.target.notna()]
        result = {"recall": 0.0, "threshold": float("inf")}
        if len(labelled):
            result = metric.compute_unbatched(
                coerce_token_sequences(labelled.peptide_prediction),
                coerce_token_sequences(labelled.target),
                prec_mz=None,
                prec_charge=None,
                conf=labelled.score.to_numpy(),
            )
        threshold = result["threshold"]
        accepted = int((frame.score >= threshold).sum())
        accepted_labelled = int((labelled.score >= threshold).sum())
        rows.append(
            {
                "group": group,
                "threshold": threshold,
                "total": len(frame),
                "labelled": len(labelled),
                "accepted": accepted,
                "accepted_labelled": accepted_labelled,
                "accepted_unlabelled": accepted - accepted_labelled,
                "agreement": result["recall"] * len(labelled) / accepted_labelled if accepted_labelled else np.nan,
                "status": "no_labels" if not len(labelled) else "no_valid_cutoff" if np.isinf(threshold) else "ok",
            }
        )
    summary = pd.DataFrame(rows).set_index("group")
    thresholds = (
        summary.loc["pooled", "threshold"] if config.filtering == "pooled" else predictions.group.map(summary.threshold)
    )
    accepted = predictions.loc[predictions.score >= thresholds].drop(columns="target")
    accepted.to_csv(output / "accepted_predictions.csv", index=False)
    summary.to_csv(output / "thresholds.csv")
    OmegaConf.save(config, output / "database_grounding.yaml", resolve=True)
    logger.info("{}\nAccepted {} predictions using {} thresholds", summary.to_string(), len(accepted), config.filtering)


def _search_and_filter(config: DictConfig) -> None:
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
