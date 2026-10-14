"""Run bounded groups of AlphaNovo inputs while loading the checkpoint once."""

import json
import time
from pathlib import Path
from typing import Annotated

import h5py
import torch
import typer
from hydra import compose, initialize_config_dir
from loguru import logger
from omegaconf import DictConfig, OmegaConf

import alphanovo.utils.resolvers  # noqa: F401
from alphanovo.model.distributed import teardown_distributed
from alphanovo.runtime import ModelController
from alphanovo.utils.data import (
    PREDICTION_COLUMN_PEPTIDE_MODIFIED,
    PREDICTION_COLUMN_PEPTIDE_UNMODIFIED,
    Results,
)
from alphanovo.utils.logging import configure_logging
from experiments.proteobench.settings import read_settings


def inference_config(settings: dict, output: Path) -> DictConfig:
    """Compose the standard inference config with the recorded benchmark settings.

    Parameters
    ----------
    settings : dict
        Benchmark paths and decoding settings.
    output : pathlib.Path
        Private output directory for this worker.

    Returns
    -------
    omegaconf.DictConfig
        Fully resolved single-GPU inference configuration.
    """
    root = Path(__file__).resolve().parents[2]
    parameters = settings["inference"]
    overrides = [
        f"inference.model.checkpoint={settings['paths']['checkpoint']}",
        f"inference.output_path={output}",
        "inference.compute_metrics=false",
        f"inference.precursor_match_mode={parameters['precursor_match_mode']}",
        f"inference.precursor_mass_tol={parameters['precursor_mass_tol']}",
        f"inference.isotope_error_range={parameters['isotope_error_range']}",
        f"model.n_beams={parameters['n_beams']}",
        f"model.prediction_method={parameters['prediction_method']}",
        "model.num_return_sequences=1",
        f"model.varlen={str(parameters['varlen']).lower()}",
        f"training.precision={parameters['precision']}",
        "training.multi_objective.enabled=false",
        "training.multi_objective.fragment_annotation.enabled=false",
        "training.multi_objective.composition.enabled=false",
        "data.dataset_type=in_memory",
        "data.context_path=null",
        "compute.accelerator=gpu",
        "compute.devices=1",
        f"compute.n_workers={parameters['n_workers']}",
        f"loaders.val_batch_size={parameters['batch_size']}",
        f"logs.path={output / 'logs'}",
        "logs.comet.enable=false",
        "logs.wandb.enable=false",
        "logs.tb.enable=false",
        "logs.csv.enable=false",
        "logs.model_summary.enable=false",
    ]
    with initialize_config_dir(config_dir=str(root / "config"), version_base="1.3"):
        config = compose(config_name="inference", overrides=overrides)
    OmegaConf.resolve(config)
    assert config.compute.devices == 1
    assert config.inference.compute_metrics is False
    return config


def save_predictions(controller: ModelController, result: Results, destination: Path) -> None:
    """Save native token predictions, decoded peptides and unchanged confidence."""
    assert result is not None
    assert controller.model is not None
    alphabet = controller.model.alphabet
    for column, remove_modifications in (
        (PREDICTION_COLUMN_PEPTIDE_MODIFIED, False),
        (PREDICTION_COLUMN_PEPTIDE_UNMODIFIED, True),
    ):
        result.predictions[column] = result.predictions["peptide_prediction"].apply(
            lambda ids: alphabet.decode(
                torch.tensor(ids), remove_special_tokens=True, remove_modifications=remove_modifications
            )
        )
    result.save(destination)


def main(
    inputs: Annotated[list[Path], typer.Option("--input", exists=True, dir_okay=False)],
    output: Annotated[Path, typer.Option()],
    settings_path: Annotated[Path, typer.Option("--settings", exists=True)],
) -> None:
    """Decode a bounded input group using one checkpoint load.

    Parameters
    ----------
    inputs : list[pathlib.Path]
        Explicit HDF inputs assigned to this worker.
    output : pathlib.Path
        Private result directory.
    settings_path : pathlib.Path
        Recorded benchmark settings.
    """
    if not 0 < len(inputs) <= 1000:
        raise typer.BadParameter("Each worker requires between one and a thousand HDF inputs.")
    output.mkdir(parents=True, exist_ok=False)
    configure_logging(output / "inference.log")
    config = inference_config(read_settings(settings_path), output.resolve())
    (output / "config.yaml").write_text(OmegaConf.to_yaml(config))
    controller = ModelController(config)
    controller.prepare_inference()
    (output / "token-map.json").write_text(json.dumps(controller.model.alphabet.idx_to_tok, indent=2) + "\n")
    timings = []
    try:
        for path in inputs:
            destination = output / path.stem
            destination.mkdir()
            start = time.monotonic()
            with h5py.File(path, "r") as library:
                expected_ids = set(library["library/precursor_df/spec_idx"][:].tolist())
            result = controller.evaluate_prepared([path.resolve()], name=path.stem)
            if result is None or set(result.predictions["spec_idx"]) != expected_ids:
                raise RuntimeError(f"Inference did not retain all spectrum identities from {path}")
            if len(result.predictions) != len(expected_ids):
                raise RuntimeError(f"Inference returned duplicate spectrum identities from {path}")
            save_predictions(controller, result, destination)
            timings.append(
                {"input": str(path.resolve()), "spectra": len(result.predictions), "seconds": time.monotonic() - start}
            )
            (output / "timings.json").write_text(json.dumps(timings, indent=2) + "\n")
            logger.info("Finished {}: {} spectra", path.name, len(result.predictions))
            controller.release_inference_data()
    finally:
        teardown_distributed()


if __name__ == "__main__":
    typer.run(main)
