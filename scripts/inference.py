#!/usr/bin/env python3
"""
Minimal working example for inference.

"""

from pathlib import Path

import hydra
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from pyprojroot import here

from alphanovo.model.runner import ModelRunner


@hydra.main(version_base="1.3", config_path=str(here() / "config"), config_name="config")
def main(config: DictConfig) -> None:
    """
    Main function to run inference.
    """
    logger.info(f"Config: {OmegaConf.to_yaml(config)}")

    if config.inference.model.checkpoint is None:
        raise ValueError(
            "Checkpoint is required for inference, add it with python inference.py inference.model.checkpoint=..."
        )
    if config.inference.peak_path is None:
        raise ValueError("Peak path is required for inference, add it with python inference.py inference.peak_path=...")

    if config.inference.output_path is None:
        raise ValueError(
            "Output path is required for inference, add it with python inference.py inference.output_path=..."
        )

    model_runner = ModelRunner(config)
    if Path(config.inference.peak_path).is_dir():
        hdf_files = list(Path(config.inference.peak_path).glob("*.hdf"))
    else:
        hdf_files = [config.inference.peak_path]

    results = model_runner.evaluate(hdf_files, name=Path(config.inference.peak_path).stem)

    # The predictions are already decoded strings, so we can use them directly
    results.predictions["peptide_prediction_detokenized"] = results.predictions["peptide_prediction"]
    results.predictions["peptide_prediction_detokenized_unmodified"] = results.predictions["peptide_prediction"]
    results.save(Path(config.inference.output_path))


if __name__ == "__main__":
    main()
