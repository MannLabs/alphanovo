#!/usr/bin/env python3
"""
Minimal working example for benchmarking using a single species dataset.

This script is a simplified version of the nine_species_benchmark.py script
that only processes the first species from the original configuration.
"""

import time
from pathlib import Path

import hydra
import pandas as pd
from loguru import logger
from nine_species_benchmark import load_species_config, setup_model
from omegaconf import DictConfig, OmegaConf
from pyprojroot import here


@hydra.main(version_base="1.3", config_path=str(here() / "config"), config_name="config")
def main(config: DictConfig) -> None:
    """
    Main function to benchmark inference on a single species.
    Uses the first species from the nine_species_benchmark.yaml config.
    """
    logger.info(f"Config: {OmegaConf.to_yaml(config)}")

    species_config = load_species_config()

    checkpoint_path = species_config.model_checkpoint_path
    if not checkpoint_path or not Path(checkpoint_path).exists():
        raise ValueError(f"Invalid model checkpoint path: {checkpoint_path}")

    model_controller = setup_model(config, checkpoint_path)

    species_name = next(iter(species_config.species))
    logger.info(f"Benchmarking on species: {species_name}")

    species_data_path = Path(species_config.species_data_root) / (species_name.replace("_", "-") + ".hdf")

    if not species_data_path.exists():
        logger.warning(f"Data path not found: {species_data_path}")
        return None

    logger.info(f"Evaluating species: {species_name}")
    evaluation = model_controller.evaluate(species_data_path)

    # Non-rank-0 processes receive None in distributed settings.
    if evaluation is None:
        return None

    metrics = {"species": species_name, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}

    results_df = pd.DataFrame([metrics])

    output_dir = Path(species_config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / Path(f"{species_name}_results.csv")
    results_df.to_csv(output_path)
    logger.info(f"Results saved to: {output_path}")

    return evaluation


if __name__ == "__main__":
    main()
