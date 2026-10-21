"""Submit the Hydra-configured DDA search workflow.

Run from the repository root::

    uv run python -m scripts.dda_search dda_search/dataset=cross_species
"""

from pathlib import Path

import hydra
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from pyprojroot import find_root

from alphanovo.cli.dda_search import submit_dda_search_pipeline

REPOSITORY_ROOT = find_root("pyproject.toml", start=Path(__file__).resolve().parent)


@hydra.main(version_base="1.3", config_path=str(REPOSITORY_ROOT / "config"), config_name="dda_search")
def main(config: DictConfig) -> None:
    """Compose and submit the selected DDA search stages.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Dataset paths, filtering, MSFragger and stage launcher settings.
    """
    logger.info("DDA search config:\n{}", OmegaConf.to_yaml(config, resolve=True))
    job_ids = submit_dda_search_pipeline(config, REPOSITORY_ROOT)
    logger.info("Submitted DDA search workflow: {}", job_ids)


if __name__ == "__main__":
    main()
