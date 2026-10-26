"""Execute saved inference configurations through the uv project environment."""

import json
import subprocess
from pathlib import Path

from loguru import logger
from omegaconf import OmegaConf
from pyprojroot import find_root

from alphanovo.utils.logging import configure_logging

REPOSITORY = find_root("pyproject.toml", start=Path(__file__).resolve())


def execute_inference(config_path: Path) -> None:
    """Run one saved Hydra configuration through the inference entry point.

    Parameters
    ----------
    config_path : pathlib.Path
        Resolved configuration saved from ``scripts.inference --cfg job --resolve``.
    """
    config_path = Path(config_path).resolve()
    config = OmegaConf.load(config_path)
    destination = (REPOSITORY / Path(config.logs.path).expanduser()).resolve()
    configure_logging(destination / "runner.log")
    logger.info("Running inference configuration: {}", config_path)
    subprocess.run(  # noqa: S603
        [  # noqa: S607
            "uv",
            "run",
            "--no-sync",
            "python",
            "-m",
            "scripts.inference",
            "--config-path",
            str(config_path.parent),
            "--config-name",
            config_path.stem,
            f"hydra.run.dir={json.dumps(str(destination))}",
        ],
        cwd=REPOSITORY,
        check=True,
    )
