"""Execute saved inference configurations through the uv project environment."""

import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from loguru import logger
from omegaconf import OmegaConf
from pyprojroot import find_root

from alphanovo.utils.logging import configure_logging
from experiments.ablations.inference.validation import validate_evaluation

REPOSITORY = find_root("pyproject.toml", start=Path(__file__).resolve())


def execute_inference(config_path: Path) -> None:
    """Run one saved Hydra configuration in an existing SLURM allocation.

    Parameters
    ----------
    config_path : pathlib.Path
        Resolved configuration produced by the inference planner.
    """
    if "SLURM_JOB_ID" not in os.environ or int(os.environ.get("SLURM_NTASKS", "1")) != 1:
        raise RuntimeError("Submit inference with sbatch using one SLURM task and one GPU.")
    config_path = Path(config_path).resolve()
    text = config_path.read_text()
    destination = validate_evaluation(OmegaConf.create(text))
    configure_logging(destination / "runner.log")
    logger.info("Running inference configuration: {}", config_path)
    started = datetime.now(UTC).isoformat()
    result = subprocess.run(  # noqa: S603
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
        check=False,
    )
    (destination / "execution.json").write_text(
        json.dumps(
            {
                "started_at": started,
                "finished_at": datetime.now(UTC).isoformat(),
                "slurm_job_id": os.environ["SLURM_JOB_ID"],
                "returncode": result.returncode,
                "config": str(config_path),
            },
            indent=2,
        )
        + "\n"
    )
    result.check_returncode()
