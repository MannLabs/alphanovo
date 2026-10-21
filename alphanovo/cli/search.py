"""Shared inference and FASTA preparation for DIA and DDA searches.

Inference runs once per HDF input. FASTA preparation combines the resulting
peptide predictions, applies the configured score and reference filters, and
appends the remaining peptides intact to the reference sequences. Each search
workflow supplies its own search and analysis stages.
"""

import subprocess
from pathlib import Path

import submitit
from hydra_plugins.hydra_submitit_launcher.config import BaseQueueConf
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from alphanovo.cli.extend_fasta import FilterOptions, extend_fasta


def submitit_executor(
    launcher: DictConfig,
    dependencies: tuple[str, ...] = (),
) -> submitit.AutoExecutor:
    """Create a SLURM executor from a Hydra Submitit launcher.

    Parameters
    ----------
    launcher : omegaconf.DictConfig
        Resources and log directory for the stage.
    dependencies : tuple[str, ...]
        SLURM job IDs that must all complete successfully before this stage.

    Returns
    -------
    submitit.AutoExecutor
        Executor with the configured resources and dependencies.
    """
    raw = OmegaConf.to_container(launcher, resolve=True)
    if not isinstance(raw, dict):
        raise TypeError("A launcher config must be a mapping.")
    params = {key: value for key, value in raw.items() if key != "_target_" and value is not None}
    folder = str(params.pop("submitit_folder"))
    max_num_timeout = int(params.pop("max_num_timeout"))
    executor = submitit.AutoExecutor(
        cluster="slurm",
        folder=folder,
        slurm_max_num_timeout=max_num_timeout,
    )
    base_params = set(OmegaConf.structured(BaseQueueConf).keys())
    translated = {key if key in base_params else f"slurm_{key}": value for key, value in params.items()}
    if dependencies:
        translated["slurm_dependency"] = f"afterok:{':'.join(dependencies)}"
    executor.update_parameters(**translated)
    return executor


def inference_inputs(config: DictConfig) -> list[Path]:
    """Find the HDF files used by the inference array.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Configuration containing ``paths.hdf_dir``.

    Returns
    -------
    list[pathlib.Path]
        HDF inputs sorted by path.
    """
    if config.paths.hdf_dir is None:
        raise ValueError("paths.hdf_dir is required when inference is selected.")
    hdf_files = sorted(Path(config.paths.hdf_dir).glob("*.hdf"))
    if not hdf_files:
        raise ValueError(f"No HDF files found in {config.paths.hdf_dir}")
    return hdf_files


def run_inference_job(config: DictConfig, repository_root: Path, hdf_file: Path) -> None:
    """Predict peptides for one HDF file in an inference array.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Checkpoint, output directory and inference overrides.
    repository_root : pathlib.Path
        Working directory for the inference entry point.
    hdf_file : pathlib.Path
        Spectrum input for this array task.
    """
    command = [
        "uv",
        "run",
        "--no-sync",
        "python",
        "scripts/inference.py",
        *config.inference.hydra_overrides,
        "inference.compute_metrics=false",
        "logs.wandb.enable=false",
        "logs.tb.enable=false",
        "logs.csv.enable=false",
        "logs.comet.enable=false",
        f"inference.model.checkpoint={config.paths.checkpoint}",
        f"inference.output_path={Path(config.paths.output_dir) / 'predictions'}",
        f"inference.peak_path={hdf_file}",
    ]
    subprocess.run(command, cwd=repository_root, check=True)  # noqa: S603


def run_extend_fasta_job(config: DictConfig, repository_root: Path) -> None:
    """Append filtered peptide predictions to the reference FASTA.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Prediction paths, reference FASTAs, output directory and peptide filters.
    repository_root : pathlib.Path
        Repository directory supplied to each preparation stage.
    """
    output_path = Path(config.paths.output_dir) / "extended.fasta"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result = extend_fasta(
        config.paths.predictions,
        [Path(path) for path in config.paths.reference_fastas],
        output_path,
        FilterOptions(
            score_min=float(config.filter.min_score),
            use_anchor_bags=bool(config.filter.use_anchor_bags),
            use_mass_equiv=bool(config.filter.mass_equiv),
            mass_equiv_max_substitutions=int(config.filter.mass_equiv_max_substitutions),
            require_full_coverage=bool(config.filter.require_full_coverage),
            remove_precursor_penalty=bool(config.filter.remove_precursor_penalty),
        ),
    )
    logger.info("Wrote {} novel peptides to {}.", result.stats.appended, output_path)
