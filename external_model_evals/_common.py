"""Shared helpers for the external model evaluation CLIs."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

LOG_LEVELS: Final[tuple[str, ...]] = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


@dataclass(slots=True)
class EvalRunConfig:
    """Shared configuration for running external-model evaluations."""

    pred_dir: str
    mgf_dir: str
    output: str
    export_only: bool = False
    export_with_metrics: bool = False
    output_predictions: str | None = None
    log_level: str = "INFO"


def normalize_log_level(level: str) -> str:
    """Normalize and validate a log level string."""
    normalized = level.upper()
    if normalized not in LOG_LEVELS:
        raise ValueError(f"Invalid log level '{level}'. Choose one of: {', '.join(LOG_LEVELS)}")
    return normalized


def require_predictions_output(
    *,
    export_only: bool,
    export_with_metrics: bool,
    output_predictions: str | None,
    on_error: Callable[[str], None],
) -> None:
    """Ensure the user provided an output file for prediction exports."""
    if (export_only or export_with_metrics) and not output_predictions:
        on_error("--output-predictions is required when exporting prediction annotations and chemical correctness")
