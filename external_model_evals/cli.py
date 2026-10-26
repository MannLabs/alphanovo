"""Typer-powered CLI for evaluating external sequencing models."""

from pathlib import Path

import typer

from external_model_evals._common import EvalRunConfig, require_predictions_output
from external_model_evals.eval_casanovo_predictions import DEFAULT_MGF_DIR as CASANOVO_MGF_DIR
from external_model_evals.eval_casanovo_predictions import run as run_casanovo
from external_model_evals.eval_instanovo_predictions import DEFAULT_INSTANOVO_COLUMN
from external_model_evals.eval_instanovo_predictions import DEFAULT_MGF_DIR as INSTANOVO_MGF_DIR
from external_model_evals.eval_instanovo_predictions import run as run_instanovo
from external_model_evals.eval_piprimenovo_predictions import DEFAULT_MGF_DIR as PIPRIMENOVO_MGF_DIR
from external_model_evals.eval_piprimenovo_predictions import run as run_piprimenovo

app = typer.Typer(help="Chemical benchmark scoring and prediction exports for external sequencing models.")


def _validate_export_options(
    *,
    export_only: bool,
    export_with_metrics: bool,
    output_predictions: Path | None,
) -> str | None:
    """Validate prediction export options and return the string path if present."""
    output_path = str(output_predictions) if output_predictions else None
    require_predictions_output(
        export_only=export_only,
        export_with_metrics=export_with_metrics,
        output_predictions=output_path,
        on_error=_raise_bad_parameter,
    )
    return output_path


def _raise_bad_parameter(message: str) -> None:
    """Raise a Typer-friendly error."""
    raise typer.BadParameter(message)


@app.command()
def casanovo(  # noqa: PLR0913
    pred_dir: Path = typer.Argument(..., help="Directory with Casanovo .mztab predictions"),
    mgf_dir: Path = typer.Option(Path(CASANOVO_MGF_DIR), "--mgf-dir", help="Directory with ground-truth MGF files"),
    output: Path = typer.Option(..., "--output", help="Destination CSV for the computed metrics"),
    *,
    export_only: bool = typer.Option(
        default=False,
        help="Only export prediction annotations and chemical correctness, skip metrics calculation",
        show_default=True,
    ),
    export_with_metrics: bool = typer.Option(
        default=False,
        help="Export prediction annotations and chemical correctness in addition to metrics",
        show_default=True,
    ),
    output_predictions: Path | None = typer.Option(
        None,
        "--output-predictions",
        help="Destination CSV for prediction annotations and chemical correctness",
    ),
    log_level: str = typer.Option("INFO", "--log-level", help="Logging level", case_sensitive=False),
) -> None:
    """Evaluate Casanovo predictions."""
    predictions_path = _validate_export_options(
        export_only=export_only,
        export_with_metrics=export_with_metrics,
        output_predictions=output_predictions,
    )
    config = EvalRunConfig(
        pred_dir=str(pred_dir),
        mgf_dir=str(mgf_dir),
        output=str(output),
        export_only=export_only,
        export_with_metrics=export_with_metrics,
        output_predictions=predictions_path,
        log_level=log_level,
    )
    run_casanovo(config)


@app.command()
def instanovo(  # noqa: PLR0913
    pred_dir: Path = typer.Argument(..., help="Directory with InstaNovo CSV predictions"),
    mgf_dir: Path = typer.Option(Path(INSTANOVO_MGF_DIR), "--mgf-dir", help="Directory with ground-truth MGF files"),
    output: Path = typer.Option(..., "--output", help="Destination CSV for the computed metrics"),
    instanovo_column: str = typer.Option(
        DEFAULT_INSTANOVO_COLUMN,
        "--instanovo-column",
        help="Column name containing InstaNovo predictions",
    ),
    *,
    export_only: bool = typer.Option(
        default=False,
        help="Only export prediction annotations and chemical correctness, skip metrics calculation",
        show_default=True,
    ),
    export_with_metrics: bool = typer.Option(
        default=False,
        help="Export prediction annotations and chemical correctness in addition to metrics",
        show_default=True,
    ),
    output_predictions: Path | None = typer.Option(
        None,
        "--output-predictions",
        help="Destination CSV for prediction annotations and chemical correctness",
    ),
    log_level: str = typer.Option("INFO", "--log-level", help="Logging level", case_sensitive=False),
) -> None:
    """Evaluate InstaNovo predictions."""
    predictions_path = _validate_export_options(
        export_only=export_only,
        export_with_metrics=export_with_metrics,
        output_predictions=output_predictions,
    )
    config = EvalRunConfig(
        pred_dir=str(pred_dir),
        mgf_dir=str(mgf_dir),
        output=str(output),
        export_only=export_only,
        export_with_metrics=export_with_metrics,
        output_predictions=predictions_path,
        log_level=log_level,
    )
    run_instanovo(config, instanovo_column=instanovo_column)


@app.command()
def piprimenovo(  # noqa: PLR0913
    pred_dir: Path = typer.Argument(..., help="Directory with PiPrimeNovo TSV predictions"),
    mgf_dir: Path = typer.Option(Path(PIPRIMENOVO_MGF_DIR), "--mgf-dir", help="Directory with ground-truth MGF files"),
    output: Path = typer.Option(..., "--output", help="Destination CSV for the computed metrics"),
    *,
    export_only: bool = typer.Option(
        default=False,
        help="Only export prediction annotations and chemical correctness, skip metrics calculation",
        show_default=True,
    ),
    export_with_metrics: bool = typer.Option(
        default=False,
        help="Export prediction annotations and chemical correctness in addition to metrics",
        show_default=True,
    ),
    output_predictions: Path | None = typer.Option(
        None,
        "--output-predictions",
        help="Destination CSV for prediction annotations and chemical correctness",
    ),
    log_level: str = typer.Option("INFO", "--log-level", help="Logging level", case_sensitive=False),
) -> None:
    """Evaluate PiPrimeNovo predictions."""
    predictions_path = _validate_export_options(
        export_only=export_only,
        export_with_metrics=export_with_metrics,
        output_predictions=output_predictions,
    )
    config = EvalRunConfig(
        pred_dir=str(pred_dir),
        mgf_dir=str(mgf_dir),
        output=str(output),
        export_only=export_only,
        export_with_metrics=export_with_metrics,
        output_predictions=predictions_path,
        log_level=log_level,
    )
    run_piprimenovo(config)


if __name__ == "__main__":
    app()
