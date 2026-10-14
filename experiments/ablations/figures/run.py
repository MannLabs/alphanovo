"""Build separate training and inference ablation figures from completed evaluations."""

import csv
import hashlib
import json
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import numpy as np
import typer
from loguru import logger

from alphanovo.utils.logging import configure_logging
from experiments.ablations.figures.bootstrap import paired_bootstrap
from experiments.ablations.figures.data import InferenceSelection, PanelData, load_aligned_panel
from experiments.ablations.figures.plot import render_panels
from experiments.ablations.run import REPOSITORY, validate_output_root, variant_names

app = typer.Typer(no_args_is_help=True)
LABELS = {
    "baseline": "Baseline",
    "rope_off": "No RoPE",
    "pseudo_none": "No precursor pseudo peaks",
    "rope_off_pseudo_none": "No RoPE or precursor pseudo peaks",
    "loss_ce_only": "No auxiliary losses",
    "direction_c_to_n_train": "C-to-N training only (10 beams)",
    "bootstrap_none": "No training-data expansion",
    "massive_deleaked": "MassiveKB",
    "direction_n_to_c": "N-to-C only (10 beams)",
    "direction_c_to_n": "C-to-N only (10 beams)",
    "pooled": "Pooled baseline (5 + 5 beams)",
    "no_beam_search": "No beam search (constrained greedy)",
}


def read_study(path: Path) -> dict:
    """Read explicit evaluation sources and bootstrap settings without selecting replacements."""
    study = json.loads(path.read_text())
    required = set(variant_names())
    supplied = set(study["models"])
    if not required <= supplied or supplied - required - {"massive_deleaked"}:
        raise ValueError("The study must declare every training variant and only supported additional comparisons.")
    if not 1000 <= study["bootstrap"]["replicates"] <= 10000:
        raise ValueError("Choose between 1,000 and 10,000 bootstrap replicates.")
    if len(set(study["test_datasets"])) != len(study["test_datasets"]) or not study["test_datasets"]:
        raise ValueError("Declare a nonempty, unique test dataset cohort.")
    for model in study["models"].values():
        if "prediction_variant" in model and model["prediction_variant"] not in required:
            raise ValueError("Prediction variants must identify an existing training architecture.")
        for split in ("validation", "test"):
            if not Path(model[f"{split}_manifest"]).is_absolute():
                raise ValueError("Evaluation manifests must have absolute paths.")
    if "direction_comparison" in study:
        _validate_direction_comparison(study["direction_comparison"])
    return study


def _validate_direction_comparison(comparison: dict) -> None:
    if comparison["total_beams"] != 20:
        raise ValueError("The common joint baseline requires twenty total direction beams.")
    for split in ("validation", "test"):
        if not Path(comparison[f"{split}_manifest"]).is_absolute():
            raise ValueError("Direction evaluation manifests must have absolute paths.")


def study_labels(study: dict) -> dict[str, str]:
    """Label the declared direction comparison with its actual beam budget."""
    labels = dict(LABELS)
    if "direction_comparison" in study:
        labels.update(
            pooled="Pooled baseline (10 + 10 beams)",
            direction_n_to_c="N-to-C only (20 beams)",
            direction_c_to_n="C-to-N only (20 beams)",
        )
    return labels


def validate_direction_budget(panel: PanelData, family: str, study: dict) -> None:
    """Reject mislabeled common-baseline predictions using completed-job settings."""
    if family != "inference/directions" or "direction_comparison" not in study:
        return
    for dataset, settings in panel.metadata.items():
        for alias, values in settings.items():
            directions = ["n_to_c", "c_to_n"] if alias == "pooled" else [alias.removeprefix("direction_")]
            if values["total_beams"] != 20 or set(values["decoder_directions"]) != set(directions):
                raise ValueError(f"Direction beam budget differs from the common baseline: {dataset}/{alias}.")


def validate_inference_checkpoints(panel: PanelData, family: str) -> None:
    """Require inference comparisons to reuse their reference checkpoint identity."""
    if not family.startswith("inference/"):
        return
    for dataset, settings in panel.metadata.items():
        checkpoint = settings[panel.reference]["manifest_checkpoint"]
        for alias, values in settings.items():
            if values["manifest_checkpoint"] != checkpoint:
                raise ValueError(f"Inference checkpoint differs from the reference: {dataset}/{alias}.")


def panel_groups(study: dict) -> list[tuple[str, str, list[str], dict, str]]:
    """Keep training effects, matched-beam directions and search-width effects separate."""
    panels = [
        (f"Validation: {study['validation_dataset'].replace('_', ' ')}", "validation", [study["validation_dataset"]])
    ]
    panels.append(("Test: all four species", "test", study["test_datasets"]))
    panels.extend((f"Test: {name.replace('_', ' ')}", "test", [name]) for name in study["test_datasets"])
    groups = []
    for name, split, datasets in panels:
        training = {
            variant: InferenceSelection(
                Path(sources[f"{split}_manifest"]),
                variant=sources.get("prediction_variant", variant),
                profile="holdouts",
            )
            for variant, sources in study["models"].items()
        }
        groups.append(("training", name, datasets, training, "baseline"))
        baseline = Path(study["models"]["baseline"][f"{split}_manifest"])
        directions = {
            alias: InferenceSelection(baseline, variant="baseline", profile=profile)
            for alias, profile in (
                ("pooled", "direction_pooled"),
                ("direction_n_to_c", "direction_n_to_c"),
                ("direction_c_to_n", "direction_c_to_n"),
            )
        }
        if "direction_comparison" in study:
            comparison = study["direction_comparison"]
            directions = {
                "pooled": InferenceSelection(baseline, variant="baseline", profile="holdouts"),
                **{
                    alias: InferenceSelection(
                        Path(comparison[f"{split}_manifest"]), variant="baseline", profile=f"{alias}_20"
                    )
                    for alias in ("direction_n_to_c", "direction_c_to_n")
                },
            }
        groups.append(("inference/directions", name, datasets, directions, "pooled"))
        search = {
            "baseline": InferenceSelection(baseline, variant="baseline", profile="holdouts"),
            "no_beam_search": InferenceSelection(
                Path(study["models"]["baseline"]["validation_manifest"]),
                variant="baseline",
                profile="no_beam_search",
            ),
        }
        groups.append(("inference/beam_search", name, datasets, search, "baseline"))
    return groups


def selection_ready(selection: InferenceSelection, datasets: list[str]) -> bool:
    """Allow a labelled preview to omit pending work while keeping failures visible."""
    if not selection.manifest.exists():
        return False
    record = json.loads(selection.manifest.read_text())
    jobs = [
        job
        for job in record["jobs"]
        if job["variant"] == selection.variant and job["profile"] == selection.profile and job["dataset"] in datasets
    ]
    if sorted(job["dataset"] for job in jobs) != sorted(datasets):
        raise ValueError(f"The selected manifest does not cover the declared panel: {selection.manifest}")
    return all((Path(job["destination"]) / "execution.json").exists() for job in jobs)


def analyze_study(study_path: Path, output_root: Path, *, allow_partial: bool) -> Path:
    """Write paired evaluation confidence intervals and an explicit coverage report."""
    study = read_study(study_path)
    output_root = validate_output_root(output_root)
    output_root.mkdir(parents=True, exist_ok=False)
    configure_logging(output_root / "analysis.log")
    rows, sources, pending, draws = [], [], [], {}
    for index, (family, name, datasets, selections, reference) in enumerate(panel_groups(study)):
        ready = {alias: selection for alias, selection in selections.items() if selection_ready(selection, datasets)}
        missing = sorted(set(selections) - set(ready))
        if missing:
            pending.append({"family": family, "panel": name, "variants": missing})
            if not allow_partial:
                raise RuntimeError(f"Final figures require every evaluation: {family}, {name}, {missing}")
        if reference not in ready or len(ready) < 2:
            continue
        panel = load_aligned_panel(ready, name=name, datasets=datasets, reference=reference)
        validate_inference_checkpoints(panel, family)
        validate_direction_budget(panel, family, study)
        result = paired_bootstrap(
            panel, replicates=study["bootstrap"]["replicates"], seed=study["bootstrap"]["seed"], chunk_size=32
        )
        for row in result.rows:
            row.update(family=family, label=study_labels(study)[row["variant"]])
        rows.extend(result.rows)
        sources.append({"family": family, "panel": name, **result.metadata})
        draws[f"panel_{index}"] = result.replicates
    if not rows:
        raise RuntimeError("No completed paired comparisons are available yet.")
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "study": str(study_path.resolve()),
        "study_sha256": hashlib.sha256(study_path.read_bytes()).hexdigest(),
        "complete": not pending,
        "pending": pending,
        "bootstrap": study["bootstrap"],
        "direction_total_beams": 20 if "direction_comparison" in study else 10,
        "training_seed_uncertainty": "not_estimated_one_seed_per_checkpoint",
        "rows": rows,
        "sources": sources,
    }
    path = output_root / "analysis.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    with (output_root / "intervals.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(output_root / "paired_replicates.npz", **draws)
    logger.info("Wrote {} paired rows; complete={}: {}", len(rows), not pending, path)
    return path


def render_analysis(path: Path, output_root: Path) -> None:
    """Render separate figure families from an existing, auditable interval table."""
    report = json.loads(path.read_text())
    output_root = validate_output_root(output_root)
    output_root.mkdir(parents=True, exist_ok=False)
    for family in sorted({row["family"] for row in report["rows"]}):
        rows = [row for row in report["rows"] if row["family"] == family]
        render_panels(
            rows,
            output_root / family,
            metric_label="Peptide recall difference vs baseline (percentage points)",
            denominator_label="all evaluated spectra",
        )
    direction_caption = (
        "Direction panels use the same pooled ten-plus-ten baseline and twenty beams for either single direction. "
        if report.get("direction_total_beams", 10) == 20
        else "Direction panels use ten beams total: ten for either single direction or five per direction "
        "for the pooled reference. "
    )
    caption = (
        "Points show final-checkpoint peptide-recall differences from the stated baseline. "
        f"Intervals use {report['bootstrap']['replicates']:,} paired peptide-backbone bootstrap "
        f"draws (RNG seed {report['bootstrap']['seed']}) and the 95% percentile interval, conditional "
        "on the trained checkpoints; training-seed variation is not estimated. Unmodified "
        "I/L-normalized backbones are resampled together with replacement at the full observed "
        "cluster count, retaining spectrum-weighted point estimates.\n\n"
        "Training panels use ten beams per available decoder: twenty total for the joint "
        "models and ten for C-to-N-only training. "
        + direction_caption
        + "Search panels compare the joint ten-beam-per-decoder baseline with one constrained "
        "greedy candidate per decoder; input filtering, constraints and scoring are retained.\n\n"
        "The primary panel is the Monodelphis validation cohort used during training. "
        "Separate test panels cover the four declared species. Spectra and backbone counts "
        "are reported together. A partial analysis lists unfinished comparisons in analysis.json.\n\n"
        "Layout reference: Jumper et al. (2021), Figure 4a, "
        "https://www.nature.com/articles/s41586-021-03819-2/figures/4. "
        "Resampling follows the paired backbone method in the AlphaNovo benchmark suite.\n"
    )
    (output_root / "caption.md").write_text(caption)
    (output_root / "coverage.json").write_text(
        json.dumps({"complete": report["complete"], "pending": report["pending"]}, indent=2) + "\n"
    )


@app.command()
def analyze(
    study: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output_root: Annotated[Path, typer.Option()],
    *,
    allow_partial: Annotated[bool, typer.Option()] = False,
) -> None:
    """Compute paired intervals without requiring a plotting font or a GPU."""
    analyze_study(study, output_root, allow_partial=allow_partial)


@app.command()
def render(
    analysis: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output_root: Annotated[Path, typer.Option()],
) -> None:
    """Render manuscript panels from a completed interval artifact."""
    render_analysis(analysis, output_root)


@app.command()
def refresh(
    study: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output_root: Annotated[Path, typer.Option()],
    study_sha256: Annotated[str, typer.Option()],
    *,
    allow_partial: Annotated[bool, typer.Option()] = False,
) -> None:
    """Rebuild the complete figure set after its declared evaluation dependencies succeed."""
    if hashlib.sha256(study.read_bytes()).hexdigest() != study_sha256:
        raise ValueError("The queued scientific study specification changed.")
    path = analyze_study(study, output_root / "statistics", allow_partial=allow_partial)
    render_analysis(path, output_root / "panels")


@app.command()
def submit_refresh(
    study: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output_root: Annotated[Path, typer.Option()],
    afterok: Annotated[list[str], typer.Option(help="Repeat for every prerequisite evaluation job.")],
    *,
    allow_partial: Annotated[bool, typer.Option()] = False,
) -> None:
    """Submit a bounded CPU callback after the required evaluations finish."""
    read_study(study)
    output_root = validate_output_root(output_root)
    record_path = output_root.parent / f"{output_root.name}-trigger.json"
    if record_path.exists() or output_root.exists():
        raise FileExistsError("Use a fresh figure generation and trigger record.")
    if (
        not afterok
        or len(set(afterok)) != len(afterok)
        or any(not re.fullmatch(r"\d+(?:_\d+)?", job) for job in afterok)
    ):
        raise ValueError("Declare unique numeric job or array-task dependencies.")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(study.read_bytes()).hexdigest()
    command = [
        "sbatch",
        "--parsable",
        "--hold",
        "--account=mel_inst",
        "--partition=small",
        "--qos=cpu",
        "--nodes=1",
        "--ntasks=1",
        "--cpus-per-task=4",
        "--mem=16G",
        "--time=00:30:00",
        "--job-name=ablation-figures-refresh",
        f"--dependency=afterok:{':'.join(afterok)}",
        f"--chdir={REPOSITORY}",
        f"--output={output_root.parent}/{output_root.name}-%j.out",
        f"--export=ALL,PYTHONDONTWRITEBYTECODE=1,ABLATION_ENVIRONMENT={REPOSITORY}/.venv",
        str(REPOSITORY / "experiments/ablations/figures/refresh.sh"),
        "--study",
        str(study.resolve()),
        "--output-root",
        str(output_root),
        "--study-sha256",
        digest,
        *(["--allow-partial"] if allow_partial else []),
    ]
    result = subprocess.run(command, cwd=REPOSITORY, check=True, text=True, capture_output=True)  # noqa: S603
    job_id = result.stdout.strip().split(";")[0]
    if not job_id.isdecimal():
        raise RuntimeError("sbatch did not return a numeric callback job ID.")
    record_path.write_text(
        json.dumps({"job_id": job_id, "afterok": afterok, "study_sha256": digest, "command": command}, indent=2) + "\n"
    )
    subprocess.run(["scontrol", "release", job_id], check=True)  # noqa: S603, S607
    logger.info("Queued figure refresh {}: {}", job_id, record_path)


if __name__ == "__main__":
    app()
