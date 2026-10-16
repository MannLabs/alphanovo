"""Assemble and verify portable analysis bundles without copying large inputs."""

import hashlib
import html
import json
import shutil
import zipfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Annotated

import typer
from loguru import logger

from alphanovo.utils.logging import configure_logging
from experiments.ablations.figures.shared import panel_style

app = typer.Typer(no_args_is_help=True)
GENERATED = {"MANIFEST.json", "SHA256SUMS", "gallery.html", "EXTERNAL_INPUTS.json", "PATH_MAP.json"}


def digest(path: Path) -> str:
    """Compute a streaming SHA-256 content identity."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _relative(value: str) -> Path:
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Bundle targets must be nonempty relative paths: {value}")
    return Path(path)


def _entry_files(entry: dict) -> list[tuple[Path, Path]]:
    source = Path(entry["source"])
    target = _relative(entry["target"])
    if source.is_file():
        return [(source, target)]
    if not source.is_dir():
        raise FileNotFoundError(source)
    for pattern in entry["patterns"]:
        _relative(pattern)
    paths = sorted({path for pattern in entry["patterns"] for path in source.glob(pattern) if path.is_file()})
    if not paths:
        raise ValueError(f"Bundle selection is empty: {source}")
    if any(not path.resolve().is_relative_to(source.resolve()) for path in paths):
        raise ValueError(f"A selected source escapes its declared directory: {source}")
    return [(path, target / path.relative_to(source)) for path in paths]


def _files(recipe: dict) -> list[tuple[Path, Path]]:
    selected = {}
    for entry in recipe["entries"]:
        for path, relative in _entry_files(entry):
            destination = _relative(relative.as_posix())
            if destination.parts[0] in GENERATED:
                raise ValueError(f"Bundle target is reserved for generated metadata: {destination}")
            if path.is_symlink():
                raise ValueError(f"Select the explicit regular-file source instead of a symlink: {path}")
            if destination in selected:
                raise ValueError(f"Duplicate bundle target: {destination}")
            selected[destination] = path
    return [(source, target) for target, source in sorted(selected.items())]


def _validate_application_completion(recipe: dict) -> dict:
    phase = recipe["phase"]
    if phase == "labelled_complete_applications_pending":
        return {
            "status": "pending",
            "inference_job": recipe["application_inference_job"],
            "analysis_job": recipe["application_analysis_job"],
        }
    if phase != "all_applications_complete":
        raise ValueError(f"Unknown bundle phase: {phase}")
    manifest_path = Path(recipe["application_manifest"])
    stage_path = Path(recipe["application_stage"])
    if digest(stage_path) != recipe["application_stage_sha256"]:
        raise ValueError("Application completion stage changed.")
    stage = json.loads(stage_path.read_text())
    completion = json.loads(Path(recipe["application_completion_receipt"]).read_text())
    if completion["job_id"] != recipe["application_analysis_job"] or completion["commands"] != stage["commands"]:
        raise ValueError("Application completion receipt does not identify the selected analysis and figure stage.")
    if Path(stage["manifest"]).resolve() != manifest_path.resolve() or stage["manifest_sha256"] != digest(
        manifest_path
    ):
        raise ValueError("Completed application stage does not identify the selected inference manifest.")
    manifest = json.loads(manifest_path.read_text())
    audit = json.loads(Path(recipe["application_audit"]).read_text())
    if audit["manifest_sha256"] != digest(manifest_path):
        raise ValueError("Application analysis does not belong to the selected inference manifest.")
    expected = {dataset["name"]: dataset["n_spectra"] for dataset in manifest["datasets"]}
    observed = {row["dataset"]["name"]: row["n_spectra"] for row in audit["datasets"]}
    if observed != expected or len(audit["datasets"]) != len(expected):
        raise ValueError("A complete application bundle requires every planned spectrum and sample.")
    return {
        "status": "complete",
        "runs": len(observed),
        "spectra_per_mode": sum(observed.values()),
        "inference_job": recipe["application_inference_job"],
        "analysis_job": recipe["application_analysis_job"],
    }


def _external_identities(value: object, output: dict) -> None:
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            candidate = item
            if "sha256" in item and isinstance(item.get("source"), dict) and "path" in item["source"]:
                candidate = item["source"] | {"sha256": item["sha256"]}
            if isinstance(candidate.get("path"), str) and any(key in candidate for key in ("sha256", "sha1")):
                identity = {
                    key: candidate[key] for key in ("path", "sha256", "sha1", "bytes", "size_bytes") if key in candidate
                }
                previous = output.get(identity["path"], {})
                for algorithm in ("sha256", "sha1"):
                    if algorithm in previous and algorithm in identity and previous[algorithm] != identity[algorithm]:
                        raise ValueError(f"External input has conflicting {algorithm} identities: {identity['path']}")
                output[identity["path"]] = previous | identity
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)


def _external_manifest(recipe: dict, copied_sources: set[str]) -> list[dict]:
    identities = {}
    for source in recipe["external_manifest_sources"]:
        path = Path(source)
        _external_identities(json.loads(path.read_text()), identities)
    _external_identities(recipe["external_inputs"], identities)
    return [identity for _, identity in sorted(identities.items()) if identity["path"] not in copied_sources]


def _gallery(root: Path) -> str:
    cards = []
    for path in sorted((root / "figures").rglob("*.png")):
        relative = path.relative_to(root).as_posix()
        title = html.escape(str(path.relative_to(root / "figures").with_suffix("")).replace("_", " "))
        links = []
        for extension in panel_style.EXPORT_FORMATS:
            sibling = path.with_suffix(f".{extension}")
            if sibling.exists():
                links.append(f'<a href="{html.escape(sibling.relative_to(root).as_posix())}">{extension.upper()}</a>')
        cards.append(
            f'<article><h2>{title}</h2><a href="{html.escape(relative)}"><img loading="lazy" '
            f'src="{html.escape(relative)}" alt="{title}"></a><p>{" · ".join(links)}</p></article>'
        )
    return (
        """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Isolation-window experiment figures</title><style>
body{background:#2e3440;color:#d8dee9;font:16px Arial,sans-serif;margin:24px}h1,h2{color:#eceff4}
a{color:#88c0d0}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:20px}
article{background:#3b4252;border:1px solid #4c566a;padding:16px}h2{font-size:17px;margin-top:0}
img{display:block;width:100%;height:auto}p{line-height:1.5}</style>
<h1>Isolation-window experiment figures</h1><p>Standalone panels with editable PDF companions.
See <a href="README.md">README</a> for scope, results and missing-data definitions.</p><main>"""
        + "".join(cards)
        + "</main></html>\n"
    )


def _copy_sources(pairs: list[tuple[Path, Path]], output: Path) -> list[dict]:
    records = []
    for source, relative in pairs:
        before = source.stat()
        destination = output / relative
        if not destination.resolve().is_relative_to(output.resolve()):
            raise ValueError(f"Destination escapes the fresh bundle: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        source_digest = digest(source)
        after = source.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f"Source changed while bundling: {source}")
        if digest(destination) != source_digest:
            raise ValueError(f"Bundle copy differs from its source: {source}")
        records.append(
            {
                "path": relative.as_posix(),
                "sha256": source_digest,
                "bytes": before.st_size,
                "source": str(source.resolve()),
            }
        )
    return records


def verify_directory(directory: Path) -> dict:
    """Verify every bundle file and reject absent, modified or unexpected files."""
    manifest = json.loads((directory / "MANIFEST.json").read_text())
    expected = {record["path"] for record in manifest["files"]} | {"MANIFEST.json", "SHA256SUMS"}
    observed = {path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()}
    if observed != expected:
        raise ValueError("Bundle file inventory differs from MANIFEST.json.")
    for record in manifest["files"]:
        path = directory / _relative(record["path"])
        if path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
            raise ValueError(f"Bundle content differs from MANIFEST.json: {path}")
    checksums = (directory / "SHA256SUMS").read_text().splitlines()
    names = [line.split("  ", 1)[1] for line in checksums]
    if len(set(names)) != len(names) or set(names) != expected - {"SHA256SUMS"}:
        raise ValueError("SHA256SUMS must identify every bundled file and MANIFEST.json exactly once.")
    for line in checksums:
        expected_digest, name = line.split("  ", 1)
        if digest(directory / _relative(name)) != expected_digest:
            raise ValueError(f"SHA256SUMS verification failed: {name}")
    return {
        "files": len(manifest["files"]),
        "bytes": sum(record["bytes"] for record in manifest["files"]),
        "phase": manifest["phase"],
        "application_status": manifest["application_status"],
    }


def assemble(recipe_path: Path, output: Path) -> Path:
    """Copy an explicit artifact recipe into a new verified directory and ZIP archive.

    Parameters
    ----------
    recipe_path : pathlib.Path
        JSON selecting artifact paths and declaring application completion state.
    output : pathlib.Path
        Fresh bundle directory. Its ZIP and checksum siblings must also be new.

    Returns
    -------
    pathlib.Path
        Verified ZIP archive; the expanded bundle is retained beside it.
    """
    recipe = json.loads(recipe_path.read_text())
    archive = Path(str(output) + ".zip")
    checksum = Path(str(archive) + ".sha256")
    for path in (output, archive, checksum):
        if path.exists():
            raise FileExistsError(path)
    for path in recipe["required_receipts"]:
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    application_status = _validate_application_completion(recipe)
    pairs = _files(recipe)
    if any(
        Path(entry["source"]).is_dir() and output.resolve().is_relative_to(Path(entry["source"]).resolve())
        for entry in recipe["entries"]
    ):
        raise ValueError("Keep the bundle output outside every selected source directory.")
    output.mkdir(parents=True, exist_ok=False)
    records = _copy_sources(pairs, output)
    external = _external_manifest(recipe, {record["source"] for record in records})
    path_map = [{"recorded_path": row["source"], "bundle_path": row["path"]} for row in records]
    generated = {
        "EXTERNAL_INPUTS.json": json.dumps(external, indent=2) + "\n",
        "PATH_MAP.json": json.dumps(path_map, indent=2) + "\n",
        "gallery.html": _gallery(output),
    }
    for name, content in generated.items():
        path = output / name
        with path.open("x") as handle:
            handle.write(content)
        records.append(
            {"path": name, "sha256": digest(path), "bytes": path.stat().st_size, "source": "generated_from_recipe"}
        )
    manifest = {
        "created_at": datetime.now(UTC).isoformat(),
        "phase": recipe["phase"],
        "application_status": application_status,
        "recipe_sha256": digest(recipe_path),
        "files": sorted(records, key=lambda row: row["path"]),
    }
    (output / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    paths = sorted(path for path in output.rglob("*") if path.is_file())
    (output / "SHA256SUMS").write_text(
        "".join(f"{digest(path)}  {path.relative_to(output).as_posix()}\n" for path in paths)
    )
    validation = verify_directory(output)
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as handle:
        for path in sorted(path for path in output.rglob("*") if path.is_file()):
            handle.write(path, arcname=f"{output.name}/{path.relative_to(output).as_posix()}")
    with zipfile.ZipFile(archive) as handle:
        if handle.testzip() is not None:
            raise ValueError("ZIP integrity validation failed.")
    with checksum.open("x") as handle:
        handle.write(f"{digest(archive)}  {archive.name}\n")
    logger.info("Verified {} files ({} bytes) in {}", validation["files"], validation["bytes"], archive)
    return archive


@app.command()
def build(
    recipe: Annotated[Path, typer.Option(exists=True, dir_okay=False)], output: Annotated[Path, typer.Option()]
) -> None:
    """Build the selected complete artifacts in a fresh bundle and ZIP."""
    configure_logging()
    assemble(recipe.resolve(), output.resolve())


@app.command()
def verify(directory: Annotated[Path, typer.Option(exists=True, file_okay=False)]) -> None:
    """Verify the expanded bundle's per-file hashes and complete inventory."""
    configure_logging()
    logger.info("Bundle verified: {}", verify_directory(directory.resolve()))


if __name__ == "__main__":
    app()
