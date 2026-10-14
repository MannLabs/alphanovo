"""Freeze benchmark producers and resolved paths before submitting cluster work."""

import hashlib
import io
import subprocess
import tarfile
from pathlib import Path
from typing import Annotated

import typer
import yaml


def main(
    settings: Annotated[Path, typer.Option(exists=True)] = Path("experiments/proteobench/settings.yaml"),
    output: Annotated[Path, typer.Option()] = Path("outputs/proteobench/source"),
) -> None:
    """Copy tracked main code and experiment producers into a content-addressed snapshot.

    Parameters
    ----------
    settings : pathlib.Path
        Benchmark settings whose artifact root is resolved before copying.
    output : pathlib.Path
        Snapshot parent directory.
    """
    repository = Path(__file__).resolve().parents[2]
    config = yaml.safe_load(settings.read_text())
    config["paths"]["output_root"] = str(Path(config["paths"]["output_root"]).resolve())
    payload = yaml.safe_dump(config, sort_keys=False).encode()
    experiment_root = repository / "experiments/proteobench"
    paths = sorted([*experiment_root.glob("*.py"), *experiment_root.glob("*.py.lock")])
    producers = {path.name: path.read_bytes() for path in paths}
    revision = subprocess.check_output(["git", "-C", str(repository), "rev-parse", "HEAD"]).strip()  # noqa: S603, S607
    identity = hashlib.sha256(revision + payload + b"".join(producers.values())).hexdigest()[:12]
    destination = output.resolve() / f"producers-{identity}"
    destination.mkdir(parents=True, exist_ok=False)
    archive = subprocess.check_output(["git", "-C", str(repository), "archive", "HEAD"])  # noqa: S603, S607
    with tarfile.open(fileobj=io.BytesIO(archive)) as handle:
        handle.extractall(destination, filter="data")
    experiment = destination / "experiments/proteobench"
    experiment.mkdir(parents=True, exist_ok=True)
    for name, contents in producers.items():
        (experiment / name).write_bytes(contents)
    (experiment / "settings.yaml").write_bytes(payload)
    assert (destination / "config/inference.yaml").is_file()
    assert producers
    paths = sorted(path for path in destination.rglob("*") if path.is_file())
    manifest = "".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(destination)}\n" for path in paths
    )
    (destination / "SOURCE.sha256").write_text(manifest)
    typer.echo(str(destination))


if __name__ == "__main__":
    typer.run(main)
