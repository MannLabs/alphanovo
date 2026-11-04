"""FragPipe runtimes, commands and private acquisition staging.

MSFragger writes its outputs next to each acquisition, so every search reads
the acquisitions from a private directory: copies on local scratch when a
scratch directory is available, and links to the originals otherwise.
"""

import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

COPY_CHUNK_BYTES = 8 * 1024 * 1024


@dataclass(frozen=True)
class FragPipeRuntime:
    """Explicit installed tools and resources for one FragPipe search.

    Parameters
    ----------
    fragpipe, tools, java_home : pathlib.Path
        FragPipe executable, tools directory and JDK root.
    ram_gb, threads : int
        FragPipe memory budget and available hardware threads.
    """

    fragpipe: Path
    tools: Path
    java_home: Path
    ram_gb: int
    threads: int

    def __post_init__(self) -> None:
        if isinstance(self.ram_gb, bool) or not isinstance(self.ram_gb, int) or self.ram_gb < 1:
            raise ValueError("FragPipe RAM must be positive")
        if isinstance(self.threads, bool) or not isinstance(self.threads, int) or self.threads < 1:
            raise ValueError("FragPipe threads must be positive")


def fragpipe_command(runtime: FragPipeRuntime, workflow: Path, manifest: Path, stage: Path) -> list[str]:
    """Build a headless search command for FragPipe 22.

    Parameters
    ----------
    runtime : FragPipeRuntime
        Installed tools and explicit resource budget.
    workflow, manifest, stage : pathlib.Path
        Supplied workflow, acquisition manifest and workdir.

    Returns
    -------
    list of str
        FragPipe command line.
    """
    return [
        str(runtime.fragpipe),
        "--headless",
        "--config-python",
        sys.executable,
        "--workflow",
        str(workflow),
        "--manifest",
        str(manifest),
        "--workdir",
        str(stage),
        "--config-tools-folder",
        str(runtime.tools),
        "--ram",
        str(runtime.ram_gb),
        "--threads",
        str(runtime.threads),
    ]


def fragpipe_environment(java_home: Path, stage: Path, *, temporary_root: Path | None = None) -> dict[str, str]:
    """Configure Java and temporary files for a FragPipe search.

    Parameters
    ----------
    java_home, stage : pathlib.Path
        Installed JDK root and existing private search workspace.
    temporary_root : pathlib.Path or None, optional
        Private execution directory for temporary files. Defaults to the search
        workspace.

    Returns
    -------
    dict of str to str
        Process environment for FragPipe.
    """
    if not stage.is_dir():
        raise FileNotFoundError(f"Search workspace does not exist: {stage}")
    home = stage / "fragpipe_home"
    temporary = (stage if temporary_root is None else temporary_root) / "tmp"
    home.mkdir(mode=0o700, exist_ok=False)
    temporary.mkdir(mode=0o700, exist_ok=False)
    environment = os.environ.copy()
    environment["JAVA_HOME"] = str(java_home)
    environment["PATH"] = os.pathsep.join((str(java_home / "bin"), environment["PATH"]))
    options = environment.get("JAVA_OPTS", "")
    environment["JAVA_OPTS"] = f"{options} -Duser.home={home}".strip()
    jdk_options = environment.get("JDK_JAVA_OPTIONS", "")
    environment["JDK_JAVA_OPTIONS"] = f'{jdk_options} -Djava.io.tmpdir="{temporary}"'.strip()
    environment["TMPDIR"] = str(temporary)
    return environment


def read_fragpipe_manifest(path: Path) -> list[Path]:
    """Validate every acquisition row before running or submitting the search.

    Parameters
    ----------
    path : pathlib.Path
        Existing tab-delimited FragPipe manifest without a header.

    Returns
    -------
    list of pathlib.Path
        Absolute existing DDA acquisition paths, in manifest order.
    """
    files = []
    basenames = set()
    with path.open(newline="", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            row = line.rstrip("\r\n").split("\t")
            if len(row) != 4 or row[3] != "DDA":
                raise ValueError(f"{path}:{number}: require four manifest columns ending in DDA")
            raw = Path(row[0])
            if not raw.is_absolute():
                raise ValueError(f"{path}:{number}: acquisition path must be absolute")
            if not raw.is_file():
                raise FileNotFoundError(f"{path}:{number}: require an existing regular acquisition file: {raw}")
            if raw.stem in basenames:
                raise ValueError(f"{path}:{number}: acquisition basenames must be unique: {raw.stem}")
            basenames.add(raw.stem)
            files.append(raw.resolve())
    if not files:
        raise ValueError("DDA acquisition manifest is empty")
    return files


def _stage_acquisition(source: Path, destination: Path, *, copy: bool) -> str:
    if copy:
        with source.open("rb") as input_handle, destination.open("xb") as output_handle:
            shutil.copyfileobj(input_handle, output_handle, length=COPY_CHUNK_BYTES)
    else:
        destination.symlink_to(source.resolve())
    return str(destination)


def prepare_acquisitions(
    manifest: Path, stage: Path, *, acquisition_dir: Path, copy: bool
) -> tuple[str, dict[str, str]]:
    """Stage private acquisition copies or links and change only manifest path columns.

    Parameters
    ----------
    manifest, stage : pathlib.Path
        Frozen caller manifest and existing private search directory.
    acquisition_dir : pathlib.Path
        New private directory for staged acquisitions, inside either the shared
        search stage or its temporary scratch workspace.
    copy : bool
        Copy acquisitions, for temporary scratch, or link to the originals, for
        a durable search stage.

    Returns
    -------
    tuple of str and dict
        Durable private manifest path and execution acquisition paths.
    """
    acquisition_dir.mkdir(mode=0o700, exist_ok=False)
    private_manifest = stage / "search.fp-manifest"
    copies = {}
    with (
        manifest.open(newline="", encoding="utf-8") as input_handle,
        private_manifest.open("x", newline="", encoding="utf-8") as output_handle,
    ):
        for number, line in enumerate(input_handle):
            raw_path, separator, fields = line.partition("\t")
            source = Path(raw_path)
            if not separator:
                raise ValueError("DDA acquisition manifest requires tab-separated fields")
            destination = acquisition_dir / source.name
            copies[f"acquisition_{number}"] = _stage_acquisition(source, destination, copy=copy)
            output_handle.write(str(destination) + separator + fields)
    return str((private_manifest).resolve()), copies
