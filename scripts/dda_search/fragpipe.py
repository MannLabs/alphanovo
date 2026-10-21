"""Private FragPipe runtimes and acquisition staging."""

import os
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

COPY_CHUNK_BYTES = 8 * 1024 * 1024
WORKFLOW_SETTING_PATTERN = re.compile(r"^([ \t]*([^=\r\n]+?)[ \t]*=)[^\r\n]*", re.MULTILINE)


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


def prepare_fragpipe_tools(tools: Path, adapter: Path, stage: Path) -> Path:
    """Expose the wrapper as the sole MSFragger JAR in a new private tools view.

    Parameters
    ----------
    tools, adapter, stage : pathlib.Path
        Installed tools directory, compiled adapter and existing search workspace.

    Returns
    -------
    pathlib.Path
        Stage-local directory linking the adapter and other installed tools.
    """
    view = stage / "tools"
    view.mkdir(mode=0o700, exist_ok=False)
    for tool in sorted(tools.iterdir()):
        if tool.match("MSFragger*.jar"):
            continue
        (view / tool.name).symlink_to(tool.resolve(), target_is_directory=tool.is_dir())
    (view / "MSFragger-4.1.jar").symlink_to(adapter.resolve(strict=True))
    return view


def fragpipe_command(runtime: FragPipeRuntime, adapter: Path, workflow: Path, manifest: Path, stage: Path) -> list[str]:
    """Prepare private tools and build a headless search command for FragPipe 22.

    Parameters
    ----------
    runtime : FragPipeRuntime
        Installed tools and explicit resource budget.
    adapter, workflow, manifest, stage : pathlib.Path
        Private wrapper JAR, supplied workflow, acquisition manifest and workdir.

    Returns
    -------
    list of str
        Command selecting the wrapper through the private ``--config-tools-folder``.
    """
    tools = prepare_fragpipe_tools(runtime.tools, adapter, stage)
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
        str(tools),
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
        Process environment for FragPipe and its native-index adapter.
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


def execution_phases(command: list[str], workflow: Path, stage: Path) -> list[dict]:
    """Separate native search from confidence without changing scientific fields.

    Parameters
    ----------
    command : list of str
        Prepared FragPipe command with its private tools and acquisition manifest.
    workflow, stage : pathlib.Path
        Database-adjusted caller workflow and existing private output directory.

    Returns
    -------
    list of dict
        Ordered commands and bound workflows. Confidence is included when any
        original execution flag besides MSFragger is enabled.
    """
    with workflow.open(newline="", encoding="utf-8") as handle:
        contents = handle.read()
    flags = {}
    for match in WORKFLOW_SETTING_PATTERN.finditer(contents):
        key = match[2].strip()
        if ".run-" in key or ".run_" in key or key.startswith("run-"):
            if key in flags:
                raise ValueError(f"Repeated FragPipe execution field: {key}")
            value = match[0].split("=", 1)[1].strip()
            if value not in {"true", "false"}:
                raise ValueError(f"FragPipe execution field must be boolean: {key}={value}")
            flags[key] = value
    if flags.get("msfragger.run-msfragger") != "true":
        raise ValueError("Fresh intact DDA searches require msfragger.run-msfragger=true")
    definitions = [("native_search", "native-search.workflow", dict.fromkeys(flags, "false"))]
    definitions[0][2]["msfragger.run-msfragger"] = "true"
    if any(value == "true" for key, value in flags.items() if key != "msfragger.run-msfragger"):
        definitions.append(("confidence", "confidence.workflow", flags | {"msfragger.run-msfragger": "false"}))
    phases = []
    for phase, filename, values in definitions:
        rewritten = WORKFLOW_SETTING_PATTERN.sub(
            lambda match: match[1] + values[match[2].strip()] if match[2].strip() in values else match[0], contents
        )
        destination = stage / filename
        with destination.open("x", newline="", encoding="utf-8") as handle:
            handle.write(rewritten)
        phase_command = command.copy()
        phase_command[phase_command.index("--workflow") + 1] = str(destination)
        phases.append({"phase": phase, "command": phase_command, "workflow": str((destination).resolve())})
    return phases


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


def _copy_acquisition(source: Path, destination: Path) -> str:
    with source.open("rb") as input_handle, destination.open("xb") as output_handle:
        shutil.copyfileobj(input_handle, output_handle, length=COPY_CHUNK_BYTES)
    return str(destination.resolve())


def prepare_acquisitions(manifest: Path, stage: Path, *, acquisition_dir: Path) -> tuple[str, dict[str, str]]:
    """Stage private acquisition copies and change only manifest path columns.

    Parameters
    ----------
    manifest, stage : pathlib.Path
        Frozen caller manifest and existing private search directory.
    acquisition_dir : pathlib.Path
        New private directory for copied acquisitions, inside either the shared
        search stage or its temporary scratch workspace.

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
            copies[f"acquisition_{number}"] = _copy_acquisition(source, destination)
            output_handle.write(str(destination) + separator + fields)
    return str((private_manifest).resolve()), copies
