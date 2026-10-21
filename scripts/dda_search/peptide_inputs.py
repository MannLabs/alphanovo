"""Build the native MSFragger adapter for intact AlphaNovo peptides."""

import subprocess
from pathlib import Path
from typing import BinaryIO

from loguru import logger

ADAPTER_SOURCE = Path(__file__).with_name("IntactPeptideMSFragger.java")
FRAGPIPE_ENTRYPOINT = Path(__file__).with_name("MSFragger.java")
BOUNDARY = "XK"
AMINO_ACID_BYTES = frozenset(b"ACDEFGHIKLMNPQRSTVWY")


def _write_entry(lines: list[bytes], handle: BinaryIO) -> tuple[int, int, int]:
    header = lines[0][1:].split()[0]
    decoy = header.startswith(b"rev_")
    alphanovo = header.removeprefix(b"rev_").startswith(b"a|alphanovo")
    if alphanovo:
        sequence = b"".join(line.strip() for line in lines[1:])
        if not sequence or not set(sequence).issubset(AMINO_ACID_BYTES):
            raise ValueError(f"AlphaNovo input must be an unencoded, intact amino-acid sequence: {header!r}")
        handle.write(lines[0].rstrip(b"\r\n") + b"\n" + BOUNDARY.encode() + sequence + b"\n")
    else:
        handle.writelines(lines)
    return int(decoy), int(alphanovo and not decoy), int(alphanovo and decoy)


def prepare_database(source: Path, destination: Path) -> str:
    """Encode intact AN entries after upstream target/decoy generation.

    Parameters
    ----------
    source : pathlib.Path
        Unencoded target/decoy FASTA. AlphaNovo targets start with
        ``a|alphanovo`` and their decoys with ``rev_a|alphanovo``.
    destination : pathlib.Path
        New private search database. Reference blocks are written byte-for-byte;
        AN targets and decoys receive the same inert boundary prefix.

    Returns
    -------
    str
        Path of the encoded database.

    Notes
    -----
    Decoy generation stays upstream so reference sequences and decoy definitions
    remain unchanged. This encoding gives AN peptides internal-protein chemistry
    while the native adapter supplies their complete sequences directly.
    """
    destination.parent.mkdir(parents=True, exist_ok=False)
    records = decoys = an_targets = an_decoys = 0
    lines: list[bytes] = []
    with source.open("rb") as input_handle, destination.open("xb") as output_handle:
        for line in input_handle:
            if line.startswith(b">") and lines:
                decoy, target_an, decoy_an = _write_entry(lines, output_handle)
                records += 1
                decoys += decoy
                an_targets += target_an
                an_decoys += decoy_an
                lines.clear()
            if not lines and not line.startswith(b">"):
                raise ValueError("Search input must be a FASTA with a header before each sequence")
            lines.append(line)
        if lines:
            decoy, target_an, decoy_an = _write_entry(lines, output_handle)
            records += 1
            decoys += decoy
            an_targets += target_an
            an_decoys += decoy_an
    if not 0 < decoys < records or an_targets != an_decoys:
        raise ValueError("Search input requires reference/AN targets with their upstream rev_ decoys")
    return str(destination.resolve())


def _manifest_classpath(engine: Path) -> str:
    # JAR manifest lines have a byte limit; continuation lines start with a space.
    value = "Class-Path: " + engine.resolve().as_uri()
    return "\n ".join(value[start : start + 70] for start in range(0, len(value), 70))


def build_adapter(java_home: Path, engine: Path, output: Path) -> Path:
    """Compile an isolated wrapper that delegates scoring to the original engine.

    Parameters
    ----------
    java_home : pathlib.Path
        JDK containing ``javac``, ``jar`` and ``java``.
    engine : pathlib.Path
        Installed MSFragger JAR implementing the adapter's native API.
    output : pathlib.Path
        New private build directory. Existing builds are never overwritten.

    Returns
    -------
    pathlib.Path
        Executable wrapper JAR selected through FragPipe's private tools directory.
    """
    output = output.resolve()
    if output.is_relative_to(engine.resolve().parent):
        raise ValueError("Adapter outputs must be outside the installed tools directory")
    output.mkdir(parents=True, exist_ok=False)
    classes = output / "classes"
    classes.mkdir()
    sources = (ADAPTER_SOURCE, FRAGPIPE_ENTRYPOINT)
    manifest = output / "MANIFEST.MF"
    manifest.write_text(_manifest_classpath(engine) + "\n\n", encoding="ascii")
    adapter = output / "MSFragger-4.1-intact.jar"
    commands = [
        [
            str(java_home / "bin/javac"),
            "-cp",
            str(engine.resolve()),
            "-d",
            str(classes),
            *(str(source) for source in sources),
        ],
        [
            str(java_home / "bin/jar"),
            "--create",
            "--file",
            str(adapter),
            "--main-class",
            "MSFragger",
            "--manifest",
            str(manifest),
            "-C",
            str(classes),
            ".",
        ],
    ]
    with (output / "build.log").open("x") as log:
        for command in commands:
            subprocess.run(command, cwd=output, stdout=log, stderr=subprocess.STDOUT, check=True)  # noqa: S603
    logger.info("Built intact peptide adapter: {}", adapter)
    return adapter


def native_forms(
    java: Path,
    adapter: Path,
    parameters: Path,
    output: Path,
    *,
    source_specific: bool = True,
) -> Path:
    """Export native chemical forms and their permitted source occurrences.

    Parameters
    ----------
    java, adapter, parameters : pathlib.Path
        Frozen runtime, compiled adapter and engine parameter file.
    output : pathlib.Path
        New JSONL inventory, with a sibling execution log.
    source_specific : bool
        Use intact AlphaNovo input; false runs ordinary native digestion for comparison.

    Returns
    -------
    pathlib.Path
        Completed native form inventory.
    """
    command = [
        str(java),
        "-Xmx4G",
        "-jar",
        str(adapter.resolve()),
        "--export-forms",
        str(parameters.resolve()),
        str(output.resolve()),
    ]
    if not source_specific:
        command.append("--native")
    with output.with_suffix(".log").open("x") as log:
        subprocess.run(command, cwd=output.parent, stdout=log, stderr=subprocess.STDOUT, check=True)  # noqa: S603
    if not output.is_file():
        raise ValueError("Native peptide inventory did not complete")
    return output
