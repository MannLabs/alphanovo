"""Verify original raw files against acquisition hashes recorded in mzML headers."""

import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Annotated
from urllib.parse import unquote, urlparse

import typer
from loguru import logger
from lxml import etree

app = typer.Typer(no_args_is_help=True)
NAMESPACE = "{http://psi.hupo.org/ms/mzml}"


def source_header(path: Path) -> dict:
    """Read a bounded mzML prefix through the end of its source-file list."""
    before = path.stat()
    parser = etree.XMLPullParser(events=("end",), no_network=True, resolve_entities=False)
    digest, size = hashlib.sha256(), 0
    with path.open("rb") as stream:
        for _ in range(128):
            block = stream.read(32768)
            if not block:
                break
            digest.update(block)
            size += len(block)
            parser.feed(block)
            for _, element in parser.read_events():
                if element.tag == f"{NAMESPACE}sourceFileList":
                    sources = [
                        {**dict(item.attrib), "parameters": [dict(child.attrib) for child in item]} for item in element
                    ]
                    after = path.stat()
                    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                        raise ValueError(f"mzML changed while reading its header: {path}")
                    return {
                        "path": str(path.resolve()),
                        "bytes": after.st_size,
                        "mtime_ns": after.st_mtime_ns,
                        "prefix_bytes": size,
                        "prefix_sha256": digest.hexdigest(),
                        "source_files": sources,
                    }
    raise ValueError(f"No sourceFileList within the bounded mzML header: {path}")


def verify_link(mzml: Path, raw_root: Path) -> dict:
    """Require filename and recorded SHA-1 agreement with the original raw."""
    header = source_header(mzml)
    if len(header["source_files"]) != 1:
        raise ValueError(f"Require exactly one acquisition source: {mzml}")
    source = header["source_files"][0]
    raw = raw_root / (mzml.stem + ".raw")
    # Conversion locations describe the original machine; local bytes are authenticated below.
    declared = PurePosixPath(unquote(urlparse(source["location"]).path).replace("\\", "/"))
    if source["name"] not in (raw.name, raw.stem):
        raise ValueError(f"Declared original raw differs from the supplied source: {mzml}")
    if declared.suffix.lower() == ".raw" and declared.name != raw.name:
        raise ValueError(f"Declared original raw differs from the supplied source: {mzml}")
    expected = [p["value"].lower() for p in source["parameters"] if p["accession"] == "MS:1000569"]
    if len(expected) != 1 or len(expected[0]) != 40:
        raise ValueError(f"Require one original SHA-1 in the mzML header: {mzml}")
    before = raw.stat()
    sha1, sha256 = hashlib.sha1(usedforsecurity=False), hashlib.sha256()
    with raw.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            sha1.update(block)
            sha256.update(block)
    after = raw.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"Original raw changed while hashing: {raw}")
    if sha1.hexdigest() != expected[0]:
        raise ValueError(f"Original raw does not match the recorded mzML SHA-1: {raw}")
    logger.info("Verified original raw SHA-1: {}", raw.name)
    return {
        "rawbase": raw.stem,
        "raw": {
            "path": str(raw.resolve()),
            "sha1": sha1.hexdigest(),
            "sha256": sha256.hexdigest(),
            "bytes": after.st_size,
            "mtime_ns": after.st_mtime_ns,
        },
        "mzml": header,
        "mzml_header_sha1": expected[0],
        "verified": True,
    }


@app.command()
def run(
    raw_root: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    mzml_root: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    output: Annotated[Path, typer.Option()],
    workers: Annotated[int, typer.Option(min=1, max=8)] = 8,
) -> None:
    """Hash independent original acquisitions and write a fresh linkage receipt."""
    output = output.resolve()
    worktree = Path(__file__).resolve().parents[3]
    if not output.is_relative_to(worktree / "logs"):
        raise ValueError("Audit output must be under the worktree logs directory.")
    if any(output.is_relative_to(path.resolve()) for path in (raw_root, mzml_root)):
        raise ValueError("Original source directories are read-only.")
    if output.exists() or output.with_suffix(".log").exists():
        raise FileExistsError("Existing audit outputs must not be overwritten.")
    sources = sorted(mzml_root.glob("*.mzML"))
    if not sources or {p.stem for p in sources} != {p.stem for p in raw_root.glob("*.raw")}:
        raise ValueError("mzML and original raw filename coverage must agree exactly.")
    output.parent.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stdout)
    logger.add(output.with_suffix(".log"), mode="x")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(lambda path: verify_link(path, raw_root), sources))
    with output.open("x") as stream:
        json.dump(
            {
                "status": "verified",
                "runs": len(rows),
                "all_mzml_source_sha1_match_current_raw": all(row["verified"] for row in rows),
                "raw_bytes": sum(row["raw"]["bytes"] for row in rows),
                "sources": rows,
                "producer": {
                    "path": str(Path(__file__).resolve()),
                    "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                },
                "extraction": "Bounded mzML sourceFile headers; SHA-1 and SHA-256 of complete original raw bytes",
            },
            stream,
            indent=2,
        )
        stream.write("\n")
    logger.info("Verified {} acquisition links: {}", len(rows), output)


if __name__ == "__main__":
    app()
