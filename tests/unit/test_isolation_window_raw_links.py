import hashlib
from pathlib import Path

import pytest

from experiments.ablations.isolation_window.audit_raw_links import verify_link


@pytest.fixture(params=["file", "directory", "historical_directory", "windows_directory", "windows_file"])
def linked_acquisition(tmp_path: Path, request) -> tuple[Path, Path]:
    raw = tmp_path / "run.raw"
    raw.write_bytes(b"original acquisition bytes")
    digest = hashlib.sha1(raw.read_bytes(), usedforsecurity=False).hexdigest()
    declarations = {
        "file": (raw.as_uri(), raw.stem),
        "directory": (raw.parent.as_uri(), raw.name),
        "historical_directory": ("file:///historical/acquisitions", raw.name),
        "windows_directory": ("file:///D:%5COriginal%20acquisitions%5CThermo", raw.name),
        "windows_file": ("file:///D:%5COriginal%20acquisitions%5CThermo%5Crun.raw", raw.stem),
    }
    location, name = declarations[request.param]
    mzml = tmp_path / "run.mzML"
    mzml.write_text(
        '<mzML xmlns="http://psi.hupo.org/ms/mzml"><fileDescription><sourceFileList count="1">'
        f'<sourceFile name="{name}" location="{location}">'
        f'<cvParam accession="MS:1000569" value="{digest}"/>'
        "</sourceFile></sourceFileList></fileDescription></mzML>"
    )
    return mzml, raw


def test_source_link_hashes_original_raw_without_changing_sources(linked_acquisition):
    mzml, raw = linked_acquisition
    before = {path: path.stat().st_mtime_ns for path in (mzml, raw)}
    content = mzml.read_text()
    receipt = verify_link(mzml, raw.parent)
    assert receipt["verified"]
    assert receipt["raw"]["sha256"] == hashlib.sha256(raw.read_bytes()).hexdigest()
    assert receipt["raw"]["sha1"] == receipt["mzml_header_sha1"]
    assert receipt["mzml"]["prefix_sha256"] == hashlib.sha256(mzml.read_bytes()).hexdigest()
    declared = receipt["mzml"]["source_files"][0]
    assert f'location="{declared["location"]}"' in content
    assert f'name="{declared["name"]}"' in content
    assert before == {path: path.stat().st_mtime_ns for path in (mzml, raw)}


def test_source_link_rejects_different_acquisition_bytes(linked_acquisition):
    mzml, raw = linked_acquisition
    raw.write_bytes(b"different acquisition bytes")
    with pytest.raises(ValueError, match="does not match the recorded mzML SHA-1"):
        verify_link(mzml, raw.parent)


def test_source_link_rejects_wrong_declared_acquisition(linked_acquisition):
    mzml, raw = linked_acquisition
    content = mzml.read_text().replace('name="run"', 'name="other"').replace('name="run.raw"', 'name="other.raw"')
    mzml.write_text(content)
    with pytest.raises(ValueError, match="Declared original raw differs"):
        verify_link(mzml, raw.parent)


def test_source_link_rejects_conflicting_filename_in_full_location(linked_acquisition):
    mzml, raw = linked_acquisition
    content = mzml.read_text()
    location = "file:///historical/other.raw"
    start = content.index('location="') + len('location="')
    end = content.index('"', start)
    mzml.write_text(content[:start] + location + content[end:])
    with pytest.raises(ValueError, match="Declared original raw differs"):
        verify_link(mzml, raw.parent)
