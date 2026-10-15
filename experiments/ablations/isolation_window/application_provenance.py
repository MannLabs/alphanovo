"""Bind application inputs to explicit, content-pinned acquisition receipts."""

import hashlib
import json
from pathlib import Path

AUDIT_SCHEMAS = {
    "metaproteomics": ("metaproteomics", "runs", "input_hdf"),
    "plasma": ("plasma", "files", "window_hdf"),
    "immunopeptidomics_hla1": ("immunopeptidomics", "files", "window_hdf"),
    "immunopeptidomics_hla2": ("immunopeptidomics", "files", "window_hdf"),
}


def _audit_index(name: str, value: str, identity: dict) -> dict[str, str]:
    if name not in AUDIT_SCHEMAS:
        raise ValueError(f"Unsupported acquisition audit producer: {name}")
    path = Path(value)
    if path.resolve() != Path(identity["path"]).resolve():
        raise ValueError(f"Input audit path differs from its pinned identity: {name}")
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != identity["sha256"]:
        raise ValueError(f"Input audit changed since application planning: {name}")
    _application, rows_key, identity_key = AUDIT_SCHEMAS[name]
    indexed = {}
    for row in json.loads(content)[rows_key]:
        receipt = row[identity_key]
        hdf = str(Path(receipt["path"]).resolve())
        if hdf in indexed:
            raise ValueError(f"Duplicate HDF acquisition receipt: {name}/{hdf}")
        indexed[hdf] = receipt["sha256"]
    return indexed


def acquisition_membership(datasets: list[dict], audits: dict[str, str], identities: dict[str, dict]) -> list[dict]:
    """Verify every manifested HDF against its producer's pinned receipt.

    Parameters
    ----------
    datasets : list of dict
        Manifested application datasets, including smoke groups and audit_hdf identities.
    audits : dict of str
        Acquisition audit paths keyed by the explicit producer/smoke group.
    identities : dict of dict
        Required resolved audit paths and SHA-256 digests captured at planning.

    Returns
    -------
    list of dict
        Dataset-to-acquisition receipt joins, retaining the audited HDF path and digest.
    """
    if not isinstance(audits, dict) or not audits:
        raise ValueError("Application provenance must name independent input audits.")
    if set(identities) != set(audits):
        raise ValueError("Every input audit requires a pinned content identity.")
    indexed = {name: _audit_index(name, value, identities[name]) for name, value in audits.items()}
    joined = []
    for dataset in datasets:
        group = dataset["smoke_group"]
        if group not in indexed or dataset["application"] != AUDIT_SCHEMAS[group][0]:
            raise ValueError(f"Dataset has no matching acquisition audit producer: {dataset['name']}")
        identity = dataset["audit_hdf"]
        path = str(Path(identity["path"]).resolve())
        if Path(dataset["path"]).resolve() != Path(path):
            raise ValueError(f"Dataset path differs from its audited HDF: {dataset['name']}")
        if path not in indexed[group] or identity["sha256"] != indexed[group][path]:
            raise ValueError(
                f"Dataset HDF path and SHA-256 are absent from the pinned acquisition audit: {dataset['name']}"
            )
        joined.append({"dataset": dataset["name"], "audit": group, "path": path, "sha256": identity["sha256"]})
    return joined
