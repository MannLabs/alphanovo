"""Rescore equivalent terminal pyro-Glu annotations without changing predictions."""

import ast
import csv
import json
from pathlib import Path
from typing import Annotated

import typer
from loguru import logger

from alphanovo.utils.logging import configure_logging
from experiments.proteobench.dda import PROTEOBENCH_COMMIT, file_sha256, score

PYRO_Q = "Q[UNIMOD:28]"
TERMINAL_PYRO_Q = "[UNIMOD:385]-Q"


def normalize_row(row: dict[str, str]) -> tuple[dict[str, str], bool]:
    """Move an initial pyro-Q modification to its equivalent terminal notation.

    Parameters
    ----------
    row : dict[str, str]
        Official Custom CSV row with unchanged textual confidence values.

    Returns
    -------
    tuple
        Export row and whether the annotation changed. The prefix and Q share
        the original Q-token confidence; no independent PTM score is inferred.
    """
    assert "sequence" in row
    assert "aa_scores" in row
    if not row["sequence"].startswith(PYRO_Q):
        return row.copy(), False
    scores = ast.literal_eval(row["aa_scores"])
    assert isinstance(scores, list)
    assert scores
    result = row.copy()
    result["sequence"] = TERMINAL_PYRO_Q + row["sequence"][len(PYRO_Q) :]
    result["aa_scores"] = repr([scores[0], *scores])
    assert result["score"] == row["score"]
    assert result["spectrum_id"] == row["spectrum_id"]
    return result, True


def normalize_csv(source: Path, destination: Path, expected_spectra: int) -> dict:
    """Write a separate normalized CSV, retaining population, order and scores.

    Parameters
    ----------
    source : pathlib.Path
        Completed original Custom CSV.
    destination : pathlib.Path
        New normalized CSV, which must not already exist.
    expected_spectra : int
        Full official population from the prepared manifest.

    Returns
    -------
    dict
        Input/output hashes, exact row counts and annotation policy.
    """
    assert source.is_file()
    assert expected_spectra > 0
    total, changed = 0, 0
    with source.open(newline="") as handle, destination.open("x", newline="") as output:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == ["spectrum_id", "sequence", "score", "aa_scores"]
        writer = csv.DictWriter(output, fieldnames=reader.fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in reader:
            total += 1
            if total > expected_spectra:
                raise ValueError("Normalized input exceeds the official population")
            normalized, modified = normalize_row(row)
            writer.writerow(normalized)
            changed += int(modified)
    if total != expected_spectra:
        raise ValueError(f"Incomplete normalized input: {total} of {expected_spectra}")
    return {
        "input": str(source.resolve()),
        "output": str(destination.resolve()),
        "input_sha256": file_sha256(source),
        "output_sha256": file_sha256(destination),
        "spectra": total,
        "normalized_spectra": changed,
        "unchanged_spectra": total - changed,
        "rewrite": f"initial {PYRO_Q} to {TERMINAL_PYRO_Q}",
        "residue_sequence_and_mass": "unchanged",
        "scalar_confidence": "original CSV strings preserved",
        "aa_confidence": "prefix and Q share the original Q confidence; one extra native annotation token",
        "other_annotations": "internal pyro-Q, all pyro-E and already-prefixed forms unchanged",
    }


def main(
    root: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    source: Annotated[Path, typer.Option(exists=True, file_okay=False)],
) -> None:
    """Normalize the full completed population and run the pinned official scorer."""
    configure_logging(root / "results/dda_pyro_normalized/normalization.log")
    manifest = json.loads((root / "prepared/dda/manifest.json").read_text())
    destination = root / "predictions/dda_custom_pyro_normalized.csv"
    receipt = normalize_csv(root / "predictions/dda_custom.csv", destination, manifest["spectra"])
    (root / "receipts/dda-pyro-normalization.json").write_text(json.dumps(receipt, indent=2) + "\n")
    logger.info("Normalized {} of {} predictions", receipt["normalized_spectra"], receipt["spectra"])
    score(
        custom_csv=destination,
        inputs=root / "inputs/dda",
        source=source,
        output=root / "results/dda_pyro_normalized",
        commit=PROTEOBENCH_COMMIT,
    )


if __name__ == "__main__":
    typer.run(main)
