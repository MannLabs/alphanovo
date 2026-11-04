"""Check peptide recovery in held-out injections.

Inputs are retained discovery peptides and accepted search matches from the
held-out injections. A discovery peptide is recovered when an accepted match in
its fold's expanded held-out search carries the same I/L-normalized sequence or
differs from it by one mass-equivalent replacement. Every
retained peptide stays in the denominator; the search digests appended entries
like proteins, so only peptides it can search whole can be recovered. Outputs
record recovery by peptide and fold."""

from pathlib import Path

import pandas as pd

from alphanovo.utils.entrapment import REPORTED_PSM_ACCEPTANCE
from alphanovo.utils.mass_equivalent import build_swap_table, generate_variants
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations.figure5_inputs import read_json, write_json

QUALIFICATION = "Discovery-only candidate screening. Technical injections are not biological replicates."
SEARCH_NAMES = {f"crossfit_{fold}_{mode}" for fold in "ABC" for mode in ("standard", "augmented")}


def _candidate_table(prepared: dict) -> pd.DataFrame:
    candidates = []
    for fold in "ABC":
        retained = pd.read_parquet(Path(prepared["candidate_populations"][fold]["retention"]))
        retained = retained.loc[retained.retained].copy()
        if not retained.sequence.eq(retained.sequence.map(normalize_peptide_sequence)).all():
            raise ValueError("Retained candidate must be I/L-normalized")
        retained["fold"] = fold
        candidates.append(retained)
    return pd.concat(candidates, ignore_index=True)


def _heldout_inputs(prepared: dict, raw: dict) -> dict:
    rows = {row["name"]: row for row in prepared["searches"]}
    technical = [row for row in raw["runs"] if row["group"] == "Technical"]
    owners = {row["run"] for row in technical}
    if len(owners) != 12:
        raise ValueError("Reinjection validation requires the twelve physical technical injections")
    heldout = []
    for fold, split in raw["folds"].items():
        discovery, testing = set(split["discovery"]), set(split["heldout"])
        if len(discovery) != 8 or len(testing) != 4 or discovery & testing or discovery | testing != owners:
            raise ValueError("Discovery and held-out injections do not preserve the eight/four split")
        for mode in ("standard", "augmented"):
            if set(rows[f"crossfit_{fold}_{mode}"]["run_stems"]) != testing:
                raise ValueError("Native search owners differ from the declared held-out fold")
        heldout.extend(testing)
    if set(raw["folds"]) != {"A", "B", "C"} or len(heldout) != len(set(heldout)):
        raise ValueError("Held-out folds must partition the physical technical cohort")
    return {"runs": technical, "folds": raw["folds"]}


def prepare_validation_inputs(run_root: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Read held-out peptide matches and their corresponding discovery candidates.

    Parameters
    ----------
    run_root : Path
        Analysis directory containing search reports and retained discovery peptides.

    Returns
    -------
    tuple of (dict, pandas.DataFrame, pandas.DataFrame)
        Injection split, accepted held-out matches and retained discovery candidates.
    """
    prepared = read_json(run_root / "PREPARED.json")
    raw = read_json(Path(prepared["raw_inputs"]))
    summary = read_json(run_root / "reporting/summary/COMPLETE.json")
    observations = pd.read_parquet(Path(summary["outputs"]["reinjection_observations"]))
    observations = observations.loc[observations.search_name.isin(SEARCH_NAMES)].copy()
    if observations.observation_id.duplicated().any():
        raise ValueError("Fresh held-out observations repeat a physical owner")
    heldout = _heldout_inputs(prepared, raw)
    for name, group in observations.groupby("search_name"):
        _, fold, _ = name.split("_")
        if not set(group.run) <= set(raw["folds"][fold]["heldout"]):
            raise ValueError("Held-out observation belongs to another acquisition cohort")
    return heldout, observations, _candidate_table(prepared)


def candidate_recovery(candidates: pd.DataFrame, observations: pd.DataFrame) -> pd.DataFrame:
    """Flag each candidate that an accepted held-out match carries.

    A match recovers the candidate when its I/L-normalized sequence equals the
    candidate or is one mass-equivalent replacement of it, applied from the
    candidate to the observed sequence.

    Parameters
    ----------
    candidates : pandas.DataFrame
        Retained peptides with ``fold`` and I/L-normalized ``sequence``.
    observations : pandas.DataFrame
        Held-out matches with ``fold``, ``search``, ``accepted``, ``run`` and ``normalized_sequence``.

    Returns
    -------
    pandas.DataFrame
        Each candidate with ``recovered`` and the sorted ``recovered_runs`` of the expanded held-out search.

    Example
    -------
    >>> import pandas as pd
    >>> from experiments.metaproteomics_explorations.figure5_validation import candidate_recovery
    >>> candidates = pd.DataFrame({"fold": ["A", "A", "A"], "sequence": ["PEPTIDEK", "ACDEFGK", "PEPGGK"]})
    >>> observations = pd.DataFrame(
    ...     {
    ...         "fold": ["A", "A", "A"],
    ...         "search": ["augmented", "standard", "augmented"],
    ...         "accepted": [True, True, True],
    ...         "run": ["run1", "run2", "run3"],
    ...         "normalized_sequence": ["PEPTIDEK", "ACDEFGK", "PEPNK"],
    ...     }
    ... )
    >>> candidate_recovery(candidates, observations)[["sequence", "recovered", "recovered_runs"]].values.tolist()
    [['PEPTIDEK', True, ['run1']], ['ACDEFGK', False, []], ['PEPGGK', True, ['run3']]]
    """
    accepted = observations.loc[observations.accepted & observations.search.eq("augmented")]
    runs = accepted.groupby(["fold", "normalized_sequence"]).run.agg(set).to_dict()
    replacements = build_swap_table()
    recovered_runs = [
        sorted(
            set().union(
                *(
                    runs.get((fold, observed), set())
                    for observed in {sequence} | generate_variants(sequence, replacements, max_substitutions=1)
                )
            )
        )
        for fold, sequence in zip(candidates.fold, candidates.sequence, strict=True)
    ]
    return candidates.assign(recovered=[bool(value) for value in recovered_runs], recovered_runs=recovered_runs)


def run_reinjection(run_root: Path, output: Path) -> Path:
    """Measure recovery of discovery peptides in each held-out fold.

    Parameters
    ----------
    run_root : Path
        Analysis directory with search reports and retained discovery peptides.
    output : Path
        New directory for the recovery tables.

    Returns
    -------
    Path
        The completion record listing the per-fold summary and candidate table.
    """
    heldout, observations, candidates = prepare_validation_inputs(run_root)
    recovery = candidate_recovery(candidates, observations)
    output.mkdir(parents=True)
    recovery.to_parquet(output / "candidate_recovery.parquet", index=False)
    per_fold = recovery.groupby("fold").agg(candidates=("sequence", "size"), recovered=("recovered", "sum"))
    per_fold.reset_index().to_csv(output / "per_fold.csv", index=False)
    write_json(
        output / "COMPLETE.json",
        {
            "status": "complete",
            "acceptance": REPORTED_PSM_ACCEPTANCE,
            "qualification": QUALIFICATION,
            "folds": heldout["folds"],
            "source": str(run_root / "reporting/summary/COMPLETE.json"),
            "outputs": {
                "candidate_recovery": str(output / "candidate_recovery.parquet"),
                "per_fold": str(output / "per_fold.csv"),
            },
        },
    )
    return output / "COMPLETE.json"
