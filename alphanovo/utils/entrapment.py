"""Reported-PSM acceptance and source credit shared by DDA searches, entrapment and Figure 5.

FragPipe writes one row per peptide-spectrum match to ``psm.tsv``. A row is
accepted when its reported ``Probability`` is at least ``ACCEPT_PROBABILITY``.
Its target proteins are the non-decoy accessions in ``Protein`` and
``Mapped Proteins``; the row is credited to AlphaNovo only when every target
protein is an appended ``a|`` entry, and to the reference otherwise.
"""

import math

from alphanovo.constants.search import ACCEPT_PROBABILITY, APPENDED_PREFIX, DECOY_PREFIX

REPORTED_PSM_ACCEPTANCE = {
    "reported_psm_probability_minimum": ACCEPT_PROBABILITY,
    "probability_comparator": ">=",
    "probability_field": "Probability",
    "unit": "accepted target PSM before peptide deduplication",
    "apply_to": "all searches and target assignment classes",
}


def passes_percolator_probability(probability: str | float) -> bool:
    """Require the reported accepted-PSM probability used by DDA searches and entrapment.

    Parameters
    ----------
    probability : str or float
        ``Probability`` from the independently filtered Philosopher PSM report.

    Returns
    -------
    bool
        Whether the reported probability meets the inclusive acceptance threshold.

    Raises
    ------
    ValueError
        If the reported probability is missing, nonfinite or outside its domain.
    """
    value = float(probability)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Invalid reported Percolator probability: {probability!r}")
    return value >= ACCEPT_PROBABILITY


def target_proteins(row: dict[str, str]) -> list[str]:
    """List the distinct non-decoy proteins of one FragPipe report row.

    Parameters
    ----------
    row : dict of str to str
        Report row with comma-separated ``Protein`` and ``Mapped Proteins``.

    Returns
    -------
    list of str
        Target accessions in report order, without descriptions.

    Example
    -------
    >>> from alphanovo.utils.entrapment import target_proteins
    >>> target_proteins({"Protein": "sp|P1|REF desc", "Mapped Proteins": "rev_sp|P2|X, a|alphanovo_1"})
    ['sp|P1|REF', 'a|alphanovo_1']
    """
    proteins = dict.fromkeys(
        part.strip().split()[0]
        for value in (row["Protein"], row["Mapped Proteins"])
        for part in (value or "").split(",")
        if part.strip()
    )
    return [protein for protein in proteins if not protein.startswith(DECOY_PREFIX)]


def appended_only(targets: list[str]) -> bool:
    """Credit a target match to AlphaNovo when every target protein is appended.

    Parameters
    ----------
    targets : list of str
        Non-decoy proteins from :func:`target_proteins`; must not be empty.

    Returns
    -------
    bool
        Whether no reference protein explains the match.

    Example
    -------
    >>> from alphanovo.utils.entrapment import appended_only
    >>> appended_only(["a|alphanovo_1"]), appended_only(["a|alphanovo_1", "sp|P1|REF"])
    (True, False)
    """
    if not targets:
        raise ValueError("Source credit requires at least one target protein")
    return all(protein.startswith(APPENDED_PREFIX) for protein in targets)
