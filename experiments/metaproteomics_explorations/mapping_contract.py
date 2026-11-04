"""Shared data columns and taxonomy helpers for peptide mapping.

Accepted identifications carry acquisition/scan IDs, peptide sequences,
modifications and the residue order their observed fragments resolve. Taxonomy
helpers read the configured NCBI hierarchy and label each peptide's mapping
outcome, keeping missing matches separate from unfinished searches.
"""

from pathlib import Path

import pyarrow as pa

from alphanovo.utils import entrapment
from experiments.metaproteomics_explorations.isobaric_taxonomy import Taxonomy, load_taxonomy

ACCEPTANCE = entrapment.REPORTED_PSM_ACCEPTANCE


SEARCH_REFERENCE = "uhgp90"


EVIDENCE_FIELDS = {
    "sample": pa.string(),
    "source": pa.string(),
    "spectrum": pa.string(),
    "search_reference": pa.string(),
    "native_scan": pa.int64(),
    "charge": pa.int64(),
    "norm": pa.string(),
    "sequence": pa.string(),
    "mods": pa.string(),
    "mod_sites": pa.string(),
    "pattern": pa.string(),
    "observed_neutral_mass": pa.float64(),
    "calculated_neutral_mass": pa.float64(),
}


def taxonomy_sources(preparation: dict) -> tuple[Taxonomy, dict[int, int], set[int]]:
    """Load the NCBI hierarchy with its merged and deleted TaxIDs.

    Parameters
    ----------
    preparation : dict
        Preparation record with ``references`` (``nodes``, ``names``) and
        ``auxiliary_taxonomy`` (``merged.dmp``, ``delnodes.dmp``) paths.

    Returns
    -------
    tuple[Taxonomy, dict[int, int], set[int]]
        Hierarchy, merged-to-current TaxIDs and deleted TaxIDs.
    """
    taxonomy = load_taxonomy(Path(preparation["references"]["nodes"]), Path(preparation["references"]["names"]))
    auxiliary = preparation["auxiliary_taxonomy"]
    aliases = {}
    with Path(auxiliary["merged.dmp"]).open() as stream:
        for line in stream:
            fields = line.split("|")
            aliases[int(fields[0])] = int(fields[1])
    with Path(auxiliary["delnodes.dmp"]).open() as stream:
        deleted = {int(line.split("|", 1)[0]) for line in stream}
    return taxonomy, aliases, deleted


def result_status(*, search_complete: bool, taxonomy_complete: bool, has_hits: bool) -> str:
    """Label a peptide's mapping outcome.

    Parameters
    ----------
    search_complete : bool
        Every query of the peptide was searched.
    taxonomy_complete : bool
        Every matching TaxID resolved in the hierarchy.
    has_hits : bool
        The peptide matched at least one UniRef100 protein.

    Returns
    -------
    str
        ``complete_hit``, ``complete_no_hit``, ``incomplete_taxonomy`` or an
        ``incomplete_search_*`` label.
    """
    if not search_complete:
        return "incomplete_search_known_hits" if has_hits else "incomplete_search_no_known_hits"
    if not taxonomy_complete:
        return "incomplete_taxonomy"
    return "complete_hit" if has_hits else "complete_no_hit"
