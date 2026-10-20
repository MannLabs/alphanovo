"""Genus PSM composition from the complete accepted Figure 5 population."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.spatial.distance import pdist, squareform

COHORT_GROUPS = (
    ("Technical", "Technical replicates"),
    ("Workflow", "Workflow replicates"),
    ("Intra", "Intra-individual"),
    ("Inter", "Inter-individual"),
)


def genus_psm_braycurtis(
    observations: Path, lca: pd.DataFrame, cohort: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare relative genus PSM composition within each acquisition series.

    Parameters
    ----------
    observations : pathlib.Path
        Provenance-bound pooled observations from completed native reporting,
        already accepted at inclusive reported PSM Probability >= 0.99.
    lca : pandas.DataFrame
        Complete distinct-peptide census with normalized identities, owner counts
        and original all-hit-LCA genus annotations.
    cohort : pandas.DataFrame
        Declared acquisitions with unique ``sample`` and known ``group`` codes.

    Returns
    -------
    tuple of pandas.DataFrame
        All within-series pairs (``group``, ``sample_a``, ``sample_b``,
        ``braycurtis``), and per-run accepted/assigned PSM counts and fractions.
        Counts are normalized within complete-hit, named-genus PSMs. A run with
        no assigned PSMs raises because its composition is undefined.
    """
    if cohort.empty or cohort["sample"].isna().any() or cohort["sample"].duplicated().any():
        raise ValueError("Composition requires distinct declared acquisitions")
    if not cohort["group"].isin(dict(COHORT_GROUPS)).all():
        raise ValueError("Composition cohort contains an unknown acquisition group")
    if lca["norm"].isna().any() or lca["norm"].duplicated().any():
        raise ValueError("Composition requires distinct normalized peptide identities")
    selected = lca["status"].eq("complete_hit") & lca["genus"].notna() & lca["genus_taxid"].notna()
    genera = lca.loc[selected, "genus_taxid"]
    if genera.empty or not genera.gt(0).all() or lca.loc[selected, "genus"].str.strip().eq("").any():
        raise ValueError("Composition requires positive, named genus assignments")
    run_index, norm_index = pd.Index(cohort["sample"]), pd.Index(lca["norm"])
    genus_index = pd.Index(genera.unique()).sort_values()
    genus_codes = np.full(len(lca), -1, dtype=np.int64)
    genus_codes[selected.to_numpy()] = genus_index.get_indexer(genera)
    counts = np.zeros((len(cohort), len(genus_index)), dtype=np.int64)
    accepted = np.zeros(len(cohort), dtype=np.int64)
    owners = np.zeros(len(lca), dtype=np.int64)
    columns = ["arm", "run", "normalized_sequence", "accepted", "target"]
    with pq.ParquetFile(observations) as parquet:
        for raw in parquet.iter_batches(batch_size=65536, columns=columns):
            batch = raw.filter(pc.equal(raw.column("arm"), "augmented"))
            frame = batch.to_pandas()
            if (
                frame.isna().any().any()
                or pc.all(batch.column("accepted")).as_py() is False
                or pc.all(batch.column("target")).as_py() is False
            ):
                raise ValueError("Composition requires accepted target augmented PSMs with complete evidence")
            runs = run_index.get_indexer(frame["run"])
            norms = norm_index.get_indexer(frame["normalized_sequence"])
            if (runs < 0).any() or (norms < 0).any():
                raise ValueError("Augmented PSM lies outside the declared acquisition or peptide census")
            accepted += np.bincount(runs, minlength=len(cohort))
            owners += np.bincount(norms, minlength=len(lca))
            codes = genus_codes[norms]
            assigned = codes >= 0
            bins = runs[assigned] * len(genus_index) + codes[assigned]
            counts += np.bincount(bins, minlength=counts.size).reshape(counts.shape)
    if not np.array_equal(owners, lca["owner_count"].to_numpy()):
        raise ValueError("Composition PSM counts differ from the bound peptide owner census")
    totals = counts.sum(axis=1)
    if (totals == 0).any():
        raise ValueError("Genus PSM composition is undefined for an acquisition with zero assigned PSMs")
    distance = squareform(pdist(counts / totals[:, None], metric="braycurtis"))
    pairs = [
        (display, run_index[a], run_index[b], distance[a, b])
        for code, display in COHORT_GROUPS
        for a, b in combinations(np.flatnonzero(cohort["group"].eq(code)), 2)
    ]
    qc = cohort[["sample", "group"]].copy()
    qc["accepted_psms"], qc["genus_assigned_psms"] = accepted, totals
    qc["genus_assigned_psm_fraction"] = totals / accepted
    return pd.DataFrame(pairs, columns=["group", "sample_a", "sample_b", "braycurtis"]), qc
