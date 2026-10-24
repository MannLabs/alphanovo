"""Freeze the reconciled paired pooled PSM-derived UHGP analysis population.

Separately filtered peptide report membership is an annotation, not an extra gate.
All qualifying target PSMs and their observation-specific assignments are retained.
"""

import pyarrow as pa
import typer

from alphanovo.utils.entrapment import ACCEPT_PROBABILITY

app = typer.Typer(add_completion=False, no_args_is_help=True)
ACCEPTANCE = {
    "reported_psm_probability_minimum": ACCEPT_PROBABILITY,
    "probability_comparator": ">=",
    "probability_field": "Probability",
    "probability_aggregation": "inclusive reported PSM Probability >= 0.99 in both target search conditions before counting or peptide deduplication",
    "criterion": "target membership in independently filtered pooled psm.tsv with reported Probability >= 0.99; separately filtered peptide report membership is annotation",
    "peptide_report_join": "literal Peptide membership before normalization; does not change main acceptance",
    "psm_fdr": 0.01,
    "separate_peptide_report_fdr": 0.01,
    "ion_report_additional_requirement": False,
    "protein_level_fdr": False,
    "require_supporting_accepted_psm": True,
    "normalization": "alphanovo.utils.peptides.normalize_peptide_sequence",
    "assignment": "AlphaNovo when every target protein in Protein and Mapped Proteins is an appended entry; otherwise reference",
}
FLAGS = (
    "appended_assignment",
    "full_length_appended_literal",
    "full_length_appended_normalized",
    "appended_subsequence",
)
OBSERVATION_SCHEMA = pa.schema(
    [
        ("observation_id", pa.string()),
        ("arm", pa.string()),
        ("run", pa.string()),
        ("scan", pa.int64()),
        ("charge", pa.int64()),
        ("spectrum", pa.string()),
        ("norm", pa.string()),
        ("sequence", pa.string()),
        ("modified_form", pa.string()),
        ("target", pa.bool_()),
        ("peptide_report_member", pa.bool_()),
        ("accepted", pa.bool_()),
        *[(name, pa.bool_()) for name in FLAGS],
        ("primary_protein", pa.string()),
        ("protein_ids", pa.list_(pa.string())),
        ("psm_report_row", pa.int64()),
        ("psm_raw", pa.string()),
    ]
)
ASSIGNMENT_SCHEMA = pa.schema(
    [
        ("observation_id", pa.string()),
        ("norm", pa.string()),
        ("arm", pa.string()),
        ("accepted", pa.bool_()),
        ("primary_protein", pa.string()),
        ("mapped_proteins", pa.list_(pa.string())),
        ("appended_proteins", pa.list_(pa.string())),
        ("appended_recovery", pa.list_(pa.string())),
    ]
)
REPORT_FORMAT = pa.schema(
    [
        ("arm", pa.string()),
        ("sequence", pa.string()),
        ("norm", pa.string()),
        ("target", pa.bool_()),
        ("supporting_target_psm", pa.bool_()),
        ("report_row", pa.int64()),
        ("report_raw", pa.string()),
    ]
)
PEPTIDE_SCHEMA = pa.schema(
    [
        ("norm", pa.string()),
        ("accepted_an_minus", pa.bool_()),
        ("accepted_an_plus", pa.bool_()),
        ("an_plus_exclusive", pa.bool_()),
        *[(name, pa.bool_()) for name in FLAGS],
        ("accepted_psms_an_minus", pa.int64()),
        ("accepted_psms_an_plus", pa.int64()),
        ("literal_sequences", pa.list_(pa.string())),
        ("baseline_exact_status", pa.string()),
        ("baseline_spectrum_status", pa.string()),
        ("incomplete_screening", pa.bool_()),
    ]
)
