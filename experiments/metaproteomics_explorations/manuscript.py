"""Supply shared prediction thresholds and technical-injection folds for Figure 5.

Input-building modules import the minimum prediction score, peptide length and
number of resolved residues; the latter counts letters outside ambiguous bags.
Those callers apply the filters. The input builder and the drawing modules share
the injections each fold holds out. This module only declares these values.
"""

PREDICTION_SCORE_MIN = 0.9
PEPTIDE_LENGTH_MIN = 9
# Spectrum-resolved positions are letters outside ambiguous bag brackets.
RESOLVED_RESIDUE_COUNT_MIN = 9
FOLDS = {"A": [1, 4, 7, 10], "B": [2, 5, 8, 11], "C": [3, 6, 9, 12]}
