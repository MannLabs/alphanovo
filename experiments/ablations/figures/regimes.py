"""Define species cohorts and their digestion regimes."""

import json
from pathlib import Path

from experiments.ablations.figures.forest import ColumnGroup

TEST_REGIMES = {
    "Phaeodactylum_tricornutum": "tryptic",
    "Chromera_Velia": "nontryptic",
    "Oryzias_latipes": "nontryptic",
    "N_crassa": "phospho",
}
NONTRYPTIC = ("Chromera_Velia", "Oryzias_latipes")
REGIME_COHORTS = (
    ("Validation: Monodelphis domestica", r"$\mathit{M.\ domestica}$"),
    ("Test: Phaeodactylum tricornutum", r"$\mathit{P.\ tricornutum}$"),
    ("Test: nontryptic", r"$\mathit{C.\ velia}$ + $\mathit{O.\ latipes}$"),
    ("Test: N crassa", r"$\mathit{N.\ crassa}$"),
)
SPECIES_COHORTS = (
    REGIME_COHORTS[0],
    REGIME_COHORTS[1],
    ("Test: Chromera Velia", r"$\mathit{C.\ velia}$"),
    ("Test: Oryzias latipes", r"$\mathit{O.\ latipes}$"),
    REGIME_COHORTS[3],
)
SPECIES_GROUPS = (
    ColumnGroup("Validation (nontryptic)", 0, 1),
    ColumnGroup("Test (tryptic)", 1, 2),
    ColumnGroup("Test (nontryptic)", 2, 4),
    ColumnGroup("Test (phospho)", 4, 5),
)


def validate_regimes(study: dict) -> None:
    """Require the established species-to-regime mapping in the source manifest.

    Parameters
    ----------
    study : dict
        Explicit study sources; the baseline manifest supplies dataset annotations.
    """
    if set(study["test_datasets"]) != set(TEST_REGIMES):
        raise ValueError("Regime figures require the four established test species.")
    record = json.loads(Path(study["models"]["baseline"]["test_manifest"]).read_text())
    regimes = {item["name"]: item["regime"] for item in record["datasets"] if item["name"] in TEST_REGIMES}
    if regimes != TEST_REGIMES:
        raise ValueError("The declared test regimes differ from the evaluated dataset annotations.")
