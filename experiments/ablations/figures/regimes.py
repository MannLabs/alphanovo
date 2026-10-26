"""Define species cohorts and their digestion regimes."""

import json
from pathlib import Path

from experiments.ablations.species import SPECIES

TEST_REGIMES = {species.name: species.regime for species in SPECIES if species.split == "test"}
NONTRYPTIC = tuple(name for name, regime in TEST_REGIMES.items() if regime == "nontryptic")
SPECIES_COHORTS = tuple((species.cohort, species.display_name) for species in SPECIES)


def validate_regimes(study: dict) -> None:
    """Require the established species-to-regime mapping in the source manifest.

    Parameters
    ----------
    study : dict
        Explicit study sources; the baseline manifest supplies dataset annotations.
    """
    if study["validation_dataset"] != SPECIES[0].name:
        raise ValueError("Ablation figures require the declared Monodelphis validation cohort.")
    if set(study["test_datasets"]) != set(TEST_REGIMES):
        raise ValueError("Regime figures require the four established test species.")
    record = json.loads(Path(study["models"]["baseline"]["test_manifest"]).read_text())
    regimes = {item["name"]: item["regime"] for item in record["datasets"] if item["name"] in TEST_REGIMES}
    if regimes != TEST_REGIMES:
        raise ValueError("The declared test regimes differ from the evaluated dataset annotations.")
