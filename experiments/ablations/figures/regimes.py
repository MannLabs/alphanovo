"""Define species cohorts and their digestion regimes."""

from experiments.ablations.species import SPECIES

TEST_REGIMES = {species.name: species.regime for species in SPECIES if species.split == "test"}
NONTRYPTIC = tuple(name for name, regime in TEST_REGIMES.items() if regime == "nontryptic")
SPECIES_COHORTS = tuple((species.cohort, species.display_name) for species in SPECIES)
