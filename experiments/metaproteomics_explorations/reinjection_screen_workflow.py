"""Read spectrum-comparison settings from the configured database search.

The comparison supports tryptic digestion, fixed cysteine carbamidomethylation,
methionine oxidation and protein-N-terminal acetylation. The reader checks that
the search uses these rules, then returns its peptide-length, missed-cleavage and
precursor/fragment tolerance settings. A shared table definition stores each
identified peptide with its acquisition, scan and measured peaks.
"""

import pyarrow as pa

from experiments.metaproteomics_explorations.reinjection_screen import (
    ScreenSettings,
)
from experiments.metaproteomics_explorations.validation import require as _require


def settings(inputs: dict) -> ScreenSettings:
    """Read digestion, modification and mass-tolerance settings for the comparison.

    Parameters
    ----------
    inputs : dict
        Search workflow values under ``settings.workflow``.

    Returns
    -------
    ScreenSettings
        Peptide lengths, missed cleavages and mass tolerances. Unsupported
        digestion or modification rules raise an error.
    """
    values = inputs["settings"]["workflow"]
    expected = {
        "msfragger.precursor_mass_units": "1",
        "msfragger.fragment_mass_units": "1",
        "msfragger.fragment_ion_series": "b,y",
        "msfragger.max_fragment_charge": "2",
        "msfragger.isotope_error": "0/1/2/3",
        "msfragger.num_enzyme_termini": "2",
        "msfragger.search_enzyme_cut_1": "KR",
        "msfragger.search_enzyme_nocut_1": "",
        "msfragger.search_enzyme_sense_1": "C",
        "msfragger.search_enzyme_cut_2": "",
        "msfragger.clip_nTerm_M": "true",
        "msfragger.calibrate_mass": "0",
        "msfragger.max_variable_mods_per_peptide": "3",
        "msfragger.override_charge": "false",
        "msfragger.misc.fragger.precursor-charge-lo": "1",
        "msfragger.misc.fragger.precursor-charge-hi": "4",
    }
    _require(
        not any((values[key] != value for key, value in expected.items())),
        "Search digestion or fragment settings are unsupported by this comparison",
    )
    _require(
        float(values["msfragger.precursor_mass_lower"]) == -float(values["msfragger.precursor_mass_upper"]),
        "Spectrum comparison requires symmetric precursor tolerances",
    )
    fixed = {
        parts[1].strip(): float(parts[0])
        for term in values["msfragger.table.fix-mods"].split(";")
        for parts in [term.strip().split(",")]
        if parts[2] == "true" and float(parts[0]) != 0
    }
    variable = {
        (float(parts[0]), parts[1], int(parts[3]))
        for term in values["msfragger.table.var-mods"].split(";")
        for parts in [term.strip().split(",")]
        if parts[2] == "true"
    }
    _require(
        fixed == {"C (cysteine)": 57.02146} and variable == {(15.9949, "M", 3), (42.0106, "[^", 1)},
        "Search modifications are unsupported by this comparison",
    )
    return ScreenSettings(
        precursor_ppm=float(values["msfragger.precursor_mass_upper"]),
        fragment_ppm=float(values["msfragger.fragment_mass_tolerance"]),
        isotope_min=min(map(int, values["msfragger.isotope_error"].split("/"))),
        isotope_max=max(map(int, values["msfragger.isotope_error"].split("/"))),
        min_length=int(values["msfragger.digest_min_length"]),
        max_length=int(values["msfragger.digest_max_length"]),
        min_mass=float(values["msfragger.misc.fragger.digest-mass-lo"]),
        max_mass=float(values["msfragger.misc.fragger.digest-mass-hi"]),
        missed_cleavages=int(values["msfragger.allowed_missed_cleavage_1"]),
        max_variable_mods=int(values["msfragger.max_variable_mods_per_peptide"]),
    )


OWNER_INPUT_SCHEMA = pa.schema(
    [
        ("owner", pa.int64()),
        ("mass", pa.float64()),
        ("run", pa.string()),
        ("prediction_row", pa.int64()),
        ("candidate_id", pa.string()),
        ("observation", pa.string()),
        ("fold_owners", pa.string()),
        ("peak_mz", pa.binary()),
        ("peak_intensity", pa.binary()),
    ]
)
