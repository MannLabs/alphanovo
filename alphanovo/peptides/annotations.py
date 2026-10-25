"""AlphaBase annotation metadata and peptide-site validation."""

import math
import re
from dataclasses import dataclass, replace
from functools import cache
from typing import Literal

from alphabase.constants.modification import MOD_DF

from alphanovo.constants.constants import AMINO_ACIDS, MODIFICATION_ALIASES

_LITERAL_MASS_SHIFT = re.compile(r"MassShift:[+-](?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")


def _literal_mass_shift(annotation: str) -> float | None:
    """Read a declared finite delta without assigning a chemical identity."""
    if not annotation.startswith("MassShift:"):
        return None
    name = annotation.partition("@")[0]
    try:
        mass = float(name.removeprefix("MassShift:"))
    except ValueError as error:
        raise ValueError(f"Invalid literal mass shift: {annotation!r}") from error
    if not math.isfinite(mass):
        raise ValueError(f"Nonfinite literal mass shift: {annotation!r}")
    if _LITERAL_MASS_SHIFT.fullmatch(name) is None:
        raise ValueError(f"Invalid literal mass shift: {annotation!r}")
    return mass


@dataclass(frozen=True)
class Modification:
    """Modification mass and its allowed residue/terminal placement.

    Parameters
    ----------
    residue : str | None
        Required residue, or None for a residue-independent terminal group.
    mass_shift : float
        Incremental monoisotopic delta in Da.
    name : str
        Complete AlphaBase annotation name.
    position : {-1, 0, 1} or None
        Terminal constraint: 0 for independent N-term, 1 for first residue,
        -1 for C-term/last residue, or None for any matching residue.
    kind : {"unimod", "alphabase", "mass_delta"}
        UniMod-identified chemistry, named AlphaBase chemistry without an
        accession, or a supplied numeric delta.
    unimod_id : int | None
        Accession for ``unimod`` annotations; otherwise None.
    mass_shift_text : str | None
        Original signed number for ``mass_delta`` annotations; otherwise None.
    """

    residue: str | None
    mass_shift: float
    name: str
    position: Literal[-1, 0, 1] | None = None
    kind: Literal["unimod", "alphabase", "mass_delta"] = "alphabase"
    unimod_id: int | None = None
    mass_shift_text: str | None = None


def _modification_from_alphabase(name: str, delta: float) -> Modification:
    """Read placement from an AlphaBase ``Name@Site`` annotation."""
    _, separator, site = name.partition("@")
    if not separator or not site:
        raise ValueError(f"Modification '{name}' requires @site")
    if "^" in site:
        residue, terminus = site.split("^", 1)
        if terminus not in {"Any_N-term", "Protein_N-term", "Any_C-term", "Protein_C-term"}:
            raise ValueError(f"Unknown modification site '{site}'")
        return Modification(residue, delta, name, 1 if terminus.endswith("N-term") else -1)
    if site in {"Any_N-term", "Protein_N-term"}:
        return Modification(None, delta, name, 0)
    if site in {"Any_C-term", "Protein_C-term"}:
        return Modification(None, delta, name, -1)
    if site == "Anywhere":
        return Modification(None, delta, name)
    if len(site) != 1 or not site.isupper():
        raise ValueError(f"Unknown modification site '{site}'")
    return Modification(site, delta, name)


def modification_metadata(name: str) -> Modification:
    """Return catalogue metadata or the declared literal delta.

    Parameters
    ----------
    name : str
        Complete AlphaBase ``Name@Site`` annotation or literal ``MassShift``.

    Returns
    -------
    Modification
        Chemical identity, delta, composition, UniMod accession, and placement.

    Raises
    ------
    ValueError
        If chemistry cannot be resolved or the site syntax is invalid.
    """
    literal = _literal_mass_shift(name)
    if literal is not None:
        return _modification_from_alphabase(name, literal)
    catalogue_name = MODIFICATION_ALIASES.get(name, name)
    if catalogue_name not in MOD_DF.index:
        raise ValueError(f"Unknown modification '{name}'")
    row = MOD_DF.loc[catalogue_name]
    site = _modification_from_alphabase(name, float(row["mass"]))
    return Modification(
        site.residue, site.mass_shift, name, site.position, str(row["composition"]), int(row["unimod_id"])
    )


def normalize_modification_site(sequence: str, mod_name: str, site: int) -> int:
    """Normalize terminal aliases and validate a single annotation's placement.

    Parameters
    ----------
    sequence : str
        Unmodified residue sequence.
    mod_name : str
        AlphaBase annotation or explicit literal mass shift.
    site : int
        AlphaBase site: 0, -1, or a one-based residue index.

    Returns
    -------
    int
        Canonical AlphaBase site, with residue-terminal aliases on the residue.
    """
    modification = modification_metadata(mod_name)
    if modification.residue is None:
        if modification.position is None:
            if not 1 <= site <= len(sequence):
                raise ValueError(f"Modification '{mod_name}' requires a residue site")
            return site
        if site != modification.position:
            terminus = "N-terminal site 0" if modification.position == 0 else "C-terminal site -1"
            raise ValueError(f"Modification '{mod_name}' requires {terminus}")
    elif modification.position is not None:
        first_residue = modification.position == 1
        residue_site = 1 if first_residue else len(sequence)
        terminal_site = 0 if first_residue else -1
        if (
            site not in {terminal_site, residue_site}
            or not sequence
            or sequence[residue_site - 1] != modification.residue
        ):
            terminus = "first" if first_residue else "last"
            end = "N-terminus" if first_residue else "C-terminus"
            raise ValueError(
                f"Modification '{mod_name}' requires the {terminus} residue to be {modification.residue} at the {end}"
            )
        return residue_site
    elif site < 1 or site > len(sequence):
        raise ValueError(f"Modification '{mod_name}' does not match site {site}: outside peptide '{sequence}'")
    elif sequence[site - 1] != modification.residue:
        raise ValueError(
            f"Modification '{mod_name}' requires residue {modification.residue}; does not match site {site} of '{sequence}'"
        )
    return site


def peptide_annotations(sequence: str, mods: str, sites: str) -> list[tuple[str, int]]:
    """Read paired annotations without dropping repeated sites.

    Parameters
    ----------
    sequence : str
        Nonempty unmodified sequence of supported amino-acid residues.
    mods : str
        Semicolon-separated modification names in AlphaBase format.
    sites : str
        Semicolon-separated matching sites: 0 for N-terminal, -1 for C-terminal,
        and one-based residue positions.
    validate_terminal : bool
        Require residue-specific terminal annotations at their named terminus.
        Disable when encoding stored labels at their supplied residue sites.

    Returns
    -------
    list[tuple[str, int]]
        Supplied identities and normalized sites, in input order.

    Raises
    ------
    ValueError
        If the backbone, modification identities, or sites are invalid.
    """
    if not sequence or any(residue not in AMINO_ACIDS for residue in sequence):
        raise ValueError(f"Unresolved reference residue sequence {sequence!r}")
    if not mods and not sites:
        return []
    if not mods or not sites:
        raise ValueError("Modification names and sites must both be supplied")
    names, raw_sites = mods.split(";"), sites.split(";")
    if len(names) != len(raw_sites):
        raise ValueError("Modification/site count differs")
    return [
        (name, normalize_modification_site(sequence, name, int(site), validate_terminal=validate_terminal))
        for name, site in zip(names, raw_sites, strict=False)
    ]
