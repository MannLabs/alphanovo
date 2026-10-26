"""Adapt spectrum labels to Pyteomics syntax and AlphaBase annotations.

Numeric inputs retain the established candidates, stored masses and tolerance.
Names and UniMod identities use AlphaBase; explicit ``MassShift:`` tags retain
their supplied text and delta. Residue sites are one-based, with independent
terminal annotations at 0 and -1.
"""

import re

from alphabase.constants.modification import MOD_DF
from pyteomics.proforma import (
    GenericModification,
    MassModification,
    ProForma,
    ProFormaError,
    TagBase,
    UnimodModification,
)

from alphanovo.constants.constants import MODIFICATIONS
from alphanovo.peptides.annotations import (
    Modification,
    _modification_from_alphabase,
    modification_metadata,
    normalize_modification_site,
)

_MASS_SHIFT = r"[-+]?[0-9]*\.?[0-9]+"
_NTERM_MASS = re.compile(rf"^(?:\((?P<parenthesized>{_MASS_SHIFT})\)|(?P<bare>{_MASS_SHIFT}))")
_RESIDUE_MASS = re.compile(rf"(?P<residue>[A-Z])(?:\((?P<parenthesized>{_MASS_SHIFT})\)|(?P<bare>{_MASS_SHIFT}))")


NUMERIC_MODIFICATIONS: tuple[Modification, ...] = (
    *(_modification_from_alphabase(token.strip("[]"), delta) for token, delta in MODIFICATIONS.items()),
    Modification(residue="S", mass_shift=203.079, name="HexNAc@S"),
    Modification(residue="T", mass_shift=203.079, name="HexNAc@T"),
    Modification(residue=None, mass_shift=43.006, name="Carbamyl@Any_N-term", position=0),
)


def _matches_site(
    modification: Modification, residue: str | None, position: int, *, residue_is_c_terminal: bool = False
) -> bool:
    """Require residue identity and the declared terminal context."""
    if modification.residue is not None and residue != modification.residue:
        return False
    if modification.residue is not None and modification.position == -1:
        return residue_is_c_terminal
    if modification.position is None:
        return residue is not None
    return modification.position == position or (position == 0 and modification.position == 1)


def match_modification_mass(
    residue: str | None, mass_shift: float, position: int, *, residue_is_c_terminal: bool = False
) -> str | None:
    """Return the closest compatible numeric candidate within 0.01 Da inclusive.

    Parameters
    ----------
    residue : str | None
        Modified residue, or None for an independent terminal tag.
    mass_shift : float
        Modification delta in Daltons.
    position : int
        One-based residue index, 0 for N-term, or -1 for C-term.
    residue_is_c_terminal : bool
        Whether the residue is the peptide's final residue.

    Returns
    -------
    str | None
        Matching name, or None. Equal errors prefer a position-specific
        candidate, then the original candidate order.
    """
    matches = [
        mod
        for mod in NUMERIC_MODIFICATIONS
        if abs(mass_shift - mod.mass_shift) <= 0.01
        and _matches_site(mod, residue, position, residue_is_c_terminal=residue_is_c_terminal)
    ]
    return (
        min(matches, key=lambda mod: (abs(mass_shift - mod.mass_shift), mod.position is None)).name if matches else None
    )


def _named_modification(tag: TagBase, residue: str | None, position: int, *, residue_is_c_terminal: bool) -> str:
    """Look up identities without asking Pyteomics to load an ontology."""
    name = str(tag.value)
    if isinstance(tag, UnimodModification) and name.isdigit():
        names = set(MOD_DF.index[MOD_DF["unimod_id"] == int(name)])
    else:
        if name == "GlyGly":
            name = "GG"
        if name == "Ammonia-loss" and residue == "Q" and position == 0:
            name = "Gln->pyro-Glu"
        names = {
            name,
            f"{name}@{residue}",
            f"{name}@{residue}^Any_N-term",
            f"{name}@{residue}^Any_C-term",
            f"{name}@Anywhere",
        }
        if position == 0:
            names.update((f"{name}@Any_N-term", f"{name}@Protein_N-term"))
        elif position == -1:
            names.add(f"{name}@Any_C-term")
    # Keep the existing preference for declared vocabulary identities, then
    # catalogue order, without copying catalogue metadata into a second registry.
    candidates = dict.fromkeys([mod.name for mod in NUMERIC_MODIFICATIONS if mod.name in names])
    candidates.update(dict.fromkeys(MOD_DF.index.intersection(names, sort=False)))
    matches = [
        mod
        for mod in map(modification_metadata, candidates)
        if _matches_site(mod, residue, position, residue_is_c_terminal=residue_is_c_terminal)
    ]
    if not matches:
        raise ValueError(
            f"Unknown modifications or invalid sites: {tag!s} is not defined for residue {residue} at position {position}"
        )
    return min(matches, key=lambda mod: (mod.position != position, "Protein" in mod.name.partition("@")[2])).name


def _resolve_tag(tag: TagBase, residue: str | None, position: int, *, residue_is_c_terminal: bool) -> str:
    """Apply the same identity, numeric and literal rules at every site."""
    if not isinstance(tag, GenericModification | MassModification | UnimodModification):
        raise ValueError(f"Unsupported ProForma tag: {tag!s}")  # noqa: TRY004 - Tag types describe input syntax.
    value = str(tag.value)
    if value.startswith("MassShift:"):
        location = "Any_N-term" if position == 0 else ("Any_C-term" if position == -1 else residue)
        return value if "@" in value else f"{value}@{location}"
    if isinstance(tag, MassModification) or (isinstance(tag, GenericModification) and re.fullmatch(_MASS_SHIFT, value)):
        mass = float(value)
        name = match_modification_mass(residue, mass, position, residue_is_c_terminal=residue_is_c_terminal)
        if name is None:
            location = {0: "N-terminal", -1: "C-terminal"}.get(position)
            context = f"{location} modification" if location else f"modification at position {position}"
            raise ValueError(f"Unknown {context} with mass shift {mass}: no compatible candidate within 0.01 Da")
        return name
    return _named_modification(tag, residue, position, residue_is_c_terminal=residue_is_c_terminal)


def _validate_source_shape(source_shape: str) -> None:
    """Reject source constructs that Pyteomics can silently discard."""
    if source_shape.startswith(("[]-[]", "[][]")):
        raise ValueError("Repeated bracketed N-terminal tags cannot be represented by the ProForma parser")
    if re.search(r"-\[\].+", source_shape.removeprefix("[]-")):
        raise ValueError("Trailing content after a C-terminal tag would be discarded by the ProForma parser")
    if source_shape.count("(") != source_shape.count(")"):
        raise ValueError("Unbalanced parentheses outside modification tags")
    if not re.fullmatch(r"(?:\[\]-)?(?:[A-Z](?:\[\])*)*(?:-\[\])?", source_shape):
        raise ValueError("Unsupported syntax outside residue or terminal tags; check numeric spelling and delimiters")


def _normalize_numeric_labels(sequence: str) -> str:
    """Bracket external residue deltas without touching bracket contents."""
    parts = re.split(r"(\[|\])", sequence)
    depth = 0
    shape = []
    for index, part in enumerate(parts):
        if part == "[":
            if depth == 0:
                shape.append("[]")
            depth += 1
        elif part == "]":
            depth -= 1
            if depth < 0:
                raise ValueError("Unmatched closing modification bracket")
        elif depth == 0:
            parts[index] = _RESIDUE_MASS.sub(
                lambda match: f"{match['residue']}[{match['parenthesized'] or match['bare']}]", part
            )
            shape.append(_RESIDUE_MASS.sub(r"\g<residue>[]", part))
        elif "|" in part or "#" in part:
            raise ValueError(
                "Tag alternatives, metadata and localization groups cannot be represented in annotation columns"
            )
    if depth:
        raise ValueError("Unclosed modification bracket")
    if "[]" in sequence:
        raise ValueError("Empty modification tag")
    _validate_source_shape("".join(shape))
    return "".join(parts)


def parse_modified_sequence(sequence: str) -> tuple[str, list[str], list[int], int]:
    """Extract a residue sequence and validated AlphaBase annotations.

    Parameters
    ----------
    sequence : str
        Peptide with named or numeric ProForma tags, bare or parenthesized deltas.

    Returns
    -------
    tuple[str, list[str], list[int], int]
        Residue sequence, modification names, sites, and residue count.
        Residue-specific terminal annotations occupy the adjacent residue;
        independent terminal annotations occupy sites 0 and -1.

    Raises
    ------
    ValueError
        If syntax, chemistry or placement cannot be represented without loss.
    """
    sequence = sequence.strip()
    leading = []
    while match := _NTERM_MASS.match(sequence):
        leading.append(MassModification(match["parenthesized"] or match["bare"]))
        sequence = sequence[match.end() :]
    if leading and re.match(r"^-[A-Z]", sequence):
        sequence = sequence[1:]
    try:
        pf = ProForma.parse(_normalize_numeric_labels(sequence))
    except (ProFormaError, ValueError) as error:
        raise ValueError(f"Invalid sequence format: {sequence!r}: {error}") from error
    aa_sequence = "".join(residue for residue, _ in pf.sequence)
    if not aa_sequence:
        if sequence or leading:
            raise ValueError("Modification without a peptide")
        return "", [], [], 0
    tagged_sites = [(0, aa_sequence[0], leading + (pf.n_term or []))]
    tagged_sites.extend((site, residue, tags or []) for site, (residue, tags) in enumerate(pf.sequence, start=1))
    tagged_sites.append((-1, None, pf.c_term or []))
    mods, sites = [], []
    for position, residue, tags in tagged_sites:
        for tag in tags:
            name = _resolve_tag(tag, residue, position, residue_is_c_terminal=position == len(aa_sequence))
            site = position
            if position == 0 and name.partition("@")[2] not in {"Any_N-term", "Protein_N-term"}:
                site = 1
            if name.startswith("MassShift:"):
                site = normalize_modification_site(aa_sequence, name, site)
            mods.append(name)
            sites.append(site)
    return aa_sequence, mods, sites, len(aa_sequence)
