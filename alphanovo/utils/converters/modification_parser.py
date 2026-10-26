"""Parse peptide modifications using shared residue masses and terminal constraints.

Residue-specific terminal modifications replace the first or last residue;
independent terminal deltas occupy sites 0 and -1. Named ProForma tags and
numeric deltas use the same modification vocabulary and site rules.
"""

import logging
import re
from dataclasses import dataclass
from typing import ClassVar

from pyteomics.proforma import GenericModification, ProForma, ProFormaError, TagBase

from alphanovo.constants.constants import MODIFICATIONS

logger = logging.getLogger(__name__)

# Bracketed numeric and named tags require the ProForma parser.
PROFORMA_TAG_PATTERN = re.compile(r"\[[^\[\]]+\]")

_MASS_SHIFT = r"[-+]?[0-9]*\.?[0-9]+"
NTERM_MASS_PATTERN = re.compile(rf"^(?P<delta>{_MASS_SHIFT})")
RESIDUE_MASS_PATTERN = re.compile(rf"(?P<residue>[A-Z])(?P<delta>{_MASS_SHIFT})?")


@dataclass
class Modification:
    """
    Class representing a peptide modification with its properties.

    Parameters
    ----------
    residue : str, optional
        The amino acid residue that is modified
    mass_shift : float
        The mass shift caused by the modification
    name : str
        The name of the modification
    position : int, optional
        The position of the modification in the peptide sequence
    """

    residue: str | None
    mass_shift: float
    name: str
    position: int | None = None


class ModificationConfig:
    """
    Configuration class for allowed modifications.

    Attributes
    ----------
    MASS_TOLERANCE : float
        Mass tolerance in Daltons for matching modifications
    ALLOWED_MODIFICATIONS : tuple of Modification
        List of allowed modifications with their properties
    """

    MASS_TOLERANCE = 0.01  # Mass tolerance in Daltons

    ALLOWED_MODIFICATIONS: ClassVar[tuple[Modification, ...]]  # populated below from the alphabet

    # Recognize additional input modifications without changing the model vocabulary.
    ADDITIONAL_MODIFICATIONS: ClassVar[tuple[Modification, ...]] = (
        Modification(residue=None, mass_shift=43.006, name="Carbamyl@Any_N-term", position=0),
    )

    PROFORMA_NTERM_MAP: ClassVar[dict[str, dict[str, str]]] = {
        "Ammonia-loss": {
            "name": "Gln->pyro-Glu@Q^Any_N-term",
            "residue": "Q",
        }
    }


def _modification_from_token(name: str, delta: float) -> Modification:
    """Convert a ``Name@Site`` token and delta mass into a parser candidate.

    Residue sites apply at any position. Generic N- and C-terminal sites use
    positions 0 and -1; residue-specific terminal sites replace the first or
    last residue.
    """
    site = name.split("@", 1)[1]
    if "^" in site:
        position = 1 if site.endswith("N-term") else -1
        return Modification(residue=site.split("^", 1)[0], mass_shift=delta, name=name, position=position)
    if site.endswith("N-term"):
        return Modification(residue=None, mass_shift=delta, name=name, position=0)
    if site.endswith("C-term"):
        return Modification(residue=None, mass_shift=delta, name=name, position=-1)
    return Modification(residue=site, mass_shift=delta, name=name)


def _alphabet_modifications() -> tuple[Modification, ...]:
    """Retain every declared name, including distinct isobaric annotations."""
    candidates = tuple(_modification_from_token(token.strip("[]"), delta) for token, delta in MODIFICATIONS.items())
    assert len(candidates) == len(MODIFICATIONS)
    assert len({candidate.name for candidate in candidates}) == len(candidates)
    return candidates


ModificationConfig.ALLOWED_MODIFICATIONS = _alphabet_modifications() + ModificationConfig.ADDITIONAL_MODIFICATIONS


class ModificationParser:
    """Class for parsing and validating peptide modifications."""

    @staticmethod
    def _tag_mass_shift(tag: TagBase) -> float | None:
        """Return a numeric ProForma mass delta, or None for a named tag."""
        value = tag.value
        if isinstance(value, int | float):
            return float(value)
        if isinstance(tag, GenericModification) and isinstance(value, str) and re.fullmatch(_MASS_SHIFT, value):
            return float(value)
        return None

    @staticmethod
    def _tag_name(tag: TagBase) -> str:
        """Return a named ProForma tag's resolved name."""
        if isinstance(tag, GenericModification):
            return str(tag.value)
        return tag.name

    @staticmethod
    def _matches_site(
        modification: Modification, residue: str | None, position: int, *, residue_is_c_terminal: bool = False
    ) -> bool:
        """Require residue identity and the declared terminal context."""
        if modification.residue is not None and residue != modification.residue:
            return False
        if modification.residue is not None and modification.position == -1:
            return residue_is_c_terminal
        return (
            modification.position is None
            or modification.position == position
            or (position == 0 and modification.position == 1)
        )

    @staticmethod
    def _named_modification(
        tag_name: str, residue: str | None, position: int, *, residue_is_c_terminal: bool = False
    ) -> str | None:
        """Resolve names with the same site constraints as numeric mass deltas."""
        names = {
            tag_name,
            f"{tag_name}@{residue}",
            f"{tag_name}@{residue}^Any_N-term",
            f"{tag_name}@{residue}^Any_C-term",
        }
        if position == 0:
            names.update((f"{tag_name}@Any_N-term", f"{tag_name}@Protein_N-term"))
        elif position == -1:
            names.add(f"{tag_name}@Any_C-term")
        matches = [
            mod
            for mod in ModificationConfig.ALLOWED_MODIFICATIONS
            if mod.name in names
            and ModificationParser._matches_site(mod, residue, position, residue_is_c_terminal=residue_is_c_terminal)
        ]
        if not matches:
            return None
        return min(matches, key=lambda mod: mod.position != position).name

    @staticmethod
    def _nterm_mod_site(modification: str) -> int:
        """Attach residue tokens to the first residue rather than adding a token."""
        site = modification.split("@", 1)[1]
        return 0 if site in {"Any_N-term", "Protein_N-term"} else 1

    @staticmethod
    def _residue_tag_mod(tag: TagBase, residue: str, position: int, *, residue_is_c_terminal: bool) -> str:
        """Resolve a named or numeric ProForma tag attached to a residue."""
        mass_shift = ModificationParser._tag_mass_shift(tag)
        if mass_shift is None:
            tag_name = ModificationParser._tag_name(tag)
            return (
                ModificationParser._named_modification(
                    tag_name, residue, position, residue_is_c_terminal=residue_is_c_terminal
                )
                or f"{tag_name}@{residue}"
            )
        mod_name = ModificationParser.get_modification_name(
            residue, mass_shift, position, residue_is_c_terminal=residue_is_c_terminal
        )
        if not mod_name:
            raise ValueError(f"Unknown modification at position {position} with mass shift {mass_shift}")
        return mod_name

    @staticmethod
    def _nterm_tag_mod(tag: TagBase, first_residue: str | None) -> str:
        """Resolve an N-terminal ProForma tag against the first residue."""
        mass_shift = ModificationParser._tag_mass_shift(tag)
        if mass_shift is None:
            tag_name = ModificationParser._tag_name(tag)
            mapped_mod = ModificationConfig.PROFORMA_NTERM_MAP.get(tag_name)
            if mapped_mod and mapped_mod["residue"] == first_residue:
                return mapped_mod["name"]
            return ModificationParser._named_modification(tag_name, first_residue, 0) or f"{tag_name}@Any_N-term"
        mod_name = ModificationParser.get_modification_name(first_residue, mass_shift, 0)
        if not mod_name:
            raise ValueError(f"Unknown N-terminal modification with mass shift {mass_shift}")
        return mod_name

    @staticmethod
    def _cterm_tag_mod(tag: TagBase) -> str:
        """Resolve a C-terminal ProForma tag."""
        mass_shift = ModificationParser._tag_mass_shift(tag)
        if mass_shift is None:
            name = ModificationParser._tag_name(tag)
            return ModificationParser._named_modification(name, None, -1) or f"{name}@Any_C-term"
        mod_name = ModificationParser.get_modification_name(None, mass_shift, -1)
        if not mod_name:
            raise ValueError(f"Unknown C-terminal modification with mass shift {mass_shift}")
        return mod_name

    @staticmethod
    def _parse_proforma(seq: str) -> tuple[str, list[str], list[int]] | None:
        """Parse bracketed mass deltas or names using the shared vocabulary."""
        try:
            pf = ProForma.parse(seq)
        except (ProFormaError, ValueError, AttributeError, TypeError) as proforma_err:
            logger.debug(f"ProForma parsing failed for {seq!r}: {proforma_err}. Falling back to numeric parser.")
            return None

        aa_sequence = "".join(aa for aa, _ in pf.sequence)
        mods: list[str] = []
        mod_sites: list[int] = []
        first_residue = pf.sequence[0][0] if pf.sequence else None
        for tag in pf.n_term or ():
            mod_name = ModificationParser._nterm_tag_mod(tag, first_residue)
            mods.append(mod_name)
            mod_sites.append(ModificationParser._nterm_mod_site(mod_name))

        for position, (residue, tags) in enumerate(pf.sequence, start=1):
            for tag in tags or ():
                mods.append(
                    ModificationParser._residue_tag_mod(
                        tag, residue, position, residue_is_c_terminal=position == len(aa_sequence)
                    )
                )
                mod_sites.append(position)

        for tag in pf.c_term or ():
            mods.append(ModificationParser._cterm_tag_mod(tag))
            mod_sites.append(-1)

        allowed_mod_names = {mod.name for mod in ModificationConfig.ALLOWED_MODIFICATIONS}
        unknown_mods = sorted(set(mods) - allowed_mod_names)
        if unknown_mods:
            raise ValueError(f"Unknown modifications in {seq!r}: {unknown_mods}")
        return aa_sequence, mods, mod_sites

    @staticmethod
    def _parse_numeric(sequence: str) -> tuple[str, list[str], list[int], int]:
        """Parse bare mass deltas without changing residue count."""
        mods = []
        mod_sites = []

        max_expected_nterm_mods = 3
        for _ in range(max_expected_nterm_mods):
            nterm_match = NTERM_MASS_PATTERN.match(sequence)
            if not nterm_match:
                break
            mass_shift = float(nterm_match.group("delta"))
            remaining_sequence = sequence[nterm_match.end() :]
            if re.match(r"^-[A-Z]", remaining_sequence):
                remaining_sequence = remaining_sequence[1:]
            first_residue = remaining_sequence[0] if remaining_sequence else None
            mod_name = ModificationParser.get_modification_name(first_residue, mass_shift, 0)
            if not mod_name:
                raise ValueError(f"Unknown N-terminal modification with mass shift {mass_shift}")
            mods.append(mod_name)
            mod_sites.append(ModificationParser._nterm_mod_site(mod_name))
            sequence = remaining_sequence

        aa_sequence = ""
        position = 1
        idx = 0
        while idx < len(sequence):
            match = RESIDUE_MASS_PATTERN.match(sequence, idx)
            if not match:
                raise ValueError(f"Invalid sequence format at position {position}: {sequence[idx:]}")

            residue = match.group("residue")
            mod_mass_str = match.group("delta")
            aa_sequence += residue

            if mod_mass_str:
                mass_shift = float(mod_mass_str)
                mod_name = ModificationParser.get_modification_name(
                    residue, mass_shift, position, residue_is_c_terminal=match.end() == len(sequence)
                )
                if not mod_name:
                    raise ValueError(f"Unknown modification at position {position} with mass shift {mass_shift}")
                mods.append(mod_name)
                mod_sites.append(position)

            position += 1
            idx = match.end()

        return aa_sequence, mods, mod_sites, position - 1

    @staticmethod
    def get_modification_name(
        residue: str | None, mass_shift: float, position: int, *, residue_is_c_terminal: bool = False
    ) -> str | None:
        """Get the closest compatible modification within the mass tolerance.

        Parameters
        ----------
        residue : str | None
            Modified residue, or None for a residue-independent terminal tag.
        mass_shift : float
            Modification mass delta in Daltons.
        position : int
            One-based residue index, 0 for an N-terminal tag, or -1 for a C-terminal tag.
        residue_is_c_terminal : bool
            Whether the residue is the peptide's final residue. Required to resolve
            residue-specific C-terminal modifications from a numeric mass delta.

        Returns
        -------
        str | None
            Closest modification name, or None if no compatible candidate exists.
            Equal mass errors prefer a position-specific candidate.
        """
        matches = [
            mod
            for mod in ModificationConfig.ALLOWED_MODIFICATIONS
            if abs(mass_shift - mod.mass_shift) <= ModificationConfig.MASS_TOLERANCE
            and ModificationParser._matches_site(mod, residue, position, residue_is_c_terminal=residue_is_c_terminal)
        ]
        if not matches:
            return None
        return min(matches, key=lambda mod: (abs(mass_shift - mod.mass_shift), mod.position is None)).name

    @staticmethod
    def parse_modifications(
        sequence: str,
    ) -> tuple[str, list[str], list[int], int]:
        """Extract the unmodified sequence and modification annotations.

        Parameters
        ----------
        sequence : str
            Peptide with named ProForma tags or numeric modification mass deltas.

        Returns
        -------
        tuple[str, list[str], list[int], int]
            Residue sequence, modification names, sites, and residue count.
            Residue-specific N-terminal modifications occupy site 1; independent
            N-terminal modifications occupy site 0.

        Raises
        ------
        ValueError
            If the notation or modification mass delta is unrecognized.
        """
        sequence = sequence.strip()
        if PROFORMA_TAG_PATTERN.search(sequence):
            proforma_result = ModificationParser._parse_proforma(sequence)
            if proforma_result:
                aa_sequence, mods, mod_sites = proforma_result
                return aa_sequence, mods, mod_sites, len(aa_sequence)

        return ModificationParser._parse_numeric(sequence)
