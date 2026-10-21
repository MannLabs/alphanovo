"""Decide whether allowed residue substitutions can connect two peptides.

Inputs are a source and target residue sequence, normalized so I and L are
equivalent. The search applies rules from ``mass_equivalent.build_swap_table``
without limiting the number of substitutions. For example, N can become GG;
optional D-to-N and E-to-Q rules apply only in that direction.

Instead of enumerating peptide strings, the search stores how many of each
residue a peptide contains. This preserves the exact answer to the substitution
question: the rule table permits every adjacent residue exchange, so residues
can always be moved together before a substitution and reordered afterward.
Each string-level substitution therefore has a corresponding count change, and
each permitted count change can be carried out on an actual string. Residue
order can be ignored for this question alone. Equal total mass is insufficient:
the counts must still be connected by a chain of allowed rules.

The search works forward from the source and backward from the target. Rules
preserve the sum of rounded residue masses, or decrease it for the directional
reversions. Since every residue has positive mass, only finitely many count
combinations fit within the source's mass bound. The output distinguishes a
proven connection, a proven absence of a connection, and a search interrupted
by its deadline. A connection does not establish spectrum compatibility: the
caller must check the final peptide's chemistry, precursor mass, length and
observed fragment evidence.
"""

import math
import time
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass

from alphanovo.utils.mass_equivalent import AA_MASS, build_swap_table
from alphanovo.utils.peptides import normalize_peptide_sequence


@dataclass(frozen=True)
class ReachabilityResult:
    """Report whether the source can reach the target through allowed rules.

    Attributes
    ----------
    status : str
        ``complete_hit`` proves a connection; ``complete_no_hit`` proves none
        exists in the allowed rule system; ``incomplete`` means the deadline
        stopped the search and no negative conclusion is justified.
    visited_states : int
        Number of recorded residue-count states across both search directions.
        A meeting state can be counted in both directions.
    rules : tuple[tuple[str, str], ...]
        Substitutions connecting the compositions for a hit. Residue-reordering
        steps are omitted, so anagrams can return a hit with no listed rules.
    reason : str
        Explanation for rejection or interruption; empty for a hit.
    """

    status: str
    visited_states: int
    rules: tuple[tuple[str, str], ...] = ()
    reason: str = ""


class CompositionReachability:
    """Find chains of allowed substitutions using residue counts as states.

    Parameters
    ----------
    allow_deamidation : bool
        Permit the package's directional D/E to N/Q transformations. Callers
        must additionally validate the corresponding final chemical forms.

    Notes
    -----
    Construction verifies that the rule table permits all adjacent exchanges
    and respects the nominal-mass bound needed by the count-based search.
    """

    def __init__(self, *, allow_deamidation: bool = False):
        self.alphabet = tuple(sorted(set(AA_MASS) - {"L"}))
        self.nominal_residue_masses = tuple(round(AA_MASS[aa]) for aa in self.alphabet)
        table = build_swap_table()
        for a in self.alphabet:
            for b in self.alphabet:
                if a != b and b + a not in table.get(a + b, ()):
                    raise ValueError("Package no longer supports the exact composition quotient")
        rules = {}
        for original, replacements in sorted(table.items()):
            for replacement in replacements:
                directional = (original, replacement) in {("D", "N"), ("E", "Q")}
                if directional and not allow_deamidation:
                    continue
                left, right = self.composition(original), self.composition(replacement)
                if left == right:
                    continue
                original_nominal_mass, replacement_nominal_mass = self.nominal_mass(left), self.nominal_mass(right)
                if replacement_nominal_mass > original_nominal_mass or (
                    not directional and replacement_nominal_mass != original_nominal_mass
                ):
                    raise ValueError("Package rules do not preserve the positive nominal-mass bound")
                rules.setdefault((left, right), (original, replacement))
        self.rules = tuple((left, right, label) for (left, right), label in sorted(rules.items()))
        self.allow_deamidation = allow_deamidation

    def composition(self, sequence: str) -> tuple[int, ...]:
        """Count each residue in alphabet order after validating and normalizing."""
        normalized = normalize_peptide_sequence(sequence)
        if not normalized or set(normalized) - set(self.alphabet):
            raise ValueError("Rewrite inputs must be nonempty standard-amino-acid sequences")
        counts = Counter(normalized)
        return tuple(counts[aa] for aa in self.alphabet)

    def nominal_mass(self, state: tuple[int, ...]) -> int:
        """Sum rounded residue masses to bound search states, not chemical mass."""
        return sum(n * mass for n, mass in zip(state, self.nominal_residue_masses, strict=True))

    def _neighbors(
        self, state: tuple[int, ...], visited_compositions: dict, max_nominal_mass: int, *, reverse: bool
    ) -> Iterator[tuple[tuple[int, ...], tuple[str, str]]]:
        for left, right, label in self.rules:
            consumed, produced = (right, left) if reverse else (left, right)
            if any(n < needed for n, needed in zip(state, consumed, strict=True)):
                continue
            neighbor = tuple(n - a + b for n, a, b in zip(state, consumed, produced, strict=True))
            if neighbor not in visited_compositions and self.nominal_mass(neighbor) <= max_nominal_mass:
                yield neighbor, label

    @staticmethod
    def _trace_rules(state: tuple[int, ...], predecessors: dict) -> list[tuple[str, str]]:
        rules = []
        while predecessors[state] is not None:
            state, step = predecessors[state]
            rules.append(step)
        return rules

    def compare(self, source: str, target: str, *, deadline: float | None = None) -> ReachabilityResult:
        """Search from both peptides for a connecting chain of allowed rules.

        Parameters
        ----------
        source, target : str
            Standard residue strings; intermediate states are not filtered by
            final fragment, precursor, or peptide-length constraints.
        deadline : float | None
            Absolute ``time.monotonic()`` deadline. Interrupted traversals are
            incomplete, never negative. None imposes no runtime limit.

        Returns
        -------
        ReachabilityResult
            A hit with connecting composition changes, a proven no-hit, or an
            incomplete search. A no-hit follows either from incompatible nominal
            masses or from exhausting a search frontier without a connection.
        """
        if deadline is not None and not math.isfinite(deadline):
            raise ValueError("Deadline must be finite")
        source_counts, target_counts = self.composition(source), self.composition(target)
        max_nominal_mass = self.nominal_mass(source_counts)
        if self.nominal_mass(target_counts) > max_nominal_mass or (
            not self.allow_deamidation and self.nominal_mass(target_counts) != max_nominal_mass
        ):
            return ReachabilityResult("complete_no_hit", 0, reason="nominal_mass_invariant")
        if source_counts == target_counts:
            return ReachabilityResult("complete_hit", 1)
        forward_predecessors, backward_predecessors = {source_counts: None}, {target_counts: None}
        forward_frontier, backward_frontier = {source_counts}, {target_counts}
        while forward_frontier and backward_frontier:
            reverse = len(backward_frontier) < len(forward_frontier)
            current = backward_frontier if reverse else forward_frontier
            current_predecessors, opposite_predecessors = (
                (backward_predecessors, forward_predecessors)
                if reverse
                else (forward_predecessors, backward_predecessors)
            )
            next_frontier = set()
            for state in sorted(current):
                if deadline is not None and time.monotonic() >= deadline:
                    return ReachabilityResult(
                        "incomplete", len(forward_predecessors) + len(backward_predecessors), reason="deadline"
                    )
                for neighbor, label in self._neighbors(state, current_predecessors, max_nominal_mass, reverse=reverse):
                    current_predecessors[neighbor] = (state, label)
                    if neighbor in opposite_predecessors:
                        source_rules = self._trace_rules(neighbor, forward_predecessors)
                        target_rules = self._trace_rules(neighbor, backward_predecessors)
                        return ReachabilityResult(
                            "complete_hit",
                            len(forward_predecessors) + len(backward_predecessors),
                            tuple(reversed(source_rules)) + tuple(target_rules),
                        )
                    next_frontier.add(neighbor)
            if reverse:
                backward_frontier = next_frontier
            else:
                forward_frontier = next_frontier
        return ReachabilityResult(
            "complete_no_hit", len(forward_predecessors) + len(backward_predecessors), reason="component_exhausted"
        )
