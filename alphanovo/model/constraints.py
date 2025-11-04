"""Custom generation constraints for peptide sequencing.

This module provides HuggingFace-compatible LogitsProcessors that implement
Casanovo-style constraints for peptide de novo sequencing, including:
- Precursor mass/m/z tolerance checking
- N-terminal modification validation
- Minimum peptide length enforcement
- Mean logits beam scoring

Note: Constraints are enforced through LogitsProcessors (which mask invalid tokens
by setting their scores to -inf) rather than StoppingCriteria. This approach is
more efficient as it prevents invalid sequences from being explored in the first place.
"""

import torch
from alphabase.constants.atom import MASS_ISOTOPE
from transformers import LogitsProcessor, StoppingCriteria
from transformers.generation.beam_search import BeamSearchScorer

from alphanovo.tokenizers import Alphabet


class PrecursorMassLogitsProcessor(LogitsProcessor):  # type: ignore[unsupported-base]
    """
    Constrains generation by setting logits to -inf for tokens that would
    cause the peptide mass to exceed the precursor m/z tolerance.

    This processor checks during each generation step whether adding each
    possible amino acid would exceed the precursor mass tolerance (accounting
    for isotope errors and negative mass amino acids).

    Parameters
    ----------
    precursors : torch.Tensor of shape (batch_size, 3)
        Precursor information: [mass, charge, m/z] for each spectrum.
    alphabet : Alphabet
        The tokenizer/alphabet for mass calculations.
    precursor_mass_tol : float
        Precursor mass tolerance in ppm.
    isotope_error_range : tuple[int, int]
        Range of isotope errors to consider (min, max).
    eos_token_id : int
        End-of-sequence token ID (never masked).
    """

    def __init__(  # Too many arguments
        self,
        precursors: torch.Tensor,
        alphabet: Alphabet,
        precursor_mass_tol: float,
        isotope_error_range: tuple[int, int],
        eos_token_id: int,
    ) -> None:
        self.precursors = precursors
        self.alphabet = alphabet
        self.precursor_mass_tol = precursor_mass_tol
        self.isotope_error_range = isotope_error_range
        self.eos_token_id = eos_token_id

        # Precompute minimum mass correction
        self.min_mass_correction = sum(self.alphabet.masses[aa] for aa in self.alphabet.aa_neg_mass[1:])

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        """
        Modify scores to -inf for amino acids that would exceed the precursor mass tolerance.

        Parameters
        ----------
        input_ids : torch.Tensor of shape (batch_size * num_beams, seq_len)
            Currently generated token IDs.
        scores : torch.Tensor of shape (batch_size * num_beams, vocab_size)
            Logits for the next token.

        Returns
        -------
        torch.Tensor
            Modified scores with invalid tokens masked to -inf.
        """
        device = scores.device
        base_batch_size = self.precursors.shape[0]
        batch_size_times_beams = input_ids.shape[0]
        num_beams = batch_size_times_beams // base_batch_size

        precursors_expanded = self.precursors.repeat_interleave(num_beams, dim=0).to(device)
        precursor_charges = precursors_expanded[:, 1]
        precursor_mzs = precursors_expanded[:, 2]

        current_mzs = self.alphabet.calc_mass_batch_from_tokens(input_ids, precursor_charges)
        float_dtype = current_mzs.dtype

        precursor_charges = precursor_charges.to(dtype=float_dtype)
        precursor_mzs = precursor_mzs.to(dtype=float_dtype)

        token_masses = self.alphabet.token_masses.to(device=device, dtype=current_mzs.dtype)
        min_mass_increase = token_masses + self.min_mass_correction

        # Hypothetical m/z if we were to add each token next (broadcasted over beams and vocab).
        hypothetical_mz = current_mzs[:, None] + min_mass_increase.unsqueeze(0) / precursor_charges[:, None]

        isotope_errors = torch.arange(
            self.isotope_error_range[0],
            self.isotope_error_range[1] + 1,
            device=device,
            dtype=current_mzs.dtype,
        )

                # Check if this would exceed tolerance for ALL isotope errors
                exceeds_for_all_isotopes = True
                for isotope in range(self.isotope_error_range[0], self.isotope_error_range[1] + 1):
                    target_mz = precursor_mz - isotope * MASS_ISOTOPE / charge
                    delta_mass_ppm = abs(((hypothetical_mz - target_mz) / precursor_mz) * 1e6)

        delta_mass_ppm = (hypothetical_mz[:, None, :] - target_mz[:, :, None]) / precursor_mzs[:, None, None] * 1e6

        mask = (delta_mass_ppm > self.precursor_mass_tol).all(dim=1)
        mask[:, self.eos_token_id] = False
        scores.masked_fill_(mask, float("-inf"))

        return scores


class PadTokenLogitsProcessor(LogitsProcessor):  # type: ignore[unsupported-base]
    """Prevent generation of the padding token."""

    def __init__(self, pad_token_id: int, eos_token_id: int) -> None:
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor, **kwargs) -> bool:
        """
        Check if all sequences in the batch have finished generation.

        Parameters
        ----------
        input_ids : torch.Tensor of shape (batch_size * num_beams, seq_len)
            Currently generated token IDs.
        scores : torch.Tensor of shape (batch_size * num_beams, vocab_size)
            Logits for the next token (unused here).

        Returns
        -------
        bool
            True if all sequences should stop, False otherwise.
        """
        # This is primarily handled by EOS token, so we return False
        # to let generation continue. The actual constraint enforcement
        # happens in the LogitsProcessor.
        return False

    def _has_invalid_n_term_mods(self, seq: torch.Tensor) -> bool:
        """
        Check if sequence has invalid N-terminal modifications.

        Parameters
        ----------
        seq : torch.Tensor of shape (seq_len,)
            Token sequence to check.

        Returns
        -------
        bool
            True if sequence has invalid N-terminal modifications.
        """
        device = seq.device
        self.n_term = self.n_term.to(device)

        # Check for multiple consecutive N-term mods
        if len(seq) > 1:
            for i in range(1, len(seq)):
                if i >= len(seq):
                    break
                if torch.isin(seq[i], self.n_term) and torch.isin(seq[i - 1], self.n_term):
                    return True

        # Check for internal N-term mods (should only be at position 0 or 1)
        # Position 0 might be CLS token, so N-term can be at position 0 or 1
        return bool(len(seq) > 2 and torch.isin(seq[2:], self.n_term).any())

    def _matches_precursor_mz(self, seq: torch.Tensor, precursor: torch.Tensor) -> bool:
        """
        Check if peptide mass matches precursor m/z within tolerance.

        Parameters
        ----------
        seq : torch.Tensor of shape (seq_len,)
            Token sequence to check.
        precursor : torch.Tensor of shape (3,)
            Precursor information [mass, charge, m/z].

        Returns
        -------
        bool
            True if sequence matches precursor m/z.
        """
        charge = precursor[1]
        precursor_mz = precursor[2]

        # Calculate peptide m/z
        calc_mz = self.alphabet.calc_mass_batch_from_tokens(seq.unsqueeze(0), charge.unsqueeze(0))[0]

        # Check against all isotope errors
        for isotope in range(self.isotope_error_range[0], self.isotope_error_range[1] + 1):
            target_mz = precursor_mz - isotope * MASS_ISOTOPE / charge
            delta_mass_ppm = abs(((calc_mz - target_mz) / precursor_mz) * 1e6)

            if delta_mass_ppm < self.precursor_mass_tol:
                return True

        return False


class NTerminalModificationLogitsProcessor(LogitsProcessor):  # type: ignore[unsupported-base]
    """
    Prevents invalid N-terminal modifications during generation.

    Rules:
    1. No multiple consecutive N-terminal modifications
    2. N-terminal modifications only at the beginning of the sequence

    Parameters
    ----------
    n_term_indices : torch.Tensor
        Indices of N-terminal modification tokens.
    bos_token_id : int
        Beginning-of-sequence token ID.
    """

    def __init__(self, n_term_indices: torch.Tensor, bos_token_id: int) -> None:
        self.possible_n_term_mod_tokens = n_term_indices
        self.bos_token_id = bos_token_id

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        """
        Mask out invalid N-terminal modification tokens.

        Parameters
        ----------
        input_ids : torch.Tensor of shape (batch_size * num_beams, seq_len)
            Currently generated token IDs.
        scores : torch.Tensor of shape (batch_size * num_beams, vocab_size)
            Logits for the next token.

        Returns
        -------
        torch.Tensor
            Modified scores with invalid N-term tokens masked to -inf.
        """
        possible_n_term_mod_tokens = self.possible_n_term_mod_tokens.to(device=scores.device)

        if possible_n_term_mod_tokens.numel() == 0:
            return scores

        seq_len = input_ids.size(1)

        if seq_len <= 1:
            return scores

        if seq_len > 2:
            scores[:, possible_n_term_mod_tokens] = float("-inf")
            return scores

        last_tokens = input_ids[:, -1]
        mask_rows = torch.isin(last_tokens, possible_n_term_mod_tokens)

        if mask_rows.any():
            n_term_scores = scores[:, possible_n_term_mod_tokens]
            n_term_scores = torch.where(
                mask_rows[:, None],
                torch.full_like(n_term_scores, float("-inf")),
                n_term_scores,
            )
            scores[:, possible_n_term_mod_tokens] = n_term_scores

        return scores


class MinimumLengthLogitsProcessor(LogitsProcessor):  # type: ignore[unsupported-base]
    """
    Prevents EOS token generation before minimum peptide length is reached.

    Parameters
    ----------
    min_length : int
        Minimum sequence length before EOS is allowed.
    eos_token_id : int
        End-of-sequence token ID.
    bos_token_id : int
        Beginning-of-sequence token ID (not counted in length).
    """

    def __init__(self, min_length: int, eos_token_id: int, bos_token_id: int) -> None:
        self.min_length = min_length
        self.eos_token_id = eos_token_id
        self.bos_token_id = bos_token_id

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        """
        Mask EOS token if minimum length not reached.

        Parameters
        ----------
        input_ids : torch.Tensor of shape (batch_size * num_beams, seq_len)
            Currently generated token IDs.
        scores : torch.Tensor of shape (batch_size * num_beams, vocab_size)
            Logits for the next token.

        Returns
        -------
        torch.Tensor
            Modified scores with EOS masked if length < min_length.
        """
        # Current length (excluding BOS token)
        cur_len = input_ids.shape[-1] - 1  # -1 for BOS token

        if cur_len < self.min_length:
            scores[:, self.eos_token_id] = float("-inf")

        return scores
