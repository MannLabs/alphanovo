"""Mask scheduling for MaskGIT training."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import torch

_SCHEDULE_REGISTRY: dict[str, type[MaskSchedule]] = {}


def register_schedule(name: str) -> Callable[[Any], Any]:
    """Decorator to register a mask schedule by name."""

    def wrapper(cls: type[MaskSchedule]) -> type[MaskSchedule]:
        _SCHEDULE_REGISTRY[name] = cls
        return cls

    return wrapper


def get_mask_schedule(name: str) -> MaskSchedule:
    """Instantiate a mask schedule by name.

    Parameters
    ----------
    name : str
        Registered schedule name (e.g. ``"cosine"``).

    Returns
    -------
    MaskSchedule
        The schedule instance.

    Raises
    ------
    KeyError
        If the name is not registered.
    """
    if name not in _SCHEDULE_REGISTRY:
        available = sorted(_SCHEDULE_REGISTRY)
        raise KeyError(f"Unknown mask schedule '{name}'. Available: {available}")
    return _SCHEDULE_REGISTRY[name]()


class MaskSchedule(ABC):
    """Base class for MaskGIT mask ratio schedules."""

    @abstractmethod
    def sample_mask_ratio(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Sample a mask ratio per sample.

        Parameters
        ----------
        batch_size : int
            Number of samples.
        device : torch.device
            Device for the output tensor.

        Returns
        -------
        torch.Tensor
            Mask ratios of shape ``(batch_size,)`` in ``[min_ratio, max_ratio]``.
        """

    def create_mask(
        self,
        tokens: torch.Tensor,
        special_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Create a boolean mask for a batch of token sequences.

        Samples a mask ratio per sample, then randomly selects that fraction
        of non-special tokens to mask. Special tokens (pad, cls, eos, etc.)
        are never masked.

        Parameters
        ----------
        tokens : torch.Tensor
            Token IDs of shape ``(B, L)``.
        special_token_ids : torch.Tensor
            1-D tensor of token IDs that must never be masked.

        Returns
        -------
        torch.Tensor
            Boolean mask of shape ``(B, L)``, ``True`` = masked.
        """
        batch_size, seq_len = tokens.shape
        mask_ratios = self.sample_mask_ratio(batch_size, tokens.device)

        eligible = ~torch.isin(tokens, special_token_ids)
        rand = torch.rand_like(tokens, dtype=torch.float)
        rand[~eligible] = 2.0

        thresholds = mask_ratios.unsqueeze(1).expand(-1, seq_len)
        mask = (rand < thresholds) & eligible
        # Ensure at least 1 eligible token is masked per sample
        n_masked = mask.sum(dim=1)
        for i in torch.where(n_masked == 0)[0]:
            eligible_idx = eligible[i].nonzero(as_tuple=True)[0]
            if len(eligible_idx) > 0:
                mask[i, eligible_idx[torch.randint(len(eligible_idx), (1,))]] = True
        return mask

    def unmask_schedule(self, t: float) -> float:
        """Fraction of remaining masked tokens to unmask at step ``t``.

        Used during inference to determine how many tokens to reveal per
        iteration.

        Parameters
        ----------
        t : float
            Progress through decoding in ``[0, 1]``.

        Returns
        -------
        float
            Fraction of tokens that should be unmasked by step ``t``.
        """
        return self._gamma(t)

    @abstractmethod
    def _gamma(self, t: float) -> float:
        """Cumulative unmasking fraction at progress ``t``."""


@register_schedule("cosine")
class CosineMaskSchedule(MaskSchedule):
    """Standard MaskGIT cosine schedule.

    Mask ratio is sampled as ``arccos(U(0,1)) * 2/pi`` per sample, producing
    a distribution biased toward higher mask ratios (harder predictions).

    The unmasking schedule follows ``cos(pi * t / 2)``, unmasking more tokens
    in later iterations.
    """

    def sample_mask_ratio(self, batch_size: int, device: torch.device) -> torch.Tensor:
        u = torch.rand(batch_size, device=device)
        ratios = torch.acos(u) * (2.0 / math.pi)
        # 10% of samples get fully masked (ratio=1.0) to train for
        # inference iteration 1 where all positions start masked
        fully_masked = torch.rand(batch_size, device=device) < 0.1
        ratios[fully_masked] = 1.0
        return ratios

    def _gamma(self, t: float) -> float:
        return math.cos(math.pi * t / 2.0)
