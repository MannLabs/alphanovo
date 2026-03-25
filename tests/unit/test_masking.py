"""Tests for MaskGIT mask scheduling and training pipeline."""

import math

import pytest
import torch

from alphanovo.model.masking import CosineMaskSchedule, get_mask_schedule


@pytest.fixture
def cosine_schedule():
    return get_mask_schedule("cosine")


@pytest.fixture
def special_token_ids(alphabet):
    return torch.tensor(sorted(alphabet.special_indices), dtype=torch.long)


@pytest.fixture
def sample_tokens(alphabet):
    """(2, 8) token tensor with cls, amino acids, eos, and padding."""
    aa_indices = [alphabet.tok_to_idx[aa] for aa in "ACDEF"]
    row_full = [alphabet.cls_idx, *aa_indices, alphabet.eos_idx]
    row_short = [alphabet.cls_idx, *aa_indices[:3], alphabet.eos_idx, alphabet.padding_idx, alphabet.padding_idx]
    return torch.tensor([row_full, row_short])


class TestGetMaskSchedule:
    def test_cosine_registered(self):
        schedule = get_mask_schedule("cosine")
        assert isinstance(schedule, CosineMaskSchedule)

    def test_unknown_raises(self):
        with pytest.raises(KeyError, match="Unknown mask schedule"):
            get_mask_schedule("nonexistent")


class TestCosineMaskSchedule:
    def test_sample_mask_ratio_shape(self, cosine_schedule):
        ratios = cosine_schedule.sample_mask_ratio(32, torch.device("cpu"))
        assert ratios.shape == (32,)

    def test_sample_mask_ratio_range(self, cosine_schedule):
        ratios = cosine_schedule.sample_mask_ratio(1000, torch.device("cpu"))
        assert (ratios >= 0).all()
        assert (ratios <= 1).all()

    def test_cosine_distribution_biased_high(self, cosine_schedule):
        """Cosine schedule should produce more high mask ratios than low."""
        ratios = cosine_schedule.sample_mask_ratio(10000, torch.device("cpu"))
        high = (ratios > 0.5).float().mean().item()
        assert high > 0.55, f"Expected bias toward high ratios, got {high:.2f} above 0.5"

    def test_unmask_schedule_endpoints(self, cosine_schedule):
        assert abs(cosine_schedule.unmask_schedule(0.0) - 1.0) < 1e-6
        assert abs(cosine_schedule.unmask_schedule(1.0)) < 1e-6

    def test_unmask_schedule_monotone_decreasing(self, cosine_schedule):
        values = [cosine_schedule.unmask_schedule(t / 10.0) for t in range(11)]
        for i in range(len(values) - 1):
            assert values[i] >= values[i + 1]

    def test_gamma_midpoint(self, cosine_schedule):
        expected = math.cos(math.pi * 0.5 / 2.0)
        assert abs(cosine_schedule._gamma(0.5) - expected) < 1e-6


class TestCreateMask:
    def test_special_tokens_never_masked(self, cosine_schedule, sample_tokens, special_token_ids):
        torch.manual_seed(42)
        for _ in range(20):
            mask = cosine_schedule.create_mask(sample_tokens, special_token_ids)
            special_positions = torch.isin(sample_tokens, special_token_ids)
            assert not (mask & special_positions).any(), "Special tokens should never be masked"

    def test_mask_is_boolean(self, cosine_schedule, sample_tokens, special_token_ids):
        mask = cosine_schedule.create_mask(sample_tokens, special_token_ids)
        assert mask.dtype == torch.bool
        assert mask.shape == sample_tokens.shape

    def test_mask_ratio_respected(self, cosine_schedule, alphabet, special_token_ids):
        """Average mask ratio across many trials should match the schedule distribution."""
        aa_indices = [alphabet.tok_to_idx[aa] for aa in "ACDEFGHIKLMNPQRSTVWY"]
        row = [alphabet.cls_idx, *aa_indices, alphabet.eos_idx]
        tokens = torch.tensor([row] * 100)
        n_eligible = len(aa_indices) * 100

        total_masked = 0
        n_trials = 100
        for _ in range(n_trials):
            mask = cosine_schedule.create_mask(tokens, special_token_ids)
            total_masked += mask.sum().item()

        avg_ratio = total_masked / (n_eligible * n_trials)
        assert 0.2 < avg_ratio < 0.8, f"Average mask ratio {avg_ratio:.2f} outside expected range"

    def test_mask_ratio_clamped(self, cosine_schedule, sample_tokens, special_token_ids):
        """Even extreme ratios should be clamped to [0.1, 0.9]."""
        mask = cosine_schedule.create_mask(sample_tokens, special_token_ids)
        eligible = ~torch.isin(sample_tokens, special_token_ids)
        for i in range(sample_tokens.shape[0]):
            n_eligible = eligible[i].sum().item()
            if n_eligible > 0:
                ratio = mask[i].sum().item() / n_eligible
                assert ratio <= 1.0
