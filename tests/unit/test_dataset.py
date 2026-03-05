import numpy as np
import pytest
import torch

from alphanovo.dataset.collate import Collator, collate_ms1_tokens
from alphanovo.dataset.dataset import InMemoryDataset
from alphanovo.dataset.preprocessing import PreprocessingConfig
from alphanovo.dataset.spectra_utils import preprocess_ms1_peaks


def _create_dataloader(dataset, batch_size=32, *, shuffle=True, alphabet=None, include_rt=False):
    """Helper method to create a dataloader with standard parameters."""
    if alphabet is None:
        raise ValueError("Alphabet is required for creating dataloader")

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=Collator(alphabet, include_rt=include_rt),
    )


def _test_peaks_from_batch(dataloader, target_pattern, expected_spectrum) -> bool:
    """
    Helper method that tests peaks extracted directly from a batch.

    Parameters
    ----------
        dataloader: The DataLoader to iterate through
        target_pattern: The tokenized sequence pattern to find
        expected_spectrum: The expected spectrum to compare against

    Returns
    -------
        bool: Whether a matching sequence was found
    """
    for batch in dataloader:
        mzs_intensities = batch["spectra"]
        tokenized_sequence = batch["gt_tokens"]

        for seq_idx, sequence in enumerate(tokenized_sequence):
            pattern_length = min(len(target_pattern), len(sequence))

            if torch.all(sequence[:pattern_length] == target_pattern[:pattern_length]):
                spectrum = mzs_intensities[seq_idx].numpy()

                non_zero_mask = spectrum[:, 0] != 0
                actual_mzs = spectrum[non_zero_mask, 0]
                actual_intensities = spectrum[non_zero_mask, 1]

                np.testing.assert_allclose(
                    actual_mzs,
                    expected_spectrum[: len(actual_mzs), 0],
                    rtol=1e-4,
                    atol=1e-4,
                )
                np.testing.assert_allclose(
                    actual_intensities,
                    expected_spectrum[: len(actual_intensities), 1],
                    rtol=1e-4,
                    atol=1e-4,
                )

                return True

    return False


def test_tokenization_consistency(test_data) -> None:
    """Test that tokenization correctly handles sequences with modifications."""
    # Test VHKPHK
    batch = {
        "sequence": [test_data["vhkphk"]["sequence"]],
        "mod_sites": [test_data["vhkphk"]["mod_sites"]],
        "mods": [test_data["vhkphk"]["mods"]],
    }

    result = test_data["batch_converter"].process_batch(batch)
    labels, tokenized = result

    assert labels[0] == test_data["vhkphk"]["sequence"]
    assert torch.allclose(tokenized, test_data["vhkphk"]["expected_tokens"].unsqueeze(0))

    # Test RPISADSAIMNPASK
    batch = {
        "sequence": [test_data["rpisadsaimnpask"]["sequence"]],
        "mod_sites": [test_data["rpisadsaimnpask"]["mod_sites"]],
        "mods": [test_data["rpisadsaimnpask"]["mods"]],
    }

    result = test_data["batch_converter"].process_batch(batch)
    labels, tokenized = result

    assert labels[0] == test_data["rpisadsaimnpask"]["sequence"]
    assert torch.allclose(tokenized, test_data["rpisadsaimnpask"]["expected_tokens"].unsqueeze(0))


def test_data_loader_and_collate(test_data) -> None:
    """Test that DataLoader with Collator works correctly with the dataset."""
    dataset = InMemoryDataset(
        test_data["dataset_path"],
        preprocessing=PreprocessingConfig(n_peaks=50),
    )
    dataloader = _create_dataloader(dataset, batch_size=8, alphabet=test_data["alphabet"])
    batch = next(iter(dataloader))

    expected_keys = {"spectra", "precursors", "gt_tokens"}
    assert expected_keys.issubset(batch.keys())

    mzs_intensities = batch["spectra"]
    precursors = batch["precursors"]
    tokenized_sequence = batch["gt_tokens"]

    assert mzs_intensities.shape[0] == 8  # Batch size
    assert mzs_intensities.shape[2] == 2  # (m/z, intensity) pairs
    assert mzs_intensities.shape[1] == 50  # Number of peaks
    assert precursors.shape[0] == 8  # Batch size
    assert precursors.shape[1] == 3  # (neutral mass, charge, precursor m/z)
    assert tokenized_sequence.shape[0] == 8  # Batch size

    # Check padding
    max_padded_length = tokenized_sequence.shape[1]
    assert max_padded_length >= torch.count_nonzero(tokenized_sequence[0] != test_data["alphabet"].padding_idx)


def test_data_loader_and_collate_with_rt(test_data) -> None:
    """Test that DataLoader includes rt_norm when include_rt=True."""
    dataset = InMemoryDataset(
        test_data["dataset_path"],
        preprocessing=PreprocessingConfig(n_peaks=50),
    )
    dataloader = _create_dataloader(dataset, batch_size=8, alphabet=test_data["alphabet"], include_rt=True)
    batch = next(iter(dataloader))

    precursors = batch["precursors"]
    assert precursors.shape[0] == 8  # Batch size
    assert precursors.shape[1] == 4  # (neutral mass, charge, precursor m/z, rt_norm)

    rt_norm_values = precursors[:, 3]
    assert (rt_norm_values >= 0).all()
    assert (rt_norm_values <= 1).all()


def test_spectra_dataset(test_data) -> None:
    dataset = InMemoryDataset(test_data["dataset_path"])

    assert dataset is not None
    assert len(dataset) > 0

    dataloader = _create_dataloader(dataset, alphabet=test_data["alphabet"])

    found_match_vhkphk = _test_peaks_from_batch(
        dataloader,
        test_data["vhkphk"]["expected_tokens"],
        test_data["vhkphk"]["expected_spectrum"],
    )

    found_match_rpisadsaimnpask = _test_peaks_from_batch(
        dataloader,
        test_data["rpisadsaimnpask"]["expected_tokens"],
        test_data["rpisadsaimnpask"]["expected_spectrum"],
    )

    assert found_match_vhkphk, "Failed to find VHKPHK sequence in InMemoryDataset"
    assert found_match_rpisadsaimnpask, "Failed to find RPISADSAIMNPASK sequence in InMemoryDataset"


class TestPreprocessMS1Peaks:
    def test_windowing(self):
        mzs = np.array([490.0, 495.0, 500.0, 505.0, 510.0, 600.0])
        intensities = np.array([1.0, 2.0, 3.0, 2.0, 1.0, 10.0])
        out_mzs, _out_int = preprocess_ms1_peaks(mzs, intensities, precursor_mz=500.0, window_da=5.0)
        # window_da=5.0 means |mz - 500| <= 5, so 495, 500, 505 survive
        assert len(out_mzs) == 3
        assert 600.0 not in out_mzs
        assert 490.0 not in out_mzs
        assert 510.0 not in out_mzs

    def test_top_n(self):
        mzs = np.arange(490.0, 510.0, 0.05)
        rng = np.random.default_rng(0)
        intensities = rng.random(len(mzs))
        out_mzs, _out_int = preprocess_ms1_peaks(mzs, intensities, precursor_mz=500.0, window_da=10.0, n_peaks=10)
        assert len(out_mzs) == 10

    def test_sqrt_l2_normalization(self):
        mzs = np.array([499.0, 500.0, 501.0])
        intensities = np.array([100.0, 400.0, 900.0])
        _out_mzs, out_int = preprocess_ms1_peaks(mzs, intensities, precursor_mz=500.0)
        np.testing.assert_allclose(np.linalg.norm(out_int), 1.0, atol=1e-6)
        assert out_int[0] < out_int[1] < out_int[2]

    def test_empty_input(self):
        mzs = np.array([])
        intensities = np.array([])
        out_mzs, _out_int = preprocess_ms1_peaks(mzs, intensities, precursor_mz=500.0)
        assert len(out_mzs) == 0

    def test_no_peaks_in_window(self):
        mzs = np.array([100.0, 200.0])
        intensities = np.array([1.0, 2.0])
        out_mzs, _out_int = preprocess_ms1_peaks(mzs, intensities, precursor_mz=500.0, window_da=5.0)
        assert len(out_mzs) == 0

    def test_mz_order_preserved(self):
        mzs = np.array([497.0, 498.0, 499.0, 500.0, 501.0])
        intensities = np.array([5.0, 1.0, 3.0, 10.0, 2.0])
        out_mzs, _ = preprocess_ms1_peaks(mzs, intensities, precursor_mz=500.0, n_peaks=3)
        assert np.all(out_mzs[:-1] <= out_mzs[1:])


class TestCollateMS1Tokens:
    def _make_item(self, n_ms2=5, n_ms1=3, n_trace=4):
        rng = np.random.default_rng(0)
        return {
            "mzs": rng.random(n_ms2).astype(np.float32) * 1000,
            "intensities": rng.random(n_ms2).astype(np.float32),
            "ms1_mzs": rng.random(n_ms1).astype(np.float32) * 1000,
            "ms1_intensities": rng.random(n_ms1).astype(np.float32),
            "trace_intensities": rng.random(n_trace).astype(np.float32),
            "trace_delta_rts": rng.random(n_trace).astype(np.float32) * 60 - 30,
            "precursor_mz": 500.0,
        }

    def test_concatenation_lengths(self):
        item = self._make_item(n_ms2=10, n_ms1=5, n_trace=8)
        spectra, ms_levels = collate_ms1_tokens(item)
        assert spectra.shape == (23, 2)
        assert ms_levels.shape == (23,)

    def test_ms_levels_correct(self):
        item = self._make_item(n_ms2=3, n_ms1=2, n_trace=4)
        _spectra, ms_levels = collate_ms1_tokens(item)
        assert (ms_levels[:3] == 0).all()
        assert (ms_levels[3:5] == 1).all()
        assert (ms_levels[5:] == 2).all()

    def test_empty_ms1_and_trace(self):
        item = self._make_item(n_ms2=5, n_ms1=0, n_trace=0)
        spectra, ms_levels = collate_ms1_tokens(item)
        assert spectra.shape == (5, 2)
        assert (ms_levels == 0).all()

    def test_trace_channels(self):
        item = self._make_item(n_ms2=2, n_ms1=0, n_trace=3)
        spectra, _ms_levels = collate_ms1_tokens(item)
        trace_region = spectra[2:]
        np.testing.assert_allclose(
            trace_region[:, 0].numpy(),
            item["trace_intensities"],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            trace_region[:, 1].numpy(),
            item["trace_delta_rts"],
            atol=1e-6,
        )


class TestCollatorMS1:
    def _make_batch(self, n_items=3, *, use_ms1=True):
        rng = np.random.default_rng(0)
        items = []
        for i in range(n_items):
            item = {
                "charge": 2,
                "precursor_mz": 500.0 + i,
                "rt": 10.0,
                "rt_norm": 0.5,
                "mods": "",
                "mod_sites": "",
                "sequence": "PEPTIDE",
                "nAA": 7,
                "spec_idx": i,
                "mzs": rng.random(10 + i).astype(np.float32) * 1000,
                "intensities": rng.random(10 + i).astype(np.float32),
                "context": None,
            }
            if use_ms1:
                item["ms1_mzs"] = rng.random(5).astype(np.float32) * 1000
                item["ms1_intensities"] = rng.random(5).astype(np.float32)
                item["trace_intensities"] = rng.random(3).astype(np.float32)
                item["trace_delta_rts"] = rng.random(3).astype(np.float32) * 60 - 30
            items.append(item)
        return items

    def test_collator_with_ms1(self, alphabet):
        batch = self._make_batch(use_ms1=True)
        collator = Collator(alphabet, use_ms1=True)
        result = collator(batch)
        assert "ms_levels" in result
        assert result["spectra"].shape[0] == 3
        assert result["ms_levels"].shape == result["spectra"].shape[:2]
        for i in range(3):
            n_ms2 = 10 + i
            n_total = n_ms2 + 5 + 3
            ms_levels_i = result["ms_levels"][i]
            non_pad = ms_levels_i[:n_total]
            assert (non_pad[:n_ms2] == 0).all()
            assert (non_pad[n_ms2 : n_ms2 + 5] == 1).all()
            assert (non_pad[n_ms2 + 5 :] == 2).all()

    def test_collator_without_ms1(self, alphabet):
        batch = self._make_batch(use_ms1=False)
        collator = Collator(alphabet, use_ms1=False)
        result = collator(batch)
        assert "ms_levels" not in result
        assert result["spectra"].shape[-1] == 2


class TestCollatorPIF:
    def _make_batch_with_pif(self, n_items=2):
        rng = np.random.default_rng(42)
        return [
            {
                "charge": 2,
                "precursor_mz": 500.0 + i,
                "rt": 10.0,
                "rt_norm": 0.5,
                "pif": 0.8 - i * 0.1,
                "mods": "",
                "mod_sites": "",
                "sequence": "PEPTIDE",
                "nAA": 7,
                "spec_idx": i,
                "mzs": rng.random(10).astype(np.float32) * 1000,
                "intensities": rng.random(10).astype(np.float32),
                "context": None,
            }
            for i in range(n_items)
        ]

    def test_pif_in_precursors(self, alphabet):
        batch = self._make_batch_with_pif()
        collator = Collator(alphabet, include_pif=True)
        result = collator(batch)
        # [neutral_mass, charge, precursor_mz, pif]
        assert result["precursors"].shape[1] == 4
        assert result["precursors"][0, 3].item() == pytest.approx(0.8)
        assert result["precursors"][1, 3].item() == pytest.approx(0.7)

    def test_pif_with_rt_in_precursors(self, alphabet):
        batch = self._make_batch_with_pif()
        collator = Collator(alphabet, include_rt=True, include_pif=True)
        result = collator(batch)
        # [neutral_mass, charge, precursor_mz, rt_norm, pif]
        assert result["precursors"].shape[1] == 5
        assert result["precursors"][0, 3].item() == pytest.approx(0.5)  # rt_norm
        assert result["precursors"][0, 4].item() == pytest.approx(0.8)  # pif

    def test_no_pif_default(self, alphabet):
        batch = self._make_batch_with_pif()
        collator = Collator(alphabet, include_pif=False)
        result = collator(batch)
        # [neutral_mass, charge, precursor_mz] — no pif
        assert result["precursors"].shape[1] == 3
