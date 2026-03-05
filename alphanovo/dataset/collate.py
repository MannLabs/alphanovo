"""Collation utilities for batching spectra data."""

from typing import Any, cast

import numpy as np
import torch
from alphabase.constants.atom import MASS_PROTON
from torch.nn.utils.rnn import pad_sequence

from alphanovo.dataset.types import BatchDict
from alphanovo.tokenizers import Alphabet, BatchConverter

_MS1_ITEM_KEYS = {"ms1_mzs", "ms1_intensities", "trace_intensities", "trace_delta_rts"}


def collate_ms1_tokens(
    item: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Concatenate MS2 + MS1 + trace peaks into a single sequence.

    Parameters
    ----------
    item : dict
        Dataset item with keys: mzs, intensities, ms1_mzs, ms1_intensities,
        trace_intensities, trace_delta_rts, precursor_mz.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        (spectra, ms_levels, padding indicator) where:
        - spectra: (n_total, 2) -- [mz, intensity] for MS2/MS1, [intensity, delta_rt] for trace
        - ms_levels: (n_total,) -- 0=MS2, 1=MS1, 2=trace
    """
    ms2_mzs = torch.tensor(item["mzs"], dtype=torch.float32)
    ms2_int = torch.tensor(item["intensities"], dtype=torch.float32)
    n_ms2 = len(ms2_mzs)

    ms1_mzs = torch.tensor(item["ms1_mzs"], dtype=torch.float32)
    ms1_int = torch.tensor(item["ms1_intensities"], dtype=torch.float32)
    n_ms1 = len(ms1_mzs)

    trace_int = torch.tensor(item["trace_intensities"], dtype=torch.float32)
    trace_drt = torch.tensor(item["trace_delta_rts"], dtype=torch.float32)
    n_trace = len(trace_int)

    n_total = n_ms2 + n_ms1 + n_trace

    spectra = torch.zeros(n_total, 2, dtype=torch.float32)
    ms_levels = torch.zeros(n_total, dtype=torch.long)

    spectra[:n_ms2, 0] = ms2_mzs
    spectra[:n_ms2, 1] = ms2_int

    if n_ms1 > 0:
        spectra[n_ms2 : n_ms2 + n_ms1, 0] = ms1_mzs
        spectra[n_ms2 : n_ms2 + n_ms1, 1] = ms1_int
        ms_levels[n_ms2 : n_ms2 + n_ms1] = 1

    if n_trace > 0:
        spectra[n_ms2 + n_ms1 :, 0] = trace_int
        spectra[n_ms2 + n_ms1 :, 1] = trace_drt
        ms_levels[n_ms2 + n_ms1 :] = 2

    return spectra, ms_levels


class Collator:
    """Collate function as a class for batching spectra data.

    This class handles variable-length data by padding sequences and
    organizing the batch into a dictionary of tensors.

    Parameters
    ----------
    alphabet : Alphabet
        Alphabet to use for tokenization.
    include_rt : bool
        Whether to include normalized retention time in precursors tensor.
    include_pif : bool
        Whether to include precursor intensity fraction in precursors tensor.
    include_context : bool
        Whether to include instrument context vectors in the batch.
    use_ms1 : bool
        Whether to concatenate MS1 peaks and trace tokens into spectra.
    """

    def __init__(
        self,
        alphabet: Alphabet,
        *,
        include_rt: bool = False,
        include_pif: bool = False,
        include_context: bool = False,
        use_ms1: bool = False,
    ) -> None:
        self.alphabet = alphabet
        self.include_rt = include_rt
        self.include_pif = include_pif
        self.include_context = include_context
        self.use_ms1 = use_ms1
        self.batch_converter = BatchConverter(alphabet, truncation_seq_length=100)

    def __call__(self, batch: list[dict[str, Any]]) -> BatchDict:  # noqa: C901
        """Collate a batch of spectra items into tensors.

        Parameters
        ----------
        batch : list[dict[str, Any]]
            List of dictionaries, each containing data for a single spectrum.

        Returns
        -------
        BatchDict
            Dictionary with batched tensors.
        """
        skip_keys = {"mzs", "intensities", "context"} | _MS1_ITEM_KEYS
        precursor_fields: dict[str, list] = {k: [] for k in batch[0] if k not in skip_keys}

        spectra_list: list[torch.Tensor] = []
        ms_levels_list: list[torch.Tensor] = []

        for item in batch:
            for key, values in precursor_fields.items():
                values.append(item[key])

            if self.use_ms1:
                spectra, ms_levels = collate_ms1_tokens(item)
                spectra_list.append(spectra)
                ms_levels_list.append(ms_levels)
            else:
                mzs_t = torch.tensor(item["mzs"], dtype=torch.float32)
                int_t = torch.tensor(item["intensities"], dtype=torch.float32)
                spectra_list.append(torch.stack([mzs_t, int_t], dim=-1))

        for key, values in list(precursor_fields.items()):
            if isinstance(values[0], (int, float)):
                precursor_fields[key] = torch.tensor(values)
            elif isinstance(values[0], str):
                continue
            else:
                precursor_fields[key] = torch.tensor(values)

        spectra_padded = pad_sequence(spectra_list, batch_first=True)

        neutral_mass = (precursor_fields["precursor_mz"] - MASS_PROTON) * precursor_fields["charge"]

        precursor_features = [
            neutral_mass.float(),
            precursor_fields["charge"].float(),
            precursor_fields["precursor_mz"].float(),
        ]
        if self.include_rt:
            precursor_features.append(precursor_fields["rt_norm"].float())
        if self.include_pif:
            precursor_features.append(precursor_fields["pif"].float())

        precursors = torch.stack(precursor_features, dim=-1)
        _sequences, tokenized_sequence = self.batch_converter.process_batch(precursor_fields)

        result: dict[str, Any] = {
            "spectra": spectra_padded,
            "precursors": precursors,
            "gt_tokens": tokenized_sequence,
            "spec_idx": torch.tensor(precursor_fields["spec_idx"], dtype=torch.long),
        }

        if self.use_ms1 and ms_levels_list:
            result["ms_levels"] = pad_sequence(ms_levels_list, batch_first=True)

        if self.include_context:
            result["context"] = torch.from_numpy(np.stack([item["context"] for item in batch]))

        return cast("BatchDict", result)
