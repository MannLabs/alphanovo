from typing import Any, cast

import torch
from alphabase.constants.atom import MASS_PROTON
from torch.nn.utils.rnn import pad_sequence

from alphanovo.dataset.types import BatchDict
from alphanovo.tokenizers import Alphabet, BatchConverter


class CustomCollator:
    """
    Custom collate function for batching data in a PyTorch DataLoader.

    This class handles variable-length data by padding sequences and
    organizing the batch into a dictionary of tensors.

    Parameters
    ----------
    alphabet : Alphabet
        The alphabet used for tokenizing sequences.
    context_map : dict[str, torch.Tensor] | None, optional
        Optional mapping from file stem (experiment_id) to context vector. When
        provided, BatchDict['context'] is constructed by stacking vectors
        corresponding to each sample's experiment_id. Default is None.

    Example
    -------
    >>> from alphanovo.dataset.collate import CustomCollate
    >>> from alphanovo.tokenizers import Alphabet
    >>> alphabet = Alphabet()
    >>> collate_fn = CustomCollate(alphabet)
    >>> batch = [...]  # list of sample dicts
    >>> batched = collate_fn(batch)
    """

    def __init__(
        self,
        alphabet: Alphabet,
        *,
        context_map: dict[str, torch.Tensor] | None = None,
    ) -> None:
        self.alphabet = alphabet
        self.context_map = context_map

    def __call__(self, batch: list[dict[str, Any]]) -> BatchDict:
        """
        Collate a batch of samples into a BatchDict.

        Parameters
        ----------
        batch : list
            List of dictionaries, each containing data for a single peptide spectrum.
            Keys include:
            - 'charge': Peptide charge state (tensor of integers)
            - 'precursor_mz': Precursor mass-to-charge ratio (tensor of floats)
            - 'rt': Retention time (tensor of floats)
            - 'mods': Peptide modifications (list of strings)
            - 'mod_sites': Modification sites (list of strings)
            - 'sequence': Peptide sequence (list of strings)
            - 'nAA': Number of amino acids in the peptide (tensor of integers)
            - 'mzs': Mass-to-charge ratios of fragment ions (tensor of floats)
            - 'intensities': Intensities of fragment ions (tensor of floats)

        Returns
        -------
        BatchDict
            Dictionary with the keys from the BatchDict type.
        """
        fixed_data = {k: [] for k in batch[0] if k not in ["mzs", "intensities"]}
        mzs = []
        intensities = []

        for item in batch:
            for k in fixed_data:  # noqa: PLC0206
                fixed_data[k].append(item[k])
            mzs.append(torch.tensor(item["mzs"], dtype=torch.float32))
            intensities.append(torch.tensor(item["intensities"], dtype=torch.float32))

        for k in fixed_data:  # noqa: PLC0206
            if isinstance(fixed_data[k][0], (int, float)):
                fixed_data[k] = torch.tensor(fixed_data[k])
            elif isinstance(fixed_data[k][0], str):
                pass
            else:
                fixed_data[k] = torch.tensor(fixed_data[k])

        # Pad variable-length data
        mzs_padded = pad_sequence(mzs, batch_first=True)
        intensities_padded = pad_sequence(intensities, batch_first=True)

        mzs_intensities = torch.stack([mzs_padded, intensities_padded], dim=-1)

        neutral_mass = (fixed_data["precursor_mz"] - MASS_PROTON) * fixed_data["charge"]

        precursors = torch.stack(
            [
                neutral_mass.float(),
                fixed_data["charge"].float(),
                fixed_data["precursor_mz"].float(),
            ],
            dim=-1,
        )
        batch_converter = BatchConverter(self.alphabet, truncation_seq_length=100)
        _sequences, tokenized_sequence = batch_converter.process_batch(fixed_data)


        # If a context map is provided, build per-item context from experiment_id
        ctx: torch.Tensor | None = None
        if self.context_map is not None and "experiment_id" in fixed_data:
            keys: list[str] = list(fixed_data["experiment_id"])  # type: ignore[assignment]
            ctx = torch.stack([self.context_map[str(k)] for k in keys]).to(dtype=torch.float32)

        return cast(
            "BatchDict",
            {
                "spectra": mzs_intensities,
                "precursors": precursors,
                "gt_tokens": tokenized_sequence,
                "spec_idx": torch.tensor(fixed_data["spec_idx"], dtype=torch.long),
                "context": ctx,
            },
        )
