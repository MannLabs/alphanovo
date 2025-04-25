# -*- coding: utf-8 -*-
"""metrics.py: Metrics for evaluating peptide sequence predictions.

TODO:
- Make an ABC called AbstractMetric that formats the tensor and removes special
tokens in the same way for all metrics. Should combine _remove_special_tokens
and _mask_special_and_irrelevant_tokens

"""

import bisect
import string
from abc import ABC, abstractmethod
from collections import Counter
from typing import Optional

import jiwer
import numpy as np
import torch
import torchmetrics
from loguru import logger

from alphapeptseq.tokenizers import Alphabet

CARBON_MASS_DELTA = 1.00335


class AbstractPeptideMetric(torchmetrics.Metric, ABC):
    """Base class for peptide metrics (can be peptide-level or AA-level metrics)."""

    def __init__(
        self,
        alphabet: Alphabet,
    ):
        super().__init__()
        self.alphabet = alphabet
        self.single_char_mapping = self.build_single_char_mapping()

    def build_single_char_mapping(self):
        """
        Build a mapping from tokens to single characters.

        This is used to convert the predicted and target token indices back to
        single character strings (instead of multi char abbreviation of the PTM),
        using a mapping that ensures unique characters for each token.
        Special tokens and modifications are mapped to unique ASCII characters
        to maintain distinctness. If we run out of ASCII characters, we raise an
        error.
        """
        set_of_alternative_chars = string.ascii_lowercase
        char_mapping = {}
        used_chars = set()
        for k, v in self.alphabet.tok_to_idx.items():
            # Map tokens longer than 1 char to lowercase ascii
            if len(k) > 1:
                # Find first unused lowercase letter
                for c in set_of_alternative_chars:
                    if c == set_of_alternative_chars[-1]:
                        raise ValueError(
                            "No more unused lowercase letters, to expand "
                            "alphabet consider using a different set of "
                            "alternative characters."
                        )
                    if c not in used_chars:
                        used_chars.add(c)
                        char_mapping[c] = v
                        break
            else:
                char_mapping[k] = v
        assert len(char_mapping) == len(
            self.alphabet.tok_to_idx
        ), "Number of mapped characters does not match number of tokens"
        # Swap keys and values
        return {v: k for k, v in char_mapping.items()}

    def _convert_to_strings(self, preds: torch.Tensor, target: torch.Tensor):
        padding_idx = self.alphabet.padding_idx
        cls_idx = self.alphabet.cls_idx
        eos_idx = self.alphabet.eos_idx
        mapping = self.single_char_mapping

        pred_strings = [
            self._convert_sequence_to_string(
                pred, mapping, padding_idx, cls_idx, eos_idx
            )
            for pred in preds
        ]

        target_strings = [
            self._convert_sequence_to_string(
                tgt, mapping, padding_idx, cls_idx, eos_idx
            )
            for tgt in target
        ]
        return pred_strings, target_strings

    @staticmethod
    def _convert_sequence_to_string(
        seq, mapping, padding_idx, cls_idx, eos_idx
    ):
        eos_pos = (seq == eos_idx).nonzero()
        if len(eos_pos) > 0:
            seq = seq[: eos_pos[0]]

        return "".join(
            [
                mapping[idx.item()]
                for idx in seq
                if idx not in [padding_idx, cls_idx, eos_idx]
            ]
        )

    def _pad_to_length(self, tensor: torch.Tensor, length: int) -> torch.Tensor:
        """Pad tensor to specified length with padding_idx."""
        if tensor.size(1) < length:
            padding = torch.full(
                (tensor.size(0), length - tensor.size(1)),
                self.alphabet.padding_idx,
                dtype=tensor.dtype,
            )
            return torch.cat([tensor, padding], dim=1)
        return tensor

    @abstractmethod
    def update(self, preds: torch.Tensor, target: torch.Tensor):
        pass

    @abstractmethod
    def compute(self):
        pass

    @abstractmethod
    def reset(self):
        pass


class PeptideRecovery(AbstractPeptideMetric):
    """Metric for calculating the recovery of peptide sequences.

    This class compares predicted and target sequences to determine
    the proportion of exact matches across a specified dimension.
    """

    def __init__(
        self,
        dim: int = 1,
        alphabet: Alphabet = None,
    ):
        super().__init__(alphabet=alphabet)
        self.dim = dim
        self.add_state(
            "matches", default=torch.tensor([]), dist_reduce_fx="cat"
        )

    def update(self, preds: torch.Tensor, target: torch.Tensor):
        pred_strings, target_strings = self._convert_to_strings(preds, target)
        sequence_match = torch.tensor(
            [
                pred_str == target_str
                for pred_str, target_str in zip(pred_strings, target_strings)
            ]
        )
        self.matches = torch.cat([self.matches, sequence_match])

    def compute(self):
        """
        Compute the final performance metric.

        Returns
        -------
            torch.Tensor: The final performance metric.
        """
        assert len(self.matches) > 0, "Matches tensor is empty"
        return self.matches.sum() / len(self.matches)

    def reset(self):
        """Reset the state of the metric."""
        super().reset()
        self.matches = torch.tensor([])


class PeptideLevenshtein(AbstractPeptideMetric):
    """Compute the Levenshtein distance between predicted and target peptide sequences.

    Notes
    -----
    The Levenshtein distance is calculated by converting the predicted and target
    token indices back to single character strings (instead of multi char abbreviation
    of the PTM), using a mapping that ensures unique characters for each token.

    The distance is computed between each predicted and target sequence pair in
    the batch, measuring the minimum number of single-character edits (insertions,
    deletions, or substitutions) required to change one sequence into the other.
    """

    def __init__(
        self,
        substitution_cost: int = 1,
        alphabet: Alphabet = None,
    ):
        """
        Initialize the Levenshtein distance metric.

        Parameters
        ----------
        substitution_cost : int, optional
            The cost of substituting one character for another in the Levenshtein
                distance calculation.
            Default is 1.0.
        alphabet : Alphabet, optional
            The Alphabet object containing the mapping between tokens and indices.
            This is used to convert the predicted and target indices back to characters
            for string comparison.
        """
        super().__init__(alphabet=alphabet)
        self.edit_distance = torchmetrics.text.EditDistance(
            substitution_cost=substitution_cost
        )
        # Add states from EditDistance metric
        self.add_state(
            "distances", default=torch.tensor(0.0), dist_reduce_fx="sum"
        )
        self.add_state("total", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor):
        """
        Update the state with the predicted and target sequences.

        Args
        ----
            preds (torch.Tensor): The predicted sequences.
            target (torch.Tensor): The target sequences.

        Returns
        -------
            None
        """
        pred_strings, target_strings = self._convert_to_strings(preds, target)

        self.edit_distance.update(pred_strings, target_strings)

    def compute(self):
        """Compute the final performance metric."""
        return self.edit_distance.compute()

    def reset(self):
        """Reset the state of the metric."""
        self.edit_distance.reset()
        super().reset()
        self.distances = torch.tensor(0.0)
        self.total = torch.tensor(0.0)


class PeptideJaccard(AbstractPeptideMetric):
    """Compute the Jaccard similarity between predicted and target peptide sequences.

    Notes
    -----
    Often it's easier to predict the type of AAs predicted but harder to predict
    the order of the (modified) AAs.

    TODO: normalize by the cardiality of the set for each peptide?
    """

    def __init__(
        self,
        alphabet: Alphabet = None,
    ):
        super().__init__(alphabet=alphabet)
        self.add_state(
            "jaccard", default=torch.tensor(0.0), dist_reduce_fx="sum"
        )
        self.add_state("total", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor):
        """Update the state with the predicted and target sequences.

        TODO:
        - Maybe circumvent the need to convert to strings by using the tokens
            directly?
        """
        pred_strings, target_strings = self._convert_to_strings(preds, target)
        for pred_string, target_string in zip(pred_strings, target_strings):
            unique_pred_chars = set(pred_string)
            unique_target_chars = set(target_string)
            self.jaccard += len(unique_pred_chars & unique_target_chars) / len(
                unique_pred_chars | unique_target_chars
            )
            self.total += 1

    def compute(self):
        """Compute the final performance metric."""
        return (
            self.jaccard / self.total if self.total > 0 else torch.tensor(0.0)
        )

    def reset(self):
        """Reset the state of the metric."""
        self.jaccard = torch.tensor(0.0)
        self.total = torch.tensor(0.0)


class PeptideJaccardCount(AbstractPeptideMetric):
    """Compute the Jaccard similarity between predicted and target peptide sequences.
    TODO: normalize by the cardiality or GT count of the set for each peptide?
    """

    def __init__(self, alphabet: Alphabet = None):
        super().__init__(alphabet=alphabet)
        self.add_state(
            "value_count_matches",
            default=torch.tensor(0.0),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "total_target_counts",
            default=torch.tensor(0.0),
            dist_reduce_fx="sum",
        )

    def update(self, preds: torch.Tensor, target: torch.Tensor):
        """Update the state with the predicted and target sequences."""
        pred_strings, target_strings = self._convert_to_strings(preds, target)
        for pred_string, target_string in zip(pred_strings, target_strings):
            pred_counts = Counter(pred_string)
            target_counts = Counter(target_string)

            self.value_count_matches += sum(
                list((pred_counts & target_counts).values())
            )
            self.total_target_counts += sum(list(target_counts.values()))

    def compute(self):
        """Compute the final performance metric."""
        return (
            self.value_count_matches / self.total_target_counts
            if self.total_target_counts > 0
            else torch.tensor(0.0)
        )

    def reset(self):
        """Reset the state of the metric."""
        super().reset()
        self.value_count_matches = torch.tensor(0.0)
        self.total_target_counts = torch.tensor(0.0)


class AminoAcidMetric(AbstractPeptideMetric):
    """Wrapper class for amino acid level torchmetrics that removes special tokens before computing metrics."""

    def __init__(
        self,
        metric_class,
        alphabet: Alphabet,
        **metric_kwargs,
    ):
        """Initialize the wrapper metric.

        Args:
            metric_class: The torchmetrics class to wrap
            alphabet: The peptide alphabet
            **metric_kwargs: Additional arguments passed to the metric class
        """
        super().__init__(alphabet=alphabet)
        self.metric = metric_class(**metric_kwargs)
        self.add_state(
            "sequence_metrics",
            default=torch.tensor([]),
            dist_reduce_fx="cat",
        )

    def _remove_special_tokens(self, tensor):
        """Remove CLS, EOS and padding tokens from tensor."""
        cleaned_sequences = []
        for row in tensor:
            seq_tokens = []
            skip_cls = True
            for token in row:
                if skip_cls and token == self.alphabet.cls_idx:
                    skip_cls = False
                    continue
                skip_cls = False

                if (
                    token == self.alphabet.eos_idx
                    or token == self.alphabet.padding_idx
                ):
                    break

                seq_tokens.append(token)
            cleaned_sequences.append(torch.tensor(seq_tokens, dtype=row.dtype))

        if not cleaned_sequences:
            return torch.empty((0, 0), dtype=tensor.dtype)

        max_len = max(len(seq) for seq in cleaned_sequences)
        padded = []
        for seq in cleaned_sequences:
            if len(seq) < max_len:
                pad_size = max_len - len(seq)
                seq = torch.cat(
                    [
                        seq,
                        torch.full(
                            (pad_size,),
                            self.alphabet.padding_idx,
                            dtype=seq.dtype,
                        ),
                    ]
                )
            padded.append(seq)

        return torch.stack(padded)

    def _compute_sequence_metric(self, pred, tgt):
        """Compute metric for a single sequence pair after masking padding tokens.

        Args:
            pred: Predicted sequence tensor
            tgt: Target sequence tensor

        Returns:
            torch.Tensor: Computed metric value, or 0.0 if either sequence is empty

        Raises:
            ValueError: If either sequence is empty
        """
        if pred.numel() == 0 or tgt.numel() == 0:
            raise ValueError("Empty sequences")

        self.metric = self.metric.cpu()
        return self.metric(pred, tgt)

    def update(self, preds: torch.Tensor, target: torch.Tensor):
        """Update state after removing special tokens.

        Args:
            preds: Predicted sequence tensor
            target: Target sequence tensor

        Returns:
            None

        Raises:
            ValueError: If input tensors are empty or invalid
        """
        if preds.numel() == 0 or target.numel() == 0:
            raise ValueError("Input tensors cannot be empty")

        clean_preds = self._remove_special_tokens(preds)
        clean_target = self._remove_special_tokens(target)

        # Handle case where cleaning results in empty tensors
        if clean_preds.numel() == 0 or clean_target.numel() == 0:
            raise ValueError(
                "Cleaning resulted in empty tensors - skipping batch"
            )

        if clean_preds.size(0) == 0 or clean_target.size(0) == 0:
            raise ValueError(
                "No valid sequences after cleaning - skipping batch"
            )

        max_len = max(clean_preds.size(1), clean_target.size(1))
        clean_preds = self._pad_to_length(clean_preds, max_len)
        clean_target = self._pad_to_length(clean_target, max_len)

        # Calculate metric for each pair
        metric_values = []
        for pred, tgt in zip(clean_preds, clean_target):
            if pred.numel() == 0 or tgt.numel() == 0:
                raise ValueError("Skipping sequence pair due to empty tensors")

            metric_value = self._compute_sequence_metric(pred, tgt)
            if not torch.isnan(metric_value) and not torch.isinf(metric_value):
                metric_values.append(metric_value)
            else:
                raise ValueError(
                    "Invalid metric value - skipping sequence pair"
                )

        if not metric_values:
            raise ValueError("No valid metric values computed - skipping batch")

        metric_values_tensor = torch.stack(metric_values)
        self.sequence_metrics = torch.cat(
            [self.sequence_metrics, metric_values_tensor]
        )

    def compute(self):
        """Compute the wrapped metric."""
        return self.sequence_metrics.mean()

    def reset(self):
        """Reset the state of the metric."""
        super().reset()
        self.sequence_metrics = torch.tensor([])


class MassMetrics(torchmetrics.Metric):
    """Peptide metrics class. Adapted from InstaNovo."""

    # TODO: What's isotope_error_range?
    def __init__(
        self,
        alphabet: Alphabet,
        isotope_error_range: list[int] = [0, 1],
        cum_mass_threshold: float = 0.5,
        ind_mass_threshold: float = 0.1,
        max_len: int = 100,
    ) -> None:
        super().__init__()
        self.alphabet = alphabet
        self.max_len = max_len
        self.isotope_error_range = isotope_error_range
        self.cum_mass_threshold = cum_mass_threshold
        self.ind_mass_threshold = ind_mass_threshold
        self.add_state("truths", default=torch.tensor([]), dist_reduce_fx="cat")
        self.add_state("preds", default=torch.tensor([]), dist_reduce_fx="cat")
        self.add_state(
            "prec_mz", default=torch.tensor([]), dist_reduce_fx="cat"
        )
        self.add_state(
            "prec_charge", default=torch.tensor([]), dist_reduce_fx="cat"
        )
        self.add_state("conf", default=torch.tensor([]), dist_reduce_fx="cat")

    def pad_sequences(self, truths, preds):
        truths = torch.nn.functional.pad(
            truths,
            (0, self.max_len - truths.shape[1]),
            value=self.alphabet.padding_idx,
        )
        preds = torch.nn.functional.pad(
            preds,
            (0, self.max_len - preds.shape[1]),
            value=self.alphabet.padding_idx,
        )
        return truths, preds

    def update(self, truths, preds, prec_mz, prec_charge, conf=None):
        truths, preds = self.pad_sequences(truths, preds)
        self.truths = torch.cat([self.truths, truths.cpu()])
        self.preds = torch.cat([self.preds, preds.cpu()])
        self.prec_mz = torch.cat([self.prec_mz, prec_mz.cpu()])
        self.prec_charge = torch.cat([self.prec_charge, prec_charge.cpu()])
        self.conf = (
            torch.cat([self.conf, conf.cpu()]) if conf is not None else None
        )

    def compute(self):
        (
            matches_truth,
            delta_mass_ppm_truth,
            matches_preds,
            delta_mass_ppm_preds,
            aa_er,
            aa_prec,
            aa_recall,
            pep_recall,
            pep_precision,
            auc,
            recall,
            threshold,
        ) = self.compute_mass_metrics_wrapper(
            self.truths,
            self.preds,
            self.prec_mz,
            self.prec_charge,
            self.conf if self.conf is not None else None,
        )
        matches_truth = matches_truth.float().mean()
        delta_mass_ppm_truth = delta_mass_ppm_truth.float().mean()
        matches_preds = matches_preds.float().mean()
        delta_mass_ppm_preds = delta_mass_ppm_preds.float().mean()
        aa_er = aa_er.float().mean()
        return (
            matches_truth,
            delta_mass_ppm_truth,
            matches_preds,
            delta_mass_ppm_preds,
            aa_er,
            aa_prec,
            aa_recall,
            pep_recall,
            pep_precision,
            auc,
            recall,
            threshold,
        )

    def reset(self):
        self.truths = torch.tensor([])
        self.preds = torch.tensor([])
        self.prec_mz = torch.tensor([])
        self.prec_charge = torch.tensor([])
        self.conf = torch.tensor([])
        super().reset()

    def matches_precursor(
        self,
        seq: str | list[str],
        prec_mz: float,
        prec_charge: int,
        prec_tol: float = 50,
    ) -> tuple[bool, list[float]]:
        """Check if a sequence matches the precursor mass within some tolerance."""
        assert isinstance(seq, torch.Tensor)
        assert seq.dim() == 1
        assert seq.size(0) > 0
        if seq is torch.empty(0):
            return False, []

        seq_mz = self._mass(seq, charge=prec_charge)
        delta_mass_ppm = [
            self._calc_mass_error(seq_mz, prec_mz, prec_charge, isotope)
            for isotope in range(
                self.isotope_error_range[0],
                self.isotope_error_range[1] + 1,
            )
        ]
        return any(abs(d) < prec_tol for d in delta_mass_ppm), delta_mass_ppm

    def batched_matches_precursor(
        self, tokenized_sequences, prec_mz, prec_charge
    ):
        matches = []
        delta_mass_ppm = []
        for i in range(tokenized_sequences.shape[0]):
            tokens = tokenized_sequences[i]
            matches_seq, delta_mass_ppm_seq = self.matches_precursor(
                tokens,
                prec_mz[i],
                prec_charge[i],
            )
            matches.append(matches_seq)
            delta_mass_ppm.append(delta_mass_ppm_seq)
        return torch.tensor(matches), torch.tensor(delta_mass_ppm)

    def batched_aa_er(self, tokenized_truth, tokenized_preds):
        er = []
        for i in range(tokenized_truth.shape[0]):
            er.append(
                self.compute_aa_er(tokenized_truth[i], tokenized_preds[i])
            )
        return torch.tensor(er)

    def compute_aa_er(
        self,
        peptides_truth: torch.Tensor,
        peptides_predicted: torch.Tensor,
    ) -> float:
        """Compute amino-acid level error-rate."""
        assert isinstance(
            peptides_truth, torch.Tensor
        ), f"peptides_truth must be a tensor, is instead: {peptides_truth}"
        assert isinstance(
            peptides_predicted, torch.Tensor
        ), f"peptides_predicted must be a tensor, is instead: {peptides_predicted}"
        assert (
            peptides_truth.dim() == 1
        ), f"peptides_truth must be a 1D tensor, is instead: {peptides_truth.dim()}"
        assert (
            peptides_predicted.dim() == 1
        ), f"peptides_predicted must be a 1D tensor, is instead: {peptides_predicted.dim()}"
        assert (
            peptides_truth.numel() > 0
        ), f"peptides_truth must not be empty, is instead: {peptides_truth}"
        assert (
            peptides_predicted.numel() > 0
        ), f"peptides_predicted must not be empty, is instead: {peptides_predicted}"
        return float(
            jiwer.wer(
                reference=self.alphabet.decode(
                    peptides_truth,
                    to_mass_equivalent=True,
                    remove_special_tokens=True,
                ),
                hypothesis=self.alphabet.decode(
                    peptides_predicted,
                    to_mass_equivalent=True,
                    remove_special_tokens=True,
                ),
            )
        )

    # Adapted from https://github.com/Noble-Lab/casanovo/blob/main/casanovo/denovo/evaluate.py
    def compute_precision_recall(
        self,
        targets: list[str] | list[list[str]],
        predictions: list[str] | list[list[str]],
        confidence: list[float] | None = None,
        threshold: float | None = None,
    ) -> tuple[float, float, float, float]:
        """Calculate precision and recall at peptide- and AA-level.

        Args:
            targets: Target peptides.
            predictions: Model predicted peptides.
            confidence: Optional model confidence.
            threshold: Optional confidence threshold.
        """
        targets = self._split_sequences(targets)
        predictions = self._split_sequences(predictions)

        n_targ_aa, n_pred_aa, n_match_aa = 0, 0, 0
        n_pred_pep, n_match_pep = 0, 0

        if confidence is None or threshold is None:
            threshold = 0
            confidence = np.ones(len(predictions))  # type: ignore

        for i in range(len(targets)):
            targ = self._split_peptide(targets[i])
            pred = self._split_peptide(predictions[i])
            conf = confidence[i]  # type: ignore

            # Legacy for old regex, may be removed
            if len(pred) > 0 and pred[0] == "":
                pred = []

            n_targ_aa += len(targ)
            if conf >= threshold and len(pred) > 0:
                n_pred_aa += len(pred)
                n_pred_pep += 1

                n_match = self._novor_match(targ, pred)
                n_match_aa += n_match

                if len(pred) == len(targ) and len(targ) == n_match:
                    n_match_pep += 1

        pep_recall = n_match_pep / len(targets)
        aa_recall = n_match_aa / n_targ_aa

        if n_pred_pep == 0:
            pep_precision = 1.0
            aa_prec = 1.0
        else:
            pep_precision = n_match_pep / n_pred_pep
            aa_prec = n_match_aa / n_pred_aa

        return aa_prec, aa_recall, pep_recall, pep_precision

    def calc_auc(
        self,
        targs: torch.Tensor,
        preds: torch.Tensor,
        conf: torch.Tensor,
    ) -> float:
        """Calculate the peptide-level AUC."""
        assert targs.dim() == 2
        assert preds.dim() == 2
        assert conf.dim() == 1
        assert targs.size(0) == preds.size(0) == conf.size(0)
        assert (
            targs.shape[0] > 2
        ), f"targs must have at least 2 samples, is instead: {targs.shape[0]}"
        x, y = self._get_pr_curve(targs, preds, conf)
        recall, precision = np.array(x)[::-1], np.array(y)[::-1]

        width = recall[1:] - recall[:-1]
        height = np.minimum(precision[1:], precision[:-1])
        top = np.maximum(precision[1:], precision[:-1])
        side = top - height
        return (width * height).sum() + 0.5 * (side * width).sum()  # type: ignore

    def find_recall_at_fdr(
        self,
        targs: list[str] | list[list[str]],
        preds: list[str] | list[list[str]],
        conf: list[float],
        fdr: float = 0.05,
    ) -> tuple[float, float]:
        """Get model recall and threshold for specified FDR."""
        conf = np.array(conf)
        order = conf.argsort()[::-1]
        matches = np.array(self._get_peptide_matches(targs, preds))
        matches = matches[order]
        conf = conf[order]

        csum = np.cumsum(matches)
        precision = csum / (np.arange(len(matches)) + 1)
        recall = csum / len(matches)

        # if precision never greater than FDR
        if all(precision < (1 - fdr)):
            # recall = 0, threshold = 1
            return 0.0, 1.0

        # bisect requires ascending order
        idx = len(precision) - bisect.bisect_right(precision[::-1], 1 - fdr) - 1
        return recall[idx], conf[idx]

    def _split_sequences(
        self, seq: list[str] | list[list[str]]
    ) -> list[list[str]]:
        return [
            self.alphabet.tokenize(x) if isinstance(x, str) else x for x in seq
        ]

    def _split_peptide(self, peptide: str | list[str]) -> list[str]:
        if not isinstance(peptide, str):
            return peptide
        return self.alphabet.tokenize(peptide)  # type: ignore

    def _get_pr_curve(
        self,
        targs: torch.Tensor,
        preds: torch.Tensor,
        conf: torch.Tensor,
        N: int = 20,  # noqa: N803
    ) -> tuple[list[float], list[float]]:
        x, y = [], []
        t_idx = np.argsort(np.array(conf))
        t_idx = t_idx[~conf[t_idx].isnan()]
        t_idx = list(t_idx[(t_idx.shape[0] * np.arange(N) / N).astype(int)]) + [
            t_idx[-1]
        ]
        for t in conf[t_idx]:  # type: ignore
            _, _, recall, precision = self.compute_precision_recall(
                targs, preds, conf, t
            )
            x.append(recall)
            y.append(precision)
        return x, y

    def _mass(self, seq: str | list[str], charge: int | None = None) -> float:
        """Calculate a peptide's mass or m/z."""
        return self.alphabet.get_sequence_mass(seq, charge)  # type: ignore

    def _calc_mass_error(
        self,
        mz_theoretical: float,
        mz_measured: float,
        charge: int,
        isotope: int = 0,
    ) -> float:
        """Calculate the mass error between theoretical and actual mz in ppm."""
        return float(
            (
                mz_theoretical
                - (mz_measured - isotope * CARBON_MASS_DELTA / charge)
            )
            / mz_measured
            * 10**6
        )

    # Adapted from https://github.com/Noble-Lab/casanovo/blob/main/casanovo/denovo/evaluate.py
    def _novor_match(
        self,
        a: list[str],
        b: list[str],
    ) -> int:
        """Number of AA matches with novor method."""
        n = 0
        mass_a: list[float] = [self.alphabet.idx_to_mass[x.item()] for x in a]
        mass_b: list[float] = [self.alphabet.idx_to_mass[x.item()] for x in b]
        cum_mass_a = np.cumsum(mass_a)
        cum_mass_b = np.cumsum(mass_b)

        i, j = 0, 0
        while i < len(a) and j < len(b):
            if abs(cum_mass_a[i] - cum_mass_b[j]) < self.cum_mass_threshold:
                n += int(abs(mass_a[i] - mass_b[j]) < self.ind_mass_threshold)
                i += 1
                j += 1
            elif cum_mass_b[j] > cum_mass_a[i]:
                i += 1
            else:
                j += 1
        return n

    def _get_peptide_matches(
        self,
        targets: list[str] | list[list[str]],
        predictions: list[str] | list[list[str]],
    ) -> list[bool]:
        matches: list[bool] = []
        for i in range(len(targets)):
            targ = self._split_peptide(targets[i])
            pred = self._split_peptide(predictions[i])
            if len(pred) > 0 and pred[0] == "":
                pred = []
            n_match = self._novor_match(targ, pred)
            matches.append(len(pred) == len(targ) and len(targ) == n_match)
        return matches

    def compute_mass_metrics_wrapper(
        self,
        tokenized_truth: torch.Tensor,
        tokenized_preds: torch.Tensor,
        prec_mz: torch.Tensor,
        prec_charge: torch.Tensor,
        conf: Optional[torch.Tensor] = None,
    ):
        matches_truth, delta_mass_ppm_truth = self.batched_matches_precursor(
            tokenized_truth, prec_mz, prec_charge
        )
        matches_preds, delta_mass_ppm_preds = self.batched_matches_precursor(
            tokenized_preds, prec_mz, prec_charge
        )
        aa_er = self.batched_aa_er(tokenized_truth, tokenized_preds)
        aa_prec, aa_recall, pep_recall, pep_precision = (
            self.compute_precision_recall(tokenized_truth, tokenized_preds)
        )

        if conf is not None and tokenized_truth.shape[0] > 2:
            auc = self.calc_auc(tokenized_truth, tokenized_preds, conf)
            recall, threshold = self.find_recall_at_fdr(
                tokenized_truth, tokenized_preds, conf, fdr=0.05
            )
        else:
            if tokenized_truth.shape[0] <= 2:
                logger.trace(
                    "Confidence is not supported for batch sizes less than 2"
                )
            if not conf:
                logger.trace("Confidence vector is not provided")
            auc = torch.nan
            recall = torch.nan
            threshold = torch.nan

        return (
            matches_truth,
            delta_mass_ppm_truth,
            matches_preds,
            delta_mass_ppm_preds,
            aa_er,
            aa_prec,
            aa_recall,
            pep_recall,
            pep_precision,
            auc,
            recall,
            threshold,
        )
