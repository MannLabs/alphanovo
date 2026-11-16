"""Fit confidence heads onto a trained AlphaNovo checkpoint and measure their calibration.

The encoder and decoders stay frozen, so their evidence is computed once per data set:

1. ``extract`` decodes a labelled spectrum library with the checkpoint, passes every
   returned candidate through both decoders with teacher forcing and stores the
   evidence together with labels: a candidate is correct when it equals the reference
   residue for residue.
2. ``fit`` trains the heads on stored evidence. Peptides are split into a fitting and
   a validation part; the epoch with the lowest validation loss is kept. The heads are
   written into a copy of the checkpoint.
3. ``evaluate`` applies fitted heads to stored evidence of other data and reports, for
   the best candidate of every spectrum, the recall, the calibration error of the
   confidence and the PSMs accepted at a false discovery rate when ranking by the score
   or by the confidence.

Run from the repository root. Hydra overrides after ``--`` configure the model and data
as for ``scripts/inference.py``::

    uv run python -m experiments.confidence_head.fit_confidence_head extract \
        <labelled.hdf> <evidence.pt> -- inference.model.checkpoint=<trained.ckpt> \
        model.prediction_method=constrained model.n_beams=10 model.num_return_sequences=4 \
        data.dataset_type=in_memory preprocessing.min_sequence_coverage=0
    uv run python -m experiments.confidence_head.fit_confidence_head fit \
        <output_dir> <evidence.pt> --checkpoint <trained.ckpt>
    uv run python -m experiments.confidence_head.fit_confidence_head evaluate \
        <output_dir>/confidence_head.pt <other_evidence.pt> <table.csv>

Inference with the written checkpoint and ``model.confidence_head.enabled=true`` adds
``peptide_confidence`` and ``residue_confidence`` to the predictions.
"""

import zlib
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
import torch
import typer
from hydra import compose, initialize_config_dir
from loguru import logger
from omegaconf import DictConfig
from pyprojroot import here
from torch.nn import functional

import alphanovo.utils.resolvers  # noqa: F401 (register OmegaConf resolvers)
from alphanovo.dataset.dataset import InMemoryDataset
from alphanovo.model.confidence import CandidateEvidence, ConfidenceHead, candidate_labels
from alphanovo.runtime import ModelController
from alphanovo.tokenizers import Alphabet

app = typer.Typer(add_completion=False)

FALSE_DISCOVERY_RATE = 0.05
CALIBRATION_BINS = 10
VALIDATION_PEPTIDE_FOLDS = 5
MAX_EPOCHS = 30
PATIENCE_EPOCHS = 5
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.01
SEED = 0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HEAD_FILE = "confidence_head.pt"
CHECKPOINT_PREFIX = "confidence_head."
# Stored per token of every candidate, concatenated over candidates.
TOKEN_FIELDS = ("tokens", "states", "residue_features", "residue_correct")


def accepted_at_false_discovery_rate(correct: np.ndarray, ranking: np.ndarray, rate: float) -> int:
    """Count the best-ranked PSMs that can be accepted at a false discovery rate.

    Parameters
    ----------
    correct : np.ndarray
        Whether each PSM is correct.
    ranking : np.ndarray
        Value the PSMs are ranked by, best first; tied PSMs are accepted together.
    rate : float
        Largest accepted share of incorrect PSMs.

    Returns
    -------
    int
        Size of the largest best-ranked set whose share of incorrect PSMs is at most ``rate``.
    """
    order = np.argsort(-ranking, kind="stable")
    ranked = ranking[order]
    last_of_tie = np.r_[ranked[1:] != ranked[:-1], True]
    accepted = np.arange(1, len(order) + 1)[last_of_tie]
    wrong = np.cumsum(~correct[order])[last_of_tie]
    passing = accepted[wrong <= rate * accepted]
    return int(passing.max()) if len(passing) else 0


def calibration_error(correct: np.ndarray, confidence: np.ndarray, n_bins: int) -> float:
    """Expected calibration error over equally wide confidence bins.

    Parameters
    ----------
    correct : np.ndarray
        Whether each PSM is correct.
    confidence : np.ndarray
        Stated probability of being correct, in ``[0, 1]``.
    n_bins : int
        Number of bins.

    Returns
    -------
    float
        Mean absolute difference between stated and observed correctness, weighted by bin size.
    """
    bins = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
    error = 0.0
    for index in range(n_bins):
        inside = bins == index
        if inside.any():
            error += inside.mean() * abs(correct[inside].mean() - confidence[inside].mean())
    return float(error)


def compose_config(overrides: list[str]) -> DictConfig:
    """Compose the inference configuration with Hydra overrides."""
    with initialize_config_dir(version_base="1.3", config_dir=str(here() / "config")):
        return compose(config_name="inference", overrides=overrides)


def evidence_batch(
    store: dict, rows: np.ndarray, head: ConfidenceHead
) -> tuple[CandidateEvidence, torch.Tensor, torch.Tensor]:
    """Pad stored candidates into one batch on the head's device: their evidence, residue labels and peptide labels."""
    device = head.odds_weight.device
    offsets = store["offsets"]
    lengths = (offsets[rows + 1] - offsets[rows]).tolist()
    token_rows = torch.cat([torch.arange(offsets[row], offsets[row + 1]) for row in rows])
    row_index = torch.repeat_interleave(torch.arange(len(rows)), torch.tensor(lengths))
    position = torch.cat([torch.arange(length) for length in lengths])
    padded = {}
    for field in TOKEN_FIELDS:
        values = store[field][token_rows]
        fill = head.padding_idx if field == "tokens" else 0
        target = torch.full((len(rows), max(lengths), *values.shape[1:]), fill, dtype=values.dtype)
        target[row_index, position] = values
        padded[field] = target.to(device)
    evidence = CandidateEvidence(
        tokens=padded["tokens"].long(),
        states=padded["states"].float(),
        residue_features=padded["residue_features"],
        peptide_features=store["peptide_features"][rows].to(device),
    )
    return evidence, padded["residue_correct"], store["peptide_correct"][rows].to(device)


def load_evidence(paths: list[Path]) -> dict:
    """Concatenate stored evidence files."""
    stores = [torch.load(path, weights_only=False) for path in paths]
    merged: dict[str, Any] = {
        key: torch.cat([store[key] for store in stores])
        for key in stores[0]
        if key not in ("offsets", "target", "source")
    }
    lengths = torch.cat([store["offsets"][1:] - store["offsets"][:-1] for store in stores])
    merged["offsets"] = torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(lengths, dim=0)])
    merged["target"] = [target for store in stores for target in store["target"]]
    merged["source"] = [store["source"] for store in stores for _ in store["target"]]
    return merged


def confidence(head: ConfidenceHead, store: dict, rows: np.ndarray) -> np.ndarray:
    """Peptide confidence of stored candidates."""
    values = []
    with torch.no_grad():
        for start in range(0, len(rows), BATCH_SIZE):
            evidence, _, _ = evidence_batch(store, rows[start : start + BATCH_SIZE], head)
            values.append(head(evidence)[1].sigmoid().cpu())
    return torch.cat(values).numpy()


def summarise(store: dict, rows: np.ndarray, peptide_confidence: np.ndarray) -> dict[str, float]:
    """Recall, calibration and accepted PSMs for the best candidate of every spectrum among ``rows``."""
    best = store["candidate_rank"][rows].numpy() == 0
    correct = store["peptide_correct"][rows].numpy()[best]
    score = store["score"][rows].numpy()[best]
    best_confidence = peptide_confidence[best]
    return {
        "spectra": int(best.sum()),
        "recall": float(correct.mean()),
        "calibration_error": calibration_error(correct, best_confidence, CALIBRATION_BINS),
        "mean_confidence": float(best_confidence.mean()),
        "accepted_by_score": accepted_at_false_discovery_rate(correct, score, FALSE_DISCOVERY_RATE),
        "accepted_by_confidence": accepted_at_false_discovery_rate(correct, best_confidence, FALSE_DISCOVERY_RATE),
    }


@app.command(context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def extract(
    context: typer.Context,
    library: Annotated[Path, typer.Argument(help="Labelled spectrum library (HDF).")],
    output: Annotated[Path, typer.Argument(help="Evidence file to write.")],
) -> None:
    """Decode a labelled library and store the decoder evidence and labels of every candidate."""
    config = compose_config(context.args)
    controller = ModelController(config)
    controller.initialize_model(load_weights=True)
    controller.initialize_data_module(test_paths=[library])
    controller.datamodule.setup(stage="test")
    dataset = controller.datamodule.test_dataset
    if not isinstance(dataset, InMemoryDataset):
        raise TypeError("extract needs data.dataset_type=in_memory to recover the spectrum identity.")
    alphabet = controller.alphabet
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = controller.model.to(device).eval()

    parts: dict[str, list] = {
        key: []
        for key in (*TOKEN_FIELDS, "lengths", "peptide_features", "peptide_correct", "score", "candidate_rank", "row")
    }
    targets: list[str] = []
    for loaded in controller.datamodule.predict_dataloader():
        batch = {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in loaded.items()}
        with torch.no_grad():
            output_step = model.inference_step({**batch, "gt_tokens": None}, prediction_method=model.prediction_method)
            prediction = (
                output_step.prediction if output_step.prediction.dim() == 3 else output_step.prediction.unsqueeze(1)
            )
            candidates = model.with_cls(prediction)
            scores = output_step.conf.reshape(candidates.shape[:2])
            evidence = model.candidate_evidence(batch, candidates, scores)
        n_candidates = candidates.size(1)
        tokens = evidence.tokens.cpu()
        reference = batch["gt_tokens"].cpu().repeat_interleave(n_candidates, dim=0)
        residue_correct, peptide_correct = candidate_labels(alphabet, tokens, reference)
        present = tokens != alphabet.padding_idx
        parts["tokens"].append(tokens[present].to(torch.int16))
        parts["states"].append(evidence.states.cpu()[present].to(torch.float16))
        parts["residue_features"].append(evidence.residue_features.cpu()[present])
        parts["residue_correct"].append(residue_correct[present])
        parts["lengths"].append(present.sum(dim=1))
        parts["peptide_features"].append(evidence.peptide_features.cpu())
        parts["peptide_correct"].append(peptide_correct)
        parts["score"].append(scores.reshape(-1).float().cpu())
        parts["candidate_rank"].append(torch.arange(n_candidates).repeat(candidates.size(0)))
        parts["row"].append(batch["spec_idx"].cpu().repeat_interleave(n_candidates))
        targets += [
            str(alphabet.decode(tokens_row, remove_special_tokens=True))
            for tokens_row in batch["gt_tokens"].cpu().tolist()
            for _ in range(n_candidates)
        ]
        logger.info(f"{sum(len(part) for part in parts['row'])} candidates extracted")

    store: dict[str, Any] = {key: torch.cat(values) for key, values in parts.items()}
    lengths = store.pop("lengths")
    store["offsets"] = torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(lengths, dim=0)])
    store["spec_idx"] = torch.from_numpy(dataset.spectrum_identity(store.pop("row").numpy())["spec_idx"].to_numpy())
    store["target"] = targets
    store["source"] = library.stem
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(store, output)
    logger.info(f"Wrote {len(targets)} candidates of {library} to {output}")


@app.command()
def fit(
    output_dir: Annotated[Path, typer.Argument(help="Directory for the fitted heads.")],
    evidence: Annotated[list[Path], typer.Argument(help="Evidence files to fit on.")],
    checkpoint: Annotated[Path | None, typer.Option(help="Trained checkpoint to copy with the heads added.")] = None,
) -> None:
    """Fit the heads on stored evidence; peptides, not spectra, are split for validation."""
    torch.manual_seed(SEED)
    store = load_evidence(evidence)
    alphabet = Alphabet()
    head = ConfidenceHead(store["states"].shape[-1] // 2, alphabet).to(DEVICE)
    fold = np.array([zlib.crc32(target.encode()) % VALIDATION_PEPTIDE_FOLDS for target in store["target"]])
    fit_rows, validation_rows = np.flatnonzero(fold != 0), np.flatnonzero(fold == 0)
    logger.info(f"{len(fit_rows)} candidates to fit on, {len(validation_rows)} for validation")
    optimizer = torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    generator = np.random.default_rng(SEED)

    def loss_of(rows: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        batch, residue_correct, peptide_correct = evidence_batch(store, rows, head)
        residue_logits, peptide_logits = head(batch)
        residues = head.residue_mask(batch.tokens)
        residue_loss = functional.binary_cross_entropy_with_logits(
            residue_logits[residues], residue_correct[residues].float()
        )
        return functional.binary_cross_entropy_with_logits(peptide_logits, peptide_correct.float()), residue_loss

    best_loss, best_state, epochs_without_gain = float("inf"), None, 0
    for epoch in range(MAX_EPOCHS):
        head.train()
        order = generator.permutation(fit_rows)
        for start in range(0, len(order), BATCH_SIZE):
            peptide_loss, residue_loss = loss_of(order[start : start + BATCH_SIZE])
            optimizer.zero_grad()
            (peptide_loss + residue_loss).backward()
            optimizer.step()
        head.eval()
        with torch.no_grad():
            losses = [
                loss_of(validation_rows[start : start + BATCH_SIZE])
                for start in range(0, len(validation_rows), BATCH_SIZE)
            ]
        peptide_loss = float(torch.stack([loss[0] for loss in losses]).mean())
        residue_loss = float(torch.stack([loss[1] for loss in losses]).mean())
        summary = summarise(store, validation_rows, confidence(head, store, validation_rows))
        logger.info(
            f"epoch {epoch}: validation peptide loss {peptide_loss:.4f}, residue loss {residue_loss:.4f}, {summary}"
        )
        if peptide_loss < best_loss:
            best_loss, epochs_without_gain = peptide_loss, 0
            best_state = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
        else:
            epochs_without_gain += 1
            if epochs_without_gain == PATIENCE_EPOCHS:
                break

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, output_dir / HEAD_FILE)
    if checkpoint is not None:
        trained = torch.load(checkpoint, map_location="cpu", weights_only=False)
        trained["state_dict"].update({f"{CHECKPOINT_PREFIX}{key}": value for key, value in best_state.items()})
        trained["hyper_parameters"]["confidence_head"] = True
        torch.save(trained, output_dir / f"{checkpoint.stem}_confidence_head.ckpt")
    logger.info(f"Kept the epoch with validation peptide loss {best_loss:.4f}; wrote {output_dir}")


@app.command()
def evaluate(
    head_file: Annotated[Path, typer.Argument(help="Fitted heads (confidence_head.pt).")],
    evidence: Annotated[Path, typer.Argument(help="Evidence file to score.")],
    table: Annotated[Path, typer.Argument(help="Per-candidate table to write (CSV).")],
) -> None:
    """Score stored evidence with fitted heads and report calibration and accepted PSMs."""
    store = load_evidence([evidence])
    state = torch.load(head_file, weights_only=True)
    head = ConfidenceHead(store["states"].shape[-1] // 2, Alphabet())
    head.load_state_dict(state)
    head.to(DEVICE).eval()
    rows = np.arange(len(store["target"]))
    peptide_confidence = confidence(head, store, rows)
    table.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "spec_idx": store["spec_idx"].numpy(),
            "candidate_rank": store["candidate_rank"].numpy(),
            "score": store["score"].numpy(),
            "peptide_confidence": peptide_confidence,
            "peptide_correct": store["peptide_correct"].numpy(),
        }
    ).to_csv(table, index=False)
    logger.info(f"{evidence}: {summarise(store, rows, peptide_confidence)}")


if __name__ == "__main__":
    app()
