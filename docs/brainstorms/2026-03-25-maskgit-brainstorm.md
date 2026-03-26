# MaskGIT for AlphaNovo

**Date:** 2026-03-25
**Status:** Brainstorm

## What We're Building

Add MaskGIT (masked generative decoding) as an alternative to the existing autoregressive decoder in AlphaNovo. Instead of generating peptide tokens left-to-right, MaskGIT starts with all positions masked and iteratively unmasks tokens in parallel, keeping the most confident predictions at each step.

This is a research exploration targeting three potential benefits:
- **Faster inference**: 8-12 parallel iterations vs. ~30 sequential autoregressive steps
- **Better accuracy**: Bidirectional context lets each position attend to the full sequence, potentially improving ambiguous positions
- **Non-autoregressive research**: Compare paradigms on the same architecture with shared weights

## Why This Approach

**Approach A: Minimal Insertion (config toggle within existing model)**

The MaskGIT mode will be a configuration option within the existing `AlphaNovo` model, not a separate class. This was chosen because:
- The codebase already uses config toggles for behavior switching (`prediction_method`, `token_dropout`)
- Shared architecture enables training separate AR and MaskGIT models with the same class, then comparing results
- Minimal code duplication
- YAGNI: two strategies don't justify a plugin architecture

Rejected alternatives:
- **Parallel model class**: Too much duplication, harder to compare architecturally identical models
- **Strategy pattern**: Over-engineered for two strategies. **Revisit if a third decoding strategy is added** — at that point the branching logic in `training_step`/`inference_step` would warrant a pluggable `DecodingStrategy` abstraction.

## Key Decisions

### 1. Decoder: Shared class with `causal` toggle
Add a `causal: bool` parameter to `PeptideDecoder` and `RoPEDecoderLayer`. When `decoding_strategy: maskgit`, set `is_causal=False` for bidirectional self-attention. Same class, instantiated in one mode or the other (not a single model that decodes both ways simultaneously).

Initial implementation targets the padded SDPA path only. Varlen flash-attention support for bidirectional mode can be added later.

### 2. RoPE cumulative mass: Ground-truth during training, iterative at inference
- **Training**: Compute cumulative mass from the **original (unmasked) ground-truth token IDs**, not the masked input. This is critical — `<mask>` has mass 0, so computing cumulative mass from the masked sequence would corrupt mass-based RoPE at and after every masked position.
- **Inference**: At each iteration, compute cumulative mass from the currently unmasked tokens. For still-masked positions, distribute the remaining mass (precursor mass minus unmasked cumulative mass) uniformly across remaining masked positions. Recompute from scratch each iteration.

### 3. Training objective: Masked cross-entropy with cosine schedule
- Sample a mask ratio per-sample from a cosine schedule (standard MaskGIT), **not** a curriculum that anneals over training steps
- Compute cross-entropy loss only at masked positions (index into logits with the mask, or set non-masked positions to `ignore_index`)
- MaskGIT masking **replaces** `token_dropout` when `decoding_strategy: maskgit` — they serve different purposes (training signal vs. regularization) and should not be composed

### 4. Special tokens handling
- **Position 0 (precursor embedding)**: Never masked, always present. Excluded from loss computation.
- **`<eos>`**: Position predicted by the length prediction head (see decision 8). Not masked — placed at the predicted position before iterative unmasking begins.
- **`<cls>`**: Handled by the precursor embedding as in AR mode.
- **`reverse` flag**: Not supported in MaskGIT mode (bidirectional attention makes directionality meaningless). Raise an error if both are enabled.

### 5. Inference: Iterative parallel unmasking with constraints
- Start with all positions masked (sequence length from `initial_sequence_length`, default: estimate from `precursor_mass / avg_amino_acid_mass` rounded up with margin)
- At each iteration:
  1. Forward pass through bidirectional decoder
  2. Score all masked positions by confidence (softmax probability of top prediction)
  3. Unmask the top-k most confident positions (k follows cosine schedule across iterations)
  4. Apply precursor mass constraint: reject candidates whose predicted mass would cause the running total to exceed the mass budget. These positions remain masked for the next iteration.
- Repeat for T iterations (configurable, default ~10)
- Early stopping: if all positions are unmasked before T iterations, skip remaining iterations

Note: the existing `PrecursorMassLogitsProcessor` is designed for left-to-right AR decoding (checks single next-token mass). MaskGIT needs a **batch-aware mass budget** constraint that accounts for multiple simultaneous unmaskings. This will require a new constraint implementation, not reuse of the existing one.

### 6. Validation step
- Validation loss: teacher-forced MaskGIT loss (same as training, with a fixed mask ratio, e.g., 0.5)
- Validation inference: full iterative decoding to produce predictions for metric computation
- Existing metrics (`PeptideRecovery`, `AminoAcidMetric`, `MassER`) operate on final predicted sequences and should work unchanged

### 7. Checkpoint compatibility
The length prediction head is the only new parameter. Encoder, decoder, and embeddings are identical. A checkpoint trained with `decoding_strategy: autoregressive` can be loaded with `decoding_strategy: maskgit` (the length head would be randomly initialized). MaskGIT models will always be trained from scratch — AR fine-tuning is not planned.

### 8. Length prediction head
A small MLP head on top of the encoder's latent spectrum token predicts the peptide sequence length. This determines how many masked positions to allocate before iterative unmasking begins. Trained jointly with the MaskGIT objective using a cross-entropy loss over length classes (1 to `max_length`).

### 9. Confidence scoring
Store per-position scores (softmax probability at the iteration when each token was unmasked) and provide pluggable aggregation for the peptide-level score. Default: product of per-position scores (matching AR convention). This is explicitly designed to be iterated on later — the per-position scores are always available for alternative aggregation strategies.

## Config Structure

Single config knob — `decoding_strategy` controls both training and inference behavior:
```yaml
model:
  decoding_strategy: "autoregressive"  # or "maskgit"
  maskgit:
    num_decode_iterations: 10
    mask_schedule: "cosine"  # extensible: register new schedules as needed
    length_head_hidden_dim: 256
```

`inference.prediction_method` is only relevant for AR mode (`greedy` vs. `constrained`). When `decoding_strategy: maskgit`, the prediction method is implicitly the iterative unmasking loop. Sequence length is predicted by the length head, not configured.

## Files to Modify

| Component | File | Change |
|---|---|---|
| Decoder layer | `alphanovo/model/rope.py` | Add `causal` param to `RoPEDecoderLayer` (padded SDPA path) |
| Decoder | `alphanovo/model/decoder.py` | Add `causal` param, MaskGIT masking logic, GT cumulative mass |
| Main model | `alphanovo/model/alphanovo.py` | Branch training_step/validation_step for MaskGIT loss |
| Inference | `alphanovo/model/mixins/inference.py` | Add `_maskgit_decode` iterative unmasking method |
| Constraints | `alphanovo/model/constraints.py` | New mass-budget constraint for parallel unmasking |
| HF generation | `alphanovo/model/mixins/generation.py` | Skip HF `generate()` when using MaskGIT |
| Model config | `config/model/alphanovo.yaml` | Add `decoding_strategy` + `maskgit` block |
| Test config | `config/model/test.yaml` | Mirror changes for testing |
| Length head | `alphanovo/model/alphanovo.py` (or new file) | MLP head on encoder latent for length prediction |
| Model init | `alphanovo/runtime/mixins.py` | Pass new config to decoder + length head |
| Tests | `tests/unit/test_*.py` | New tests for bidirectional decoding, masking, iterative inference, length head |

## Resolved Questions

1. **Sequence length** → Predicted by a length head on the encoder latent. No manual estimation.
2. **Mask schedule** → Cosine as default, but designed as extensible (register new schedules). Tuning this is expected.
3. **Cross-attention** → Unchanged. Only self-attention switches to bidirectional. Cross-attention already attends to all encoder positions without a causal mask.
4. **Training strategy** → Train from scratch. No AR fine-tuning.
5. **Confidence scoring** → Store per-position scores, aggregate with product (AR default) for now. Designed for future iteration — per-position scores always available.
6. **Mixed training** → Not planned. Use one strategy or the other, never both.
7. **Length prediction** → Included from the start (decision 8).

## Remaining Open Questions

None — all decisions resolved. Ready for planning.
