---
title: "feat: add MaskGIT decoding strategy"
type: feat
date: 2026-03-25
brainstorm: docs/brainstorms/2026-03-25-maskgit-brainstorm.md
---

# feat: Add MaskGIT Decoding Strategy

## Overview

Add MaskGIT (masked generative decoding) as a config-driven alternative to autoregressive decoding in AlphaNovo. A single config toggle (`decoding_strategy: maskgit`) switches the entire pipeline: bidirectional self-attention in the decoder, masked cross-entropy training with cosine schedule, length prediction head, and iterative parallel unmasking at inference with precursor mass constraints.

## Problem Statement / Motivation

The current pipeline is purely autoregressive — the decoder generates peptide tokens left-to-right with causal self-attention. This has two limitations:
1. **Sequential inference**: ~30 steps per peptide, each requiring a full forward pass
2. **Unidirectional context**: Each position can only attend to earlier positions, missing bidirectional context that could resolve ambiguous amino acids

MaskGIT addresses both: it predicts all positions in parallel over ~10 iterations and uses bidirectional self-attention so every position sees the full sequence context.

## Proposed Solution

Implement MaskGIT as a **mode within the existing model** (Approach A from brainstorm). One config toggle switches:
- Decoder self-attention: causal → bidirectional (`is_causal` param)
- Training: teacher-forced CE → masked-position CE with cosine schedule
- Inference: autoregressive loop → iterative parallel unmasking
- New components: length prediction head, mass-budget constraint, per-position confidence scoring

No new model classes. Same encoder, same decoder class, same weights structure (plus one small length head MLP).

## Technical Approach

### Architecture Changes

```
Encoder (unchanged)
  │
  ├── latent_spectrum[:, 0, :] ──► Length Head (new MLP) ──► predicted_length
  │
  └── memories ──► Decoder (causal=False for MaskGIT)
                      │
                      ├── Training: masked CE loss at masked positions
                      └── Inference: iterative unmasking with mass constraints
```

### Implementation Phases

#### Phase 1: Bidirectional Decoder Foundation

Make the decoder capable of bidirectional self-attention without breaking the existing AR path.

**1.1 Add `causal` parameter to `RoPEDecoderLayer`**
- File: `alphanovo/model/rope.py`
- Line 647: `F.scaled_dot_product_attention(q, k, v, is_causal=True, ...)` → use `self.causal`
- Add `causal: bool = True` to `__init__`, store as `self.causal`
- Default `True` preserves all existing behavior

**1.2 Propagate `causal` through `PeptideDecoder`**
- File: `alphanovo/model/decoder.py`
- Add `causal: bool = True` to `PeptideDecoder.__init__`
- Pass to each `RoPEDecoderLayer` constructor in the layer stack

**1.3 Decouple cumulative mass computation for RoPE**
- File: `alphanovo/model/decoder.py`, `forward` method (lines 300-318)
- Currently both embeddings and RoPE cumulative mass use `embed_tokens` (the masked version)
- For MaskGIT: compute RoPE cumulative mass from the **original GT tokens**, not the masked input
- The amino acid embeddings still use the masked input (the model must learn to predict from masked context)
- Add a `gt_tokens` parameter to `forward()` that, when provided, is used for cumulative mass instead of `embed_tokens`
- AR mode: `gt_tokens=None` → existing behavior (cumulative mass from `embed_tokens`)
- MaskGIT mode: `gt_tokens=original_tokens` → RoPE uses correct mass positions

```python
# Current (coupled):
cum_mass = compute_cumulative_mass(embed_tokens, self.token_masses)

# After (decoupled):
mass_source = gt_tokens if gt_tokens is not None else embed_tokens
cum_mass = compute_cumulative_mass(mass_source, self.token_masses)
```

**1.4 Tests**
- File: `tests/unit/test_decoder.py` (new or extend existing)
- Test that `causal=True` produces identical output to current behavior
- Test that `causal=False` allows bidirectional attention (a masked position attends to future positions)
- Test that `gt_tokens` parameter correctly decouples RoPE from masked input
- Test that AR path is completely unchanged (regression)

**Acceptance criteria:**
- [x]`RoPEDecoderLayer` accepts `causal` parameter, defaults to `True`
- [x]`PeptideDecoder` accepts `causal` parameter, passes to all layers
- [x]`forward()` accepts optional `gt_tokens` for cumulative mass
- [x]All existing tests pass unchanged
- [x]New tests verify bidirectional attention works

---

#### Phase 2: MaskGIT Training Pipeline

Implement the training objective: mask scheduling, masked cross-entropy loss, and the length prediction head.

**2.1 Mask schedule abstraction**
- File: `alphanovo/model/masking.py` (new file)
- Implement a `MaskSchedule` base + `CosineMaskSchedule` class
- `sample_mask_ratio(batch_size) -> Tensor[B]`: samples a mask ratio per sample from the schedule distribution
- `create_mask(tokens, mask_ratio, special_token_ids) -> BoolTensor[B, L]`: generates mask, never masking special tokens
- Design for extensibility: new schedules register as subclasses or a simple registry dict
- Standard MaskGIT cosine schedule: `mask_ratio ~ arccos(uniform(0,1)) * 2/pi` (per sample)

**2.2 MaskGIT masking in decoder forward**
- File: `alphanovo/model/decoder.py`
- When `decoding_strategy == "maskgit"` and `self.training`:
  - Apply mask schedule to input tokens (replace with `<mask>`)
  - **Replace** token_dropout (not compose with it) — MaskGIT masking IS the training signal
  - Embed the masked tokens for decoder input
  - Compute RoPE cumulative mass from GT tokens (via `gt_tokens` parameter from Phase 1)
- Return the mask tensor alongside logits so the loss can be computed at masked positions only

**2.3 Length prediction head**
- File: `alphanovo/model/alphanovo.py` (add as a module in `AlphaNovo.__init__`)
- Small MLP: `Linear(dim_model, hidden_dim) → ReLU → Linear(hidden_dim, max_length)`
- Input: encoder latent spectrum token `encoder_output[:, 0, :]`
- Output: logits over length classes (1 to `max_length`)
- Loss: cross-entropy with target = actual sequence length (count of non-padding, non-special tokens)
- Only instantiated when `decoding_strategy == "maskgit"`

**2.4 MaskGIT training step branch**
- File: `alphanovo/model/alphanovo.py`, `training_step`
- Branch on `self.decoding_strategy`:

```python
if self.decoding_strategy == "maskgit":
    # Length prediction loss
    length_logits = self.length_head(memories[:, 0, :])
    length_loss = F.cross_entropy(length_logits, gt_lengths)

    # Masked decoding
    mask = self.mask_schedule.create_mask(gt_tokens, mask_ratio, self.special_token_ids)
    masked_tokens = gt_tokens.clone()
    masked_tokens[mask] = self.alphabet.mask_idx

    logits, _ = self.decoder(
        masked_tokens, precursors, memories, mem_masks, encoder_mz,
        gt_tokens=gt_tokens,  # for RoPE cumulative mass
    )

    # Loss only at masked positions (exclude precursor at position 0)
    token_logits = logits[:, 1:, :]  # skip precursor position
    maskgit_loss = F.cross_entropy(
        token_logits[mask], gt_tokens[mask], ignore_index=self.alphabet.pad_idx
    )
    loss = maskgit_loss + length_loss
else:
    # existing AR training step (unchanged)
```

**2.5 Tests**
- File: `tests/unit/test_masking.py` (new)
- Test cosine schedule distribution (mask ratios follow expected distribution)
- Test that special tokens are never masked
- Test that mask creates correct proportion of masked positions
- File: `tests/unit/test_length_head.py` (new)
- Test length head output shape: `(B, max_length)`
- Test length head training with known lengths
- File: `tests/unit/test_alphanovo.py` (extend)
- Test MaskGIT training step produces a loss
- Test that MaskGIT training step does NOT use token_dropout
- Test that AR training step is unchanged

**Acceptance criteria:**
- [x]`CosineMaskSchedule` samples ratios and creates masks correctly
- [x]Schedule is extensible (easy to add linear, uniform, etc.)
- [x]Length head predicts sequence length from encoder latent
- [x]MaskGIT `training_step` computes masked CE + length CE loss
- [x]`token_dropout` is disabled when `decoding_strategy == "maskgit"`
- [x]AR `training_step` unchanged

---

#### Phase 3: MaskGIT Inference

Implement iterative parallel unmasking with mass constraints and confidence scoring.

**3.1 Iterative unmasking method**
- File: `alphanovo/model/mixins/inference.py`
- New method: `_maskgit_decode(self, batch, encoder_outputs, ...)`
- Algorithm:
  1. Predict length from encoder latent → `L`
  2. Initialize: all `L` positions set to `<mask>`, place `<eos>` at position `L+1`
  3. For `t` in `1..T` iterations:
     a. Forward pass through bidirectional decoder
     b. At each still-masked position, get top-1 prediction and its softmax probability
     c. Compute number to unmask this iteration: `k = ceil(num_masked * schedule(t/T))`
     d. Sort masked positions by confidence (descending)
     e. Apply mass-budget constraint: reject candidates that would violate precursor mass tolerance
     f. Unmask top-k positions that pass constraints, record per-position scores
     g. Update cumulative mass for next iteration
  4. Return `InferenceOutput` with predictions, per-position scores, and aggregate confidence

**3.2 Mass-budget constraint for parallel unmasking**
- File: `alphanovo/model/constraints.py`
- New class: `MaskGITMassConstraint`
- At each iteration, computes:
  - `unmasked_mass`: sum of masses of already-unmasked tokens
  - `candidate_mass`: mass of each candidate token at each masked position
  - `remaining_budget`: `precursor_mass - unmasked_mass - candidate_mass`
  - Reject if `remaining_budget < 0` (would exceed precursor mass) or if `remaining_budget` is too large to be filled by remaining masked positions (using min amino acid mass)
- Note: this is approximate (can't enumerate all future unmaskings). The final sequence is checked against precursor mass tolerance and filtered if it doesn't match.

**3.3 Per-position confidence scoring**
- File: `alphanovo/model/outputs.py`
- Add `aa_scores: torch.Tensor | None = None` to `InferenceOutput` — shape `(B, L)`, softmax probability at the iteration each token was unmasked
- Update `to_cpu()`, `concat()`, `to_df()` to handle `aa_scores`
- Aggregate confidence (for `conf` field): product of `aa_scores` by default
- File: `alphanovo/model/mixins/inference.py`
- Store per-position score when each token is unmasked
- Compute aggregate at the end

**3.4 Inference dispatch**
- File: `alphanovo/model/alphanovo.py`, `inference_step` (lines 346-408)
- Add `"maskgit"` branch that calls `_maskgit_decode`
- When `decoding_strategy == "maskgit"`, ignore `prediction_method` (it's AR-only)

**3.5 Tests**
- File: `tests/unit/test_maskgit_inference.py` (new)
- Test iterative unmasking produces valid token sequences
- Test that the number of unmasked positions increases monotonically per iteration
- Test mass-budget constraint rejects over-budget candidates
- Test per-position scores are in (0, 1] and aggregate equals their product
- Test early stopping when all positions are unmasked before T iterations
- Test with batch of different predicted lengths (padding handling)
- File: `tests/unit/test_constraints.py` (extend)
- Test `MaskGITMassConstraint` with known masses

**Acceptance criteria:**
- [x]`_maskgit_decode` produces valid peptide predictions
- [x]Iterative unmasking respects cosine schedule for number of tokens unmasked per step
- [x]Mass-budget constraint prevents precursor mass violations
- [x]Per-position scores stored in `InferenceOutput.aa_scores`
- [x]Aggregate confidence computed as product of per-position scores
- [x]Early stopping when all positions unmasked
- [x]Handles variable predicted lengths within a batch

---

#### Phase 4: Config, Integration & Guard Rails

Wire everything together and add safety checks.

**4.1 Config YAML**
- File: `config/model/alphanovo.yaml`
```yaml
decoding_strategy: "autoregressive"  # or "maskgit"
maskgit:
  num_decode_iterations: 10
  mask_schedule: "cosine"
  length_head_hidden_dim: 256
```
- File: `config/model/test.yaml` — mirror with smaller values (`length_head_hidden_dim: 16`)

**4.2 Model initialization**
- File: `alphanovo/runtime/mixins.py`, `_initialize_alphanovo_model`
- Pass `causal` (derived from `decoding_strategy`), `decoding_strategy`, and `maskgit` sub-config to model constructor
- File: `alphanovo/model/alphanovo.py`, `__init__`
- Accept new params, conditionally create length head and mask schedule
- Set `self.decoder.causal` based on `decoding_strategy`

**4.3 Validation step**
- File: `alphanovo/model/alphanovo.py`, `validation_step`
- When `decoding_strategy == "maskgit"`:
  - Validation loss: teacher-forced MaskGIT loss with fixed mask ratio (0.5)
  - Validation inference: full iterative decoding for metric computation
  - Existing metrics (`PeptideRecovery`, `AminoAcidMetric`, `MassER`) operate on final predicted sequences — no changes needed

**4.4 Guard rails**
- File: `alphanovo/model/alphanovo.py`, `__init__` or a validation method
- Error if `decoding_strategy == "maskgit"` and `reverse == True` (bidirectional makes directionality meaningless)
- Error if `decoding_strategy == "maskgit"` and `token_dropout > 0` (MaskGIT masking replaces token dropout)
- Error if `decoding_strategy == "maskgit"` and `varlen == True` (bidirectional varlen flash-attn not implemented yet)
- Warning if `prediction_method` is set when `decoding_strategy == "maskgit"` (ignored)

**4.5 End-to-end tests**
- File: `tests/unit/test_alphanovo.py` (extend)
- Test full training step with MaskGIT config
- Test full validation step with MaskGIT config
- Test full inference step with MaskGIT config
- Test that AR config produces identical behavior to current (regression)
- Test invalid config combinations raise errors

**Acceptance criteria:**
- [x]Config YAML has `decoding_strategy` and `maskgit` block
- [x]Model initializes correctly with `decoding_strategy: maskgit`
- [x]Validation step works with MaskGIT (loss + inference)
- [x]Invalid config combos (reverse+maskgit, token_dropout+maskgit) raise errors
- [x]All existing AR tests pass unchanged
- [x]End-to-end training → inference → metrics pipeline works with MaskGIT

## Edge Cases & Failure Modes

**Masking/Unmasking:**
1. **All tokens unmasked before T iterations**: Early stopping — skip remaining iterations (handled in Phase 3.1)
2. **Mass constraint rejects ALL candidates at a position**: Leave the position masked for the next iteration. If still masked after final iteration, fall back to argmax (ignoring constraint) and flag the sequence as low-confidence
3. **Mask ratio samples 0.0 or 1.0**: Clamp mask ratio to `[0.1, 0.9]` to ensure the model always sees some masked and some unmasked tokens during training

**Length prediction:**
4. **Predicted length = 0 or exceeds max_length**: Clamp to `[1, max_length]`
5. **Predicted length much shorter than actual**: The model will have fewer positions to work with — some amino acids will be missed. This is expected and reflects in metrics (not a crash)
6. **Predicted length much longer than actual**: Extra positions remain as `<mask>` or get filled with low-confidence predictions. Post-process: trim trailing masks/low-confidence tokens before `<eos>`

**Batch handling:**
7. **Different predicted lengths in a batch**: Pad all sequences to the max predicted length in the batch. Track per-sample lengths to exclude padding from loss and metrics
8. **Empty batch or single-sample batch**: Should work — no special handling needed

**Feature interactions:**
9. **DDP**: MaskGIT loss and length loss are both standard cross-entropy — `sync_dist=True` works the same way. No distributed collectives needed beyond what Lightning provides
10. **Mixed precision (AMP)**: Same architecture, same ops — AMP should work unchanged
11. **Varlen flash-attention**: MaskGIT initially only supports padded SDPA path. Error if `varlen=True` and `decoding_strategy=maskgit` (Phase 4.4 guard rail). Can be added later.
12. **Gradient accumulation**: No interaction — MaskGIT training step returns a standard scalar loss

## Alternative Approaches Considered

See [brainstorm](../brainstorms/2026-03-25-maskgit-brainstorm.md) for full discussion.

- **Approach B (Parallel model class)**: Rejected — too much duplication, harder to compare
- **Approach C (Strategy pattern)**: Rejected for now — over-engineered for two strategies. **Revisit if a third decoding strategy is added.**

## Dependencies & Prerequisites

- No new external dependencies
- Requires PyTorch >= 2.0 for `F.scaled_dot_product_attention` with `is_causal` parameter (already required)
- The `<mask>` token already exists in the vocabulary (`alphabet.mask_idx`)

## Risk Analysis & Mitigation

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Bidirectional toggle breaks AR path | Low | High | `causal=True` default, regression tests |
| GT cumulative mass decoupling introduces subtle bugs | Medium | High | Explicit tests comparing RoPE values with/without `gt_tokens` |
| Mass constraint too restrictive (rejects valid peptides) | Medium | Medium | Approximate constraint during unmasking, strict check on final sequence only |
| Length prediction inaccurate | Medium | Medium | Over-predict slightly (add margin), let EOS handling trim |
| Variable predicted lengths in a batch cause padding issues | Medium | Medium | Pad all sequences to max predicted length within batch |

## References

### Internal
- Brainstorm: `docs/brainstorms/2026-03-25-maskgit-brainstorm.md`
- Decoder self-attention toggle: `alphanovo/model/rope.py:647`
- Token dropout / cumulative mass coupling: `alphanovo/model/decoder.py:300-318`
- Training step: `alphanovo/model/alphanovo.py:447`
- Inference dispatch: `alphanovo/model/alphanovo.py:346-408`
- Greedy decode loop: `alphanovo/model/mixins/inference.py:52-155`
- Encoder latent token: `alphanovo/model/encoder.py:151,235-247`
- Mass constraint: `alphanovo/model/constraints.py:22-112`
- Model initialization: `alphanovo/runtime/mixins.py:269-347`
- InferenceOutput: `alphanovo/model/outputs.py`
- Config: `config/model/alphanovo.yaml`, `config/model/test.yaml`

### External
- MaskGIT paper: Chang et al., "MaskGIT: Masked Generative Image Transformer" (CVPR 2022)
