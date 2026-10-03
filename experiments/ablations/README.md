# Ablation studies

## Baseline

The [baseline](training/base.yaml) follows the recorded configuration of AlphaNovo run
[410748](https://forge.coreweave.com/wandb/BorgwardtLab/alphapeptseq/runs/410748).
It trains on the MetaPTCM v0.8.3 PTM split with PeptDeep expansion and validates
on a fixed *Monodelphis domestica* dataset.

- **Model:** width 512, 9 encoder layers and 9 layers per decoder; joint N-to-C
  and C-to-N decoding; half-head RoPE, multislope geometry, z=1/z=2 precursor
  pseudopeaks, and up to 800 peaks.
- **Objectives and regularization:** token cross-entropy plus fragment annotation
  and composition losses (weight 0.2 each), annotation-aware augmentation, and
  token dropout 0.2. Contrastive loss is disabled.
- **Training:** Muon, 58,144 updates, effective batch 8192, seed 3407.

All training studies retain the same validation dataset and update budget.

## Ablated components

The study is seven models: the baseline above and these six ablations.

| Component and change | Why |
| --- | --- |
| [RoPE: off](training/rope_off.yaml) | Measure the contribution of mass-aware attention. |
| [Precursor pseudopeaks: both off](training/pseudo_none.yaml) | Test the value of precursor-mass anchors. |
| [RoPE and precursor pseudopeaks: all off](training/rope_off_pseudo_none.yaml) | Test whether precursor-mass anchors compensate for removing mass-aware attention. |
| [Auxiliary losses: both off](training/loss_ce_only.yaml) | Measure the combined value of fragment and composition supervision over token cross-entropy alone. |
| [Decoder direction: C-to-N only](training/direction_c_to_n_train.yaml) | Measure the benefit of the joint directional model. |
| [Training-data expansion: off](training/bootstrap_none.yaml) | Measure the combined value of observed-noise and PeptDeep expansion over observed-only training. |

Training commands: [training/README.md](training/README.md).

## Inference comparisons

These reuse the trained checkpoints and require no additional training.

| Component and change | Why |
| --- | --- |
| [Precursor metadata: isolation window vs 50 ppm](inference/metadata_window.yaml) | Measure the advantage of isolation-window metadata using identical spectra, weights, and scoring. |
| [Decoder selection: N-to-C, C-to-N, pooled](inference/direction_pooled.yaml) | Measure the benefit of pooling at ten beams total: ten for one decoder or five per decoder. |
| [Beam search: off](inference/no_beam_search.yaml) | Measure the value of search over one constrained greedy candidate per decoder. |
| [Evaluation regime: tryptic, nontryptic, phospho, HLA, PTM](inference/holdouts.yaml) | Check whether the training ablations transfer across peptide regimes. |

Setup and commands: [inference/README.md](inference/README.md).

Paired confidence intervals and separate training/inference plots:
[figures/README.md](figures/README.md). Validation is primary; the species test
panel is reported separately, using the same beam settings.
