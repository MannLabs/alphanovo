# Ablation studies

These studies measure which model components, training inputs and inference
settings contribute to peptide sequencing accuracy. The baseline trains jointly
in both peptide directions on MetaPTCM with observed-noise and PeptDeep expansion.
All training variants share the validation set and a budget of 58,144 optimizer
updates, derived from 10 epochs on MetaPTCM.

| Training variant | Change from baseline |
| --- | --- |
| `rope_off` | Remove mass-aware rotary attention. |
| `pseudo_none` | Remove precursor pseudopeaks. |
| `rope_off_pseudo_none` | Remove both. |
| `loss_ce_only` | Remove fragment annotation and composition objectives. |
| `direction_c_to_n_train` | Train only the C-to-N decoder. |
| `bootstrap_none` | Train on observed spectra without expansion. |

[Inference comparisons](inference/README.md) reuse those checkpoints to compare
precursor metadata, decoder selection and beam budgets across peptide regimes.
[Figures](figures/README.md) report absolute peptide recall across ablations and
beam budgets; validation and test datasets are separate comparisons.

Launch studies directly through Hydra/Submitit from the repository root. Follow
the [training commands](training/README.md) to check a short run and train selected
variants, then the [inference commands](inference/README.md) to prepare and submit
saved evaluation configurations. Supply checkpoint, dataset and output paths
when composing each config; [species_panel.yaml](inference/species_panel.yaml)
lists the test datasets. Prepare a small analysis index of datasets and config
directories, then select cohorts and bootstrap settings in a figure study.

See [isolation-window analysis](isolation_window/README.md) for the metadata comparison.
