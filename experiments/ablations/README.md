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
[Figures](figures/README.md) report paired accuracy differences; validation and
test datasets are separate comparisons.

[relaunch.sh](relaunch.sh) runs the complete workflow: training smokes, training,
inference smokes, inference and figures. Its stages can also run individually.
Supply checkpoint/dataset paths in an [input YAML](inference/inputs.example.yaml)
and cohorts/bootstrap settings in a figure study. Run from the repository root
and keep the checkout unchanged while its jobs run.

See [training](training/README.md) for individual launches and
[isolation-window analysis](isolation_window/README.md) for the metadata comparison.
