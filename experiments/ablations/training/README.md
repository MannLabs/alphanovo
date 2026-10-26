# Training ablations

The [training variants](../README.md) change one component or a specified pair
relative to `baseline`. Each uses the same validation set, seed, effective batch
and budget of 58,144 optimizer updates, derived from 10 epochs on MetaPTCM.
The model and training settings inherit the shared project defaults. `base.yaml`
contains the study overrides; variant YAMLs specify the interventions.
Batch sizes use the shared B200 loader preset.
`max_steps` sets that budget; `max_epochs: -1` disables the epoch cap.

`model.decoder_directions` accepts `n_to_c`, `c_to_n`, or `both` (the default).
The C-to-N training variant selects `c_to_n`. The shared validation loss,
`val/valid_greedy_loss`, averages the active decoders' losses; for a single decoder,
it equals that decoder's loss.

Run from the repository root. Preview a configuration by replacing `--multirun`
with `--cfg job --resolve`. Submit a four-step, two-GPU check for the selected
variant through Hydra/Submitit:

```bash
uv run --no-sync python -m scripts.train --multirun \
  +ablations/training=rope_off +ablations/training/full=reference \
  +debug@_global_=training hydra.launcher.partition=gpudev hydra.launcher.qos=null \
  hydra.launcher.mem_gb=64 hydra.launcher.timeout_min=15 \
  "hydra.sweep.dir=$PWD/logs/ablations/smoke" 'hydra.sweep.subdir=${ablation.name}'
```

Check the short run's training loss and decoded validation metrics in its CSV logs
before submitting the full training run:

```bash
uv run --no-sync python -m scripts.train --multirun \
  +ablations/training=rope_off +ablations/training/full=reference \
  "hydra.sweep.dir=$PWD/logs/ablations/training" 'hydra.sweep.subdir=${ablation.name}'
```

For the complete training study, use a comma-separated variant sweep instead:

```bash
uv run --no-sync python -m scripts.train --multirun \
  +ablations/training=baseline,rope_off,pseudo_none,rope_off_pseudo_none,loss_ce_only,direction_c_to_n_train,bootstrap_none \
  +ablations/training/full=reference \
  "hydra.sweep.dir=$PWD/logs/ablations/training" 'hydra.sweep.subdir=${ablation.name}'
```

Check the same variants first by appending `+debug@_global_=training` after the
experiment presets and adding the `gpudev`, QoS, 64 GB and 15-minute overrides
shown above. Use a separate output directory for the short runs.
Choose fresh output directories when repeating these commands.

Hydra/Submitit saves resolved configurations, logs and checkpoints per run.
The full training preset requests one uninterrupted 24-hour allocation per variant,
with requeue, timeout retries and checkpoint resumption disabled. Keep the checkout
unchanged until its jobs finish.

The `full=massive` preset trains the reference architecture on a finalized,
balanced MASSIVE corpus. Set `ALPHANOVO_MASSIVE_DATA_ROOT` and
`ALPHANOVO_METAPTCM_EVAL_ROOT` to select its training data and shared validation
split. MASSIVE uses the same optimizer-update budget derived from 10 epochs on
MetaPTCM.

```bash
uv run --no-sync python -m scripts.train --multirun \
  +ablations/training=baseline +ablations/training/full=massive \
  "hydra.sweep.dir=$PWD/logs/ablations/massive-training" 'hydra.sweep.subdir=${ablation.name}'
```

For a short MASSIVE check, append `+debug@_global_=training` after
`+ablations/training/full=massive` and use the same launcher overrides shown above.
Select a separate output directory; its variant subdirectory is `massive_baseline`.
