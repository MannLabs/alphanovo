# Training ablations

Run from the repository root with the existing `scripts/train.py` entry point.
The YAML presets contain the scientific settings; Hydra's Submitit launcher
submits capped SLURM arrays. Use `--multirun` even for one configuration.

| Configuration | Change from baseline |
| --- | --- |
| `baseline` | Reference setup from W&B run `410748`. |
| `rope_off` | Disable rotary position encoding. |
| `pseudo_none` | Disable precursor pseudo peaks. |
| `rope_off_pseudo_none` | Disable both. |
| `loss_ce_only` | Disable auxiliary objectives. |
| `direction_c_to_n_train` | Train only the C-to-N decoder. |
| `bootstrap_none` | Train on the original corpus without expansion. |

Every production run starts fresh, retains the 58,144 optimizer-update budget,
and uses an effective batch of 8,192: 512 per GPU, eight GPUs, accumulation two.
Runs are uninterrupted. Use a new launch for changed settings.

Preview the resolved settings without submitting:

```bash
uv run --no-sync python -m scripts.train \
  +ablations/training=baseline +ablations/training/production=reference \
  logs.path=logs/ablations/preview --cfg job --resolve
```

Smoke each intended variant first:

```bash
uv run --no-sync python -m scripts.train --multirun \
  '+ablations/training=baseline,rope_off,pseudo_none,rope_off_pseudo_none,loss_ce_only,direction_c_to_n_train,bootstrap_none' \
  +ablations/training/smoke=quick
uv run --no-sync python -m experiments.ablations.run verify-smoke \
  --output-root logs/ablations/training/smoke/quick/sweep/RUN/VARIANT/seed_3407/TASK
```

The smoke requests two B200s, 12 CPUs per GPU and 64 GiB for 15 minutes,
with one array task running at a time. It runs four optimizer updates and
decoded validation. Verify each task's native checkpoint and finite CSV metrics.

Launch the selected production variants after their smoke succeeds. Supply the
smoke array's SLURM job ID as the dependency; omit an already completed baseline
from the variant list when reusing its checkpoint.

```bash
uv run --no-sync python -m scripts.train --multirun \
  '+ablations/training=rope_off,pseudo_none,rope_off_pseudo_none,loss_ce_only,direction_c_to_n_train,bootstrap_none' \
  +ablations/training/production=reference \
  '+hydra.launcher.additional_parameters.dependency=afterok:SMOKE_JOB_ID'
```

Production requests one node with eight B200s, 12 CPUs per GPU and 512 GiB
for 24 hours. Array concurrency defaults to one. The launcher uses one process
per GPU and preserves full-node GPU visibility for Lightning's local ranks.
The launcher disables timeout retries and automatic SLURM requeue.

Each launch gets a timestamped sweep directory, with a separate directory for
each variant, seed and task. Hydra saves `.hydra/config.yaml`, `hydra.yaml`
and `overrides.yaml` alongside training logs and checkpoints. Submitit records
SLURM IDs and generated batch scripts in the sweep's `.submitit/` directory.
Cache locations are inherited from the submission environment; configure
machine-specific paths in your shell dotfiles. The active `uv` environment must
be available from compute nodes.
Submit from a fixed checkout and leave its code and configs unchanged until
the sweep finishes.

## MASSIVE baseline

Use a finalized, balanced materialization. The source dataset stays read-only.
Set `ALPHANOVO_MASSIVE_DATA_ROOT` to its root and
`ALPHANOVO_METAPTCM_EVAL_ROOT` to the directory containing the Monodelphis split.

```bash
uv run --no-sync python -m scripts.train --multirun \
  +ablations/training=baseline +ablations/training/production=massive \
  "data.training_data_path=$ALPHANOVO_MASSIVE_DATA_ROOT/train" \
  "data.validation_data_path=$ALPHANOVO_METAPTCM_EVAL_ROOT/Monodelphis_domestica" \
  +ablations/training/smoke=quick
```

Before the full run, repeat the smoke at production batch size and GPU count:

```bash
uv run --no-sync python -m scripts.train --multirun \
  +ablations/training=baseline +ablations/training/production=massive \
  "data.training_data_path=$ALPHANOVO_MASSIVE_DATA_ROOT/train" \
  "data.validation_data_path=$ALPHANOVO_METAPTCM_EVAL_ROOT/Monodelphis_domestica" \
  +ablations/training/smoke=quick \
  hydra/launcher=slurm_dais_b200_gpu_1node hydra.launcher.timeout_min=15 \
  compute.devices=8 loaders.train_batch_size=512 loaders.val_batch_size=512 \
  training.accumulate_grad_batches=2 debug.limit_train_batches=8 \
  data.hf_streaming.shuffle_buffer_size=1000000
```

Verify its smoke artifacts, then launch the full baseline with that job ID:

```bash
uv run --no-sync python -m scripts.train --multirun \
  +ablations/training=baseline +ablations/training/production=massive \
  "data.training_data_path=$ALPHANOVO_MASSIVE_DATA_ROOT/train" \
  "data.validation_data_path=$ALPHANOVO_METAPTCM_EVAL_ROOT/Monodelphis_domestica" \
  '+hydra.launcher.additional_parameters.dependency=afterok:PRODUCTION_SMOKE_JOB_ID'
```

The MASSIVE preset computes the epoch ceiling from `dataset_info.json` so the
same optimizer-update target governs completion. It retains the original
optimizer, validation cadence, effective batch and seed.
