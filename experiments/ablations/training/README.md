# Training ablations

The [training variants](../README.md) change one component or a specified pair
relative to `baseline`. Each uses the same validation set, seed, effective batch
and budget of 58,144 optimizer updates, derived from 10 epochs on MetaPTCM.
`base.yaml` defines the reference model and training settings; variant YAMLs
contain the differences. `max_steps` sets that budget; `max_epochs: -1` disables
the epoch cap.

Run from the repository root. Preview a configuration with `--cfg job --resolve`,
then smoke the selected variant before production:

```bash
uv run --no-sync python -m scripts.train --multirun \
  +ablations/training=rope_off +ablations/training/smoke=quick

uv run --no-sync python -m scripts.train --multirun \
  +ablations/training=rope_off +ablations/training/production=reference
```

Use [relaunch.sh](../relaunch.sh) to verify smokes and run the complete study.
Hydra/Submitit saves resolved configurations, logs and checkpoints per run.
Keep the checkout unchanged until its jobs finish.

The `production=massive` preset trains the reference architecture on a finalized,
balanced MASSIVE corpus. Set `ALPHANOVO_MASSIVE_DATA_ROOT` and
`ALPHANOVO_METAPTCM_EVAL_ROOT` to select its training data and shared validation
split. MASSIVE uses the same optimizer-update budget derived from 10 epochs on
MetaPTCM.
