# Training ablations

The existing baseline is reused. The six ablation variants retain 58,144
optimizer updates, effective batch size 8,192, and seed 3,407. Each requests the
baseline's eight-B200 allocation and runs bounded 22-hour sessions within a
24-hour job limit. A successful incomplete session saves at an optimizer boundary
and requeues its own array task, retaining checkpoints and W&B/Stonks identities.

The combined RoPE/pseudopeak ablation tests whether the two mass cues compensate
for each other.

Run the quick smoke matrix first, then prepare full configurations without
submitting them:

```bash
uv run --no-sync python -m experiments.ablations.training.run prepare \
  --output-root logs/ablations/training/study/full
```

Inspect each variant's `resolved-config.yaml`. To run a subset, repeat
`--variant rope_off` with the selected names. The baseline is excluded.

Submit the prepared array after the entire smoke array succeeds, selecting a
concurrency cap appropriate to the site's rules and current load:

```bash
uv run --no-sync python -m experiments.ablations.training.run submit \
  --manifest logs/ablations/training/study/full/manifest.json \
  --concurrency 2 --afterok SMOKE_ARRAY_JOB_ID
```

Each allocation executes its archived configuration. Source fingerprints record
provenance; source changes do not reject checkpoint continuation. Changing a
prepared configuration requires a fresh study. Failed sessions do not requeue
automatically.

The reference-baseline launcher also executes its archived `resolved-config.yaml`
and verifies its recorded digest on every allocation. Later edits to the training
presets leave the prepared baseline settings intact.

For the finalized MASSIVE derivative, submit the single-GPU smoke from the
repository root:

```bash
export ALPHANOVO_MASSIVE_DATA_ROOT=/dais/fs/scratch/phih/massive/metaptcm_deleaked/20261005T193114Z
export ALPHANOVO_METAPTCM_EVAL_ROOT=/dais/fs/scratch/mleb/alphanovo/metaptcm/v0.8.3_holdout10/validation_deleaked_by_species
mkdir -p logs/ablations/training/smoke
sbatch experiments/ablations/training/smoke/massive_deleaked.sh \
  "logs/ablations/training/smoke/massive_deleaked/$(date -u +%Y%m%dT%H%M%SZ)"
```

This runs the baseline architecture, auxiliary objectives and annotation-aware
augmentation for two optimizer steps, then resumes in a fresh process for two
more. Both sessions must produce finite training loss and decoded validation
metrics; `baseline/smoke-report.json` records verified checkpoint restoration and
progress. The job requests one B200, 12 CPUs and 64 GiB for at most 15 minutes.
Checkpoints, CSV/Stonks logs and caches stay under the repository's ignored logs.

The copied `evaluation_species/` directory lacks the parent `dataset_info.json`
required by the streaming loader. Use the original evaluation tree above; its
Monodelphis Arrow shard is byte-identical to the copy. Train only on `train/`,
keep context and RT conditioning disabled, and retain `excluded/` and
`unsupported/` solely as provenance. The explicit path overrides also replace
the MetaPTCM paths set by the baseline experiment.

Prepare one full MASSIVE baseline with the original 58,144-update budget:

```bash
uv run --no-sync python -m experiments.ablations.training.massive prepare \
  --data-root "$ALPHANOVO_MASSIVE_DATA_ROOT" \
  --evaluation-root "$ALPHANOVO_METAPTCM_EVAL_ROOT" \
  --output-root logs/ablations/training/massive_deleaked/full
```

The effective batch remains 8,192 (512 per GPU, eight B200s, accumulation two).
The epoch ceiling is computed from the training split metadata so the optimizer
target governs completion; this derivative needs a ceiling of 17 epochs. The
resolved configuration is archived and executed directly on every continuation.
W&B and Stonks share one run ID and retain their stores across allocations.

Before submission, repeat the smoke at production batch size and GPU count:

```bash
sbatch --partition=gpu --qos=g0008 --time=00:15:00 \
  --gres=gpu:b200:8 --ntasks-per-node=8 --mem=512G \
  experiments/ablations/training/smoke/massive_deleaked.sh \
  logs/ablations/training/smoke/massive_deleaked/production \
  --override compute.devices=8 \
  --override loaders.train_batch_size=512 \
  --override loaders.val_batch_size=512 \
  --override training.accumulate_grad_batches=2 \
  --override debug.limit_train_batches=8 \
  --override data.hf_streaming.shuffle_buffer_size=1000000
uv run --no-sync python -m experiments.ablations.training.massive submit \
  --manifest logs/ablations/training/massive_deleaked/full/manifest.json \
  --afterok PRODUCTION_SMOKE_JOB_ID
```

The full job requests eight B200s, 12 CPUs per rank and 512 GiB for 24 hours. Each
successful 22-hour session saves at an optimizer boundary and requeues only its
own recorded job until the target is reached. Failed or prematurely completed
sessions never requeue automatically. Source fingerprints record provenance;
changes to the prepared configuration require a fresh run.
