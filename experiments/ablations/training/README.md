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
