The deferred pilot runs after training completes. Its JSON specification declares
the checkpoint directory, architecture, dataset panel and destination:

```json
{
  "variant": "baseline",
  "checkpoint_root": "/absolute/training/output/checkpoints",
  "output_root": "/absolute/logs/ablations/inference/baseline",
  "inputs": "/absolute/inputs.yaml",
  "studies": ["directions", "holdouts"],
  "target_steps": 58144
}
```

`inputs` follows the existing explicit checkpoint/dataset schema and must declare
the selected variant. For the other training ablations, use `studies: ["holdouts"]`.
Every path in the JSON must be absolute.

Run from the repository root and submit the pilot through the shared Hydra
entry point, dependent on the training job and training smoke matrix:

```bash
uv run --no-sync python -m experiments.ablations.launch -m \
  task=inference_pilot task.spec=/absolute/spec.json \
  +hydra.launcher.additional_parameters.dependency=afterok:TRAIN_JOB:SMOKE_JOB
```

The default launcher requests one GPU and one SLURM task. It verifies the exact final optimizer
step and boundary, copies the selected checkpoint into its own output directory,
and writes `full/manifest.json`. It then tests each distinct inference profile on
one eight-spectrum batch, retaining the full decoding parameters, and requires
nonempty predictions and finite metrics. Only successful pilots write `pilot.json`.

Submit the full evaluations with an `afterok` dependency on the pilot:

```bash
uv run --no-sync python -m experiments.ablations.launch -m \
  task=inference task.manifest=/absolute/OUTPUT_ROOT/full/manifest.json \
  'task.index=range(0,16)' hydra.launcher.array_parallelism=2 \
  +hydra.launcher.additional_parameters.dependency=afterok:PILOT_JOB
```

Use `range(0,16)` for the baseline's four-species direction and holdout
comparisons, or `range(0,4)` for another training variant's four-species holdout
comparison. Source training outputs and shared inputs are read-only.
