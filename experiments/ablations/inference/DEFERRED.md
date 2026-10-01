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

Submit `deferred.sh SPEC.json` with one GPU and one SLURM task, dependent on the
training job and training smoke matrix. It verifies the exact final optimizer
step and boundary, copies the selected checkpoint into its own output directory,
and writes `full/manifest.json`. It then tests each distinct inference profile on
one eight-spectrum batch, retaining the full decoding parameters, and requires
nonempty predictions and finite metrics. Only successful pilots write `pilot.json`.

Submit the full evaluations using `evaluate.sh OUTPUT_ROOT/full/manifest.json`,
with an `afterok` dependency on the pilot and a capped array: `0-15%2` for the
baseline's four-species direction and holdout comparisons; `0-3%2` for each other
training variant's four-species holdout comparison. Source training outputs and
shared inputs are read-only.
