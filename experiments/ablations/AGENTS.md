# Ablation verification

Keep agent verification instructions here. READMEs describe the scientific
workflow and its main commands.

Before a full inference launch, run one batch with the selected checkpoint,
training variant, inference profile and dataset settings. For example, for
`baseline`/`holdouts` on an unprocessed Arrow split:

```bash
check_root="$PWD/logs/ablations/inference/check"
uv run --no-sync python -m scripts.inference --multirun \
  +ablations/training=baseline +ablations/inference=holdouts \
  hydra/launcher=slurm_dais_gpu1 \
  inference.model.checkpoint=/absolute/baseline.ckpt \
  inference.peak_path=/absolute/tryptic/arrow_split \
  data.dataset_type=streaming loaders.is_preprocessed=false \
  debug.enable=true debug.limit_predict_batches=1 loaders.val_batch_size=8 \
  "inference.output_path=$check_root/results" "logs.path=$check_root" \
  "hydra.sweep.dir=$check_root/launcher"
```

Use a fresh directory and check for predictions and finite metrics. Select an
existing launcher for the target site.

Before full training, use the shared debug preset for a short run of the selected
variant. This example uses the DAIS development partition:

```bash
uv run --no-sync python -m scripts.train --multirun \
  +ablations/training=rope_off +ablations/training/full=reference \
  +debug@_global_=training hydra.launcher.partition=gpudev hydra.launcher.qos=null \
  hydra.launcher.mem_gb=64 hydra.launcher.timeout_min=15 \
  "hydra.sweep.dir=$PWD/logs/ablations/training-check" 'hydra.sweep.subdir=${ablation.name}'
```

Check training loss and decoded validation metrics in the CSV logs. Apply the
same procedure to sweeps and the `full=massive` preset, placing the debug override
after the experiment presets and using a separate output directory.

After changing figure code, render the affected panels and standalone legend as
PDF and PNG. Inspect the PNGs and the measured geometry in `layout.json`; retain
the supplied estimates, intervals, populations and denominators.
