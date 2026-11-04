# SLURM launcher configs

Select one launcher per cluster and partition from the repository root:

```bash
uv run python -m scripts.train --multirun hydra/launcher=slurm_dais_gpu1
```

DAIS uses `slurm_dais_gpu` for exclusive allocations and `slurm_dais_gpu1` for
shared, single-node allocations. Both default to one GPU. Choose GPU types,
task counts, memory and run duration through overrides or experiment configs.
The ablation full-training preset supplies its B200 resource request.

Raven has separate A100 presets for its exclusive `gpu` and shared `gpu1`
partitions. MPIB presets select the H100 or L40S partitions. Viper presets select
shared or exclusive CPU partitions, or MI300A allocations; use a ROCm environment
for MI300A jobs. `local` runs jobs locally.

See the [Viper CPU guide](https://docs.mpcdf.mpg.de/doc/computing/viper-user-guide.html)
and [Viper GPU guide](https://docs.mpcdf.mpg.de/doc/computing/viper-gpu-user-guide.html)
for its partition and GRES interface.

## Resource overrides

Select a B200 on DAIS:

```bash
uv run python -m scripts.train --multirun hydra/launcher=slurm_dais_gpu1 \
  compute.devices=1 hydra.launcher.additional_parameters.gres=gpu:b200:1
```

For two H200 GPUs with one SLURM task per GPU:

```bash
uv run python -m scripts.train --multirun hydra/launcher=slurm_dais_gpu1 \
  compute.devices=2 hydra.launcher.tasks_per_node=2 \
  hydra.launcher.cpus_per_task=8 hydra.launcher.mem_gb=480 \
  hydra.launcher.additional_parameters.gres=gpu:h200:2
```

Request two MPIB nodes by overriding the queue preset and training configuration:

```bash
uv run python -m scripts.train --multirun hydra/launcher=slurm_mpib_h100_hpcl94g \
  hydra.launcher.nodes=2 compute.num_nodes=2
```

MIG selections use the `p.hpcl91` preset with an explicit slice type:

```bash
uv run python -m scripts.train --multirun hydra/launcher=slurm_mpib_h100_hpcl91 \
  hydra.launcher.gpus_per_node=6 hydra.launcher.gpus_per_task=6 \
  +hydra.launcher.additional_parameters.gres=gpu:h100_pcie_2g.20gb:6 \
  compute.devices=6
```

Use `gpu:h100_pcie_1g.10gb:16` and set both GPU counts and `compute.devices` to
`16` for the smaller slices. Keep MIG jobs on one node.
