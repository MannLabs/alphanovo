# Test suite notes.

## Layout

- `benchmark/` covers AlphaNovo inference, standardized prediction scoring,
  paired uncertainty and benchmark figures.
- Native prediction formatting and data preparation tests live under
  `tests/runtime/` in the private
  [baselines repository](https://github.com/BorgwardtLab/alphanovo_baselines).
- `unit/` covers individual AlphaNovo components.
- `integration/` covers interactions between AlphaNovo components.

Submit the GPU and distributed tests with the native Submitit site presets in `config/submitit/`:

```bash
make test-cluster SITE=hyde  # also dais, raven or viper
make test-cluster SITE=dais SUBMIT_ARGS="--dry-run"
make test-cluster SITE=raven
```

Override resources with `SUBMIT_ARGS="--override resources.timeout_min=120"`.
For a smaller allocation, update both `resources.gpus_per_node` and
`resources.slurm_gpus_per_task`; the GPU tests skip when devices are unavailable.
The runner caps parallel pytest workers at the allocated CPUs and eight workers,
then runs the distributed tests in a separate serial process.

Viper selects two MI300A APUs and requires a ROCm environment.
