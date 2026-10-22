# Test suite notes.

## Layout

- `external_model_evals/` mirrors the prediction parsing and adapter modules in
  `external_model_evals/` at the repository root.
- `benchmark/` covers curated-input contracts, scoring, uncertainty and reporting.
  Data preparation tests live under `tests/runtime/preparation/` in the private
  [baseline repository](https://github.com/BorgwardtLab/alphanovo_baselines).
- `unit/` covers individual AlphaNovo components.
- `integration/` covers interactions between AlphaNovo components.

Run the external-model package tests from the repository root:

```bash
uv run pytest tests/external_model_evals/
```

Submit the GPU and distributed tests with the shared site launchers:

```bash
make test-cluster SITE=hyde  # also dais or raven
make test-cluster SITE=dais SUBMIT_ARGS="--dry-run"
uv run python -m alphanovo.cli.submit tests --launcher slurm_raven_a100_tests
```

Override resources with `SUBMIT_ARGS="--override resources.timeout_min=120"`.
For a smaller allocation, update both `resources.gpus_per_node` and
`resources.gpus_per_task`; the GPU tests skip when devices are unavailable.
The runner caps parallel pytest workers at the allocated CPUs and eight workers,
then runs the distributed tests in a separate serial process.
