# Test suite notes.

## Layout

- `external_model_evals/` mirrors the prediction parsing and adapter modules in
  `external_model_evals/` at the repository root.
- `benchmark/` covers benchmark scoring, orchestration, and cross-model workflows.
- `unit/` covers individual AlphaNovo components.
- `integration/` covers interactions between AlphaNovo components.

Run the external-model package tests from the repository root:

```bash
uv run pytest tests/external_model_evals/
```

To run the full test suite on multiple GPUs, run `sbatch ./tests/test.sh`

Select cluster resources with `make test-cluster SITE=hyde|dais|raven|viper`.
Viper selects two MI300A APUs and requires a ROCm environment.
Override SLURM parameters with `SBATCH_ARGS="..."`.
