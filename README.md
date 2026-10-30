# AlphaNovo

De novo peptide sequencing with a shared spectrum encoder and two directional
peptide decoders. Start with the [benchmark overview](docs/benchmark-overview.md)
for the flow from source spectra to model comparisons and figures. The
[benchmark guide](experiments/benchmark/README.md) provides commands and configuration.
Shared benchmark preparation lives under `experiments/benchmark/`. External model
execution and model-specific prediction formatting live in the private
[baselines repository](https://github.com/BorgwardtLab/alphanovo_baselines).

## Setup

With `uv` installed, run from the repository root:

```bash
uv sync --extra dev
uv run pre-commit install
```

Python requirements and dependencies are defined in [pyproject.toml](pyproject.toml).
Dataset paths and cluster settings are configured under `config/`; override them
for your installation.

## Training

```bash
uv run python scripts/train.py
```

Training evaluates the shared encoder once per batch and minimizes the mean of
the N-to-C and C-to-N decoder losses. Validation reports both directions and fused
metrics. Set `training.gradient_cosine_interval` to a step interval to log shared
encoder gradient similarity, or `null` to disable it.

For a cluster run, select a [Submitit launcher](config/hydra/launcher/README.md):

```bash
uv run python scripts/train.py hydra/launcher=slurm_raven_a100_gpu1 --multirun
```

Experiment overrides live under `experiments/`. Run Hydra commands from the
repository root so that its configuration search path resolves correctly.

## Inference

```bash
uv run python scripts/inference.py \
  inference.model.checkpoint=outputs/checkpoints/model.ckpt \
  inference.peak_path=data/evaluation.hdf \
  inference.output_path=outputs/inference \
  data.dataset_type=in_memory
```

The run writes `<name>_predictions.csv` with one row per predicted peptide;
beam search yields several candidates per spectrum, ranked by `beam_rank`.
Native predictions retain token IDs in `peptide_prediction` and native
`source_file`/`spec_idx` identifiers. The private benchmark formatter uses the
prepared-file mapping and saved vocabulary to derive benchmark entry IDs and
exact residue masses. `sequence_with_bags` marks
residues whose order the fragments do not resolve, and `pif`, `sequence_coverage`,
`sequence_gini`, `normalized_count` and `mass_accuracy` describe how well the candidate's
fragments explain the spectrum. `inference.save_speclib=true` additionally writes
`<name>.hdf`, an alphabase SpecLibFlat holding the candidate spectra with dense fragment
matrices. Both outputs use the existing alphabase matching, dense conversion and
precursor metrics, with its default tolerance and last matching peak per dense cell.
Annotation prepares one library; HDF export saves its existing dense matrices.
All observed peaks and available source metadata are preserved in the export.
Annotation and export retain AlphaNovo's restriction to peptides of 1–50
residues. For a single residue, alphabase returns NaN for sequence coverage and
normalized count because there are no cleavage sites.

Use a joint-decoder checkpoint with the regular inference entry point. Beam decoding
merges both directions and returns the highest-scoring candidates, with
`num_return_sequences <= 2 * n_beams`. Greedy decoding selects the higher-scoring
direction, choosing N-to-C on ties. Outputs use canonical N-to-C order.
The decoder KV cache is enabled by default; set `model.use_kv_cache=false` for
full-prefix recomputation.

Precursor matching defaults to `inference.precursor_match_mode=ppm` with
`inference.precursor_mass_tol`. Window mode requires complete, valid
`isolation_window_target_mz`, `isolation_window_lower_offset` and
`isolation_window_upper_offset` metadata for every spectrum. See
[precursor matching](docs/precursor_matching.md) for the conditions.

For per-file metrics and predictions:

```bash
uv run python scripts/evaluate_per_file.py \
  --checkpoint outputs/checkpoints/model.ckpt --peak-dir data/evaluation \
  --output-csv outputs/evaluation/metrics.csv --predictions-dir outputs/evaluation/predictions \
  --override model.prediction_method=greedy --override model.n_beams=1
```

For constrained decoding, use `--override model.prediction_method=constrained`
and `--override model.n_beams=5`. Hardware and resource overrides
are described in the [workflow guide](experiments/README.md).

## Spectrum conversion

Convert MGF or mzML files to HDF spectral libraries, or export a library to MGF:

```bash
uv run python -m alphanovo.utils.converters.mgf_to_speclib input.mgf --output output/
uv run python -m alphanovo.utils.converters.mzml_to_speclib input.mzML --output output/
uv run python -m alphanovo.utils.converters.speclib_to_mgf input.hdf output.mgf
```

Benchmark MGF/HDF/Arrow files retain complete labels. Raw acquisition conversion may use `--mode spectra-only` before reference labels are available. Invalid spectrum data fails in either mode; training token selection runs separately with `scripts/preprocessing/prepare_training_labels.py`.

Labeled MGF exports use ProForma UniMod accessions and signed mass deltas.
MGF/mzML imports resolve nearby numeric deltas to compatible default modifications;
prediction formatting retains producer masses. Missing precursor charges remain
missing in saved files and are skipped by inference. See the
[dataset pipeline](docs/dataset_pipeline.md) for these contracts.

## Tests

Run `make test` for the CPU suite and `make test-cluster SITE=hyde` for
GPU/distributed checks. Other sites are listed in the [test guide](tests/README.md).
