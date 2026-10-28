# Canonical dataset build

Build into `$DATASET_ROOT`, retaining intermediates under `_build/` and final splits under
`train/` and `validation/<species>/`.

1. Gather aligned precursor/fragment fields, split validation by raw file, and route holdouts.
2. Cap modified-sequence/charge groups, globally shuffle into balanced shards, and top up non-K/R groups below five PSMs to five with matched observed noise.
3. Sample an annotated library for offline PeptDeep test-time optimization (TTO), learn `project/partition/raw_name` contexts, and calibrate loss-aware dropout on real non-K/R spectra.
4. Replace synthetic backbones with context-conditioned PeptDeep predictions, then reshuffle because synthetic copies share a shard.
5. Remove validation peptide leakage and assign globally unique evaluation IDs.

Holdouts exclude 10% of `$BENCHMARK_POOL`, all of PXD006939, and all of `$PTM_POOL`
before training selection. Sequence holdouts use I/L-normalized peptides;
project holdouts exclude whole projects regardless of peptide.

TTO contexts serve offline PeptDeep prediction. AlphaNovo context conditioning is disabled.

## Commands

Run from the repository root; adjust workers, caches, scratch paths, and shard counts for the machine.

```bash
uv run python scripts/preprocessing/filter_annotate_split.py \
  --input-root "$SOURCE" \
  --output-root "$DATASET_ROOT/_build/gathered" \
  --validation-hdf-dir "$VALIDATION_HDF" \
  --holdout "benchmark_holdout=sequences:$BENCHMARK_POOL:10" \
  --holdout "pxd006939_holdout=projects:PXD006939" \
  --holdout "ptm_holdout=sequences:$PTM_POOL:100"

uv run python scripts/preprocessing/cap_psm_per_group.py \
  --input "$DATASET_ROOT/_build/gathered" \
  --output "$DATASET_ROOT/_build/capped"

uv run python scripts/preprocessing/reshard.py \
  --input "$DATASET_ROOT/_build/capped" \
  --output "$DATASET_ROOT/_build/resharded"

uv run python scripts/preprocessing/build_observed_noise_dataset.py \
  --input "$DATASET_ROOT/_build/resharded" \
  --output "$DATASET_ROOT/_build/observed_noise"

uv run python scripts/preprocessing/peptdeep/build_tto_speclib.py \
  --input-root "$SOURCE" \
  --output "$DATASET_ROOT/_build/peptdeep/tto_lib.hdf"

uv run --script scripts/preprocessing/peptdeep/run_tto.py \
  --tto-speclib "$DATASET_ROOT/_build/peptdeep/tto_lib.hdf" \
  --model-dir "$PEPTDEEP_MODELS" \
  --output "$DATASET_ROOT/_build/peptdeep/context.json"

uv run --script scripts/preprocessing/peptdeep/calibrate_dropout.py \
  --train-dir "$DATASET_ROOT/_build/observed_noise/train" \
  --model-root "$PEPTDEEP_MODELS" \
  --context-path "$DATASET_ROOT/_build/peptdeep/context.json" \
  --output "$DATASET_ROOT/_build/peptdeep/dropout_table.csv"

uv run --script scripts/preprocessing/peptdeep/build_backbone_dataset.py \
  --input-root "$DATASET_ROOT/_build/observed_noise" \
  --model-root "$PEPTDEEP_MODELS" \
  --context-path "$DATASET_ROOT/_build/peptdeep/context.json" \
  --dropout-table "$DATASET_ROOT/_build/peptdeep/dropout_table.csv" \
  --output-root "$DATASET_ROOT/_build/backbones"

uv run python scripts/preprocessing/reshard.py \
  --input "$DATASET_ROOT/_build/backbones" \
  --output "$DATASET_ROOT" \
  --seed 43

uv run python scripts/preprocessing/filter_validation_arrow.py \
  --train-dir "$DATASET_ROOT/train" \
  --validation-dir "$DATASET_ROOT/_build/gathered/validation" \
  --output-dir "$DATASET_ROOT/validation" \
  --by-species
```

TTO contexts are offline PeptDeep inputs, not AlphaNovo training inputs. AlphaNovo context conditioning remains disabled.

## Model labels and original identities

Conversion preserves valid labels for every spectrum by default.
`--mode spectra-only` supports raw acquisition intermediates. Benchmark files always use labeled conversion. Labeled conversion
preserves chemistry independently of the model vocabulary. Invalid spectrum data
fails in either mode; missing or invalid labels fail in labeled mode with the
source file, original spectrum identity and emitted text.

Prepare checkpoint-encodable training targets separately:

```bash
uv run python scripts/preprocessing/prepare_training_labels.py \
  references.hdf outputs/training.hdf --source-definitions source_tokens.json
```

Numeric training annotations need an explicit source-definition mapping to
checkpoint annotation names. Unsupported targets go to `.excluded.csv` with
their original identities and encoding reason. Named training datasets keep
their existing encoding. Training length and coverage selection remain training
operations.

Prediction accepts the complete labeled MGF/HDF cohort. Its dataset and collator
bypass target tokenization, target length and target coverage filtering. Labels
therefore do not affect generation. Acquisition charge remains measured; an
unavailable charge yields no native prediction and remains a scoring abstention.

`source_file` and `source_spectrum_id` identify spectra throughout conversion,
collation, both decoders, beams, distributed gathering and export. They remain
strings, including sparse scan numbers, leading zeros and opaque titles. The
pair identifies one prediction; references may retain distinct labels for that spectrum. Internal dataset offsets serve tensor and
training bookkeeping; they do not restore or replace original identities.

The shared annotation parser preserves repeated tags, sites and literal decimal
precision. Generic numeric deltas are literal. Named and UniMod annotations
resolve through catalogue metadata and aliases. Native predictions first decode
with their producer vocabulary, whose explicit token masses can differ from a
rounded emitted spelling. AlphaNovo writes exact `pred_masses` from the producing
model into its prediction CSV, with null masses for unresolved emitted residues.
Private baseline adapters retain native syntax and model mass definitions.

Runtime evaluation uses the same file alignment and mass metrics as benchmark
scoring. Set `inference.compute_metrics=true` and configure `inference.references`:

```yaml
references:
  - path: data/evaluation.hdf
    dataset: benchmark
    species: human
```

Benchmark scoring reads the same labeled inputs and derives reference masses
and I/L-normalized backbone groups internally. Missing predictions retain the
full reference denominator. Token equivalence (`1e-6 Da`), instrument equivalence
(`0.02 Da`) and the existing benchmark matching thresholds remain separate.

## Validation

Before using a rebuilt corpus, verify that validation has zero overlap with every training corpus after trimming, uppercasing, and I/L normalization; each prediction has a unique original `(source_file, source_spectrum_id)` pair; the dropout table contains every required fragment-type/intensity-bin pair with finite probabilities; final row count equals observed rows plus planned synthetic copies; and sampled spectra preserve aligned, sorted peak and audit arrays.

- Zero validation overlap with every training corpus after trimming, uppercasing and I/L normalization.
- Globally unique validation `spec_idx` across species.
- Finite dropout probabilities for every required fragment-type/intensity-bin pair.
- Final row count equals observed rows plus planned synthetic copies.
- Sampled peak/audit arrays remain aligned and sorted.

Stage directories contain logs; split metadata records row counts. Summaries:
`observed_noise_summary.json`, `dropout_table_summary.json`,
`_build/peptdeep/build_backbone_summary.json` and `validation/filter_summary.json`.
