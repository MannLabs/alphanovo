# Ablation figures

One combined forest figure shows all peptide-recall differences in percentage
points with paired 95% confidence intervals, visually separating training from
inference ablations. The primary Monodelphis validation cohort and the four
pooled test species appear side by side. Both splits use the same comparison
settings. Separate panels remain available for individual test species.

Points use all spectra. Each bootstrap draw samples the full observed number of
unmodified, I/L-normalized peptide backbones with replacement, sharing cluster
weights across models and retaining spectrum weighting. Use 2,000 replicates
and seed 42. This reduces the benchmark suite's Monte Carlo work, not the
evaluation sample size. Intervals describe evaluation-sample uncertainty
conditional on the checkpoints; one training seed cannot estimate seed
variability. Degenerate intervals are explicitly labelled unavailable.

Training comparisons use ten beams per available decoder. The C-to-N-only
training model therefore has ten total beams, while joint models have twenty.
Direction comparisons use ten total beams against the pooled 5+5 reference.
No-beam inference uses one constrained greedy candidate per decoder against the
joint ten-beam-per-decoder baseline. Filtering, constraints, scores, and metric
definitions are retained.

## Prepare evaluations

Existing completed test predictions are reused. Only missing validation and
no-beam predictions need new GPU jobs. A sparse pilot specification declares
absolute `checkpoint`, `inputs`, `output_root`, and `studies` fields; optional
`selectors` list exact `profile`/`dataset` pairs. Inputs follow the inference
runner's YAML schema. Put validation first so every profile is smoked there.

```bash
sbatch --partition=gpu1 --qos=g0001 --account=mel_inst \
  --gres=gpu:h200:1 --ntasks=1 --cpus-per-task=4 --mem=32G \
  --time=00:20:00 --output=logs/ablations/figures/pilot-%j.out \
  experiments/ablations/figures/evaluate.sh /absolute/spec.json
```

The pilot validates and reuses the exact final checkpoint read-only, smokes each
selected profile, and writes `full/manifest.json` and a successful `pilot.json`.
Queue the full manifest with the existing `inference/evaluate.sh` array wrapper
and `--dependency=afterok:PILOT_ID`, capping array concurrency.

## Analyze and render

A local study JSON declares `models` with every training variant and its exact
`validation_manifest` and `test_manifest`, a `validation_dataset`, unique
`test_datasets`, and `bootstrap: {"replicates": 2000, "seed": 42}`. The baseline
validation manifest also contains the no-beam test predictions.

```bash
uv run --no-sync python -m experiments.ablations.figures.run analyze \
  --study /absolute/study.json --output-root logs/ablations/figures/statistics \
  --allow-partial
uv run --no-sync python -m experiments.ablations.figures.run render \
  --analysis logs/ablations/figures/statistics/analysis.json \
  --output-root logs/ablations/figures/panels
```

Run analysis on allocated CPUs. Outputs include the interval table, paired
replicates, source and metric provenance, actual spectrum/backbone counts,
beam budgets, and an explicit list of pending comparisons. Loading rejects
misaligned spectra, changed inputs/configurations, failed evaluations, and
correctness that does not reproduce the recorded metric. Plotting requires
system-installed Arimo and writes one unlettered PNG/PDF/SVG per panel, with
editable vector text, measured layout, and caption/coverage files.

## Completion trigger

```bash
uv run --no-sync python -m experiments.ablations.figures.run submit-refresh \
  --study /absolute/study.json --output-root logs/ablations/figures/final \
  --afterok VALIDATION_ARRAY_ID --afterok LAST_TEST_ARRAY_ID
```

Repeat `--afterok` for every unfinished evaluation prerequisite. This submits a
bounded CPU job on DAIS `small`, records its dependencies and study digest, and
rebuilds statistics and plots after all prerequisites succeed. Final refresh
requires complete coverage. A separate preview trigger may use `--allow-partial`;
it reports missing comparisons rather than manufacturing results.

## Combined figure

Render the combined figure from the existing analysis without recomputing
statistics:

```bash
uv run --no-sync python -m experiments.ablations.figures.combined \
  --analysis logs/ablations/figures/statistics/analysis.json \
  --output-root logs/ablations/figures/combined
```

The unlettered PNG/PDF/SVG outputs retain editable vector text. Section labels
identify training and inference; row references retain the joint baseline for
training and beam search, and the pooled 5+5 baseline for decoder selection.
Pending comparisons are labelled and have no plotted estimate or interval.

Queue a separate CPU callback after the final refresh job succeeds:

```bash
sbatch --partition=small --qos=cpu --account=mel_inst \
  --ntasks=1 --cpus-per-task=1 --mem=1G --time=00:05:00 \
  --dependency=afterok:FINAL_REFRESH_JOB_ID \
  --output=logs/ablations/figures/combined-%j.out \
  experiments/ablations/figures/combined_refresh.sh \
  --analysis /absolute/final/statistics/analysis.json \
  --output-root logs/ablations/figures/combined-final
```

This callback reads the completed statistics and uses the existing repository,
environment, and Matplotlib cache. It leaves the original completion trigger
intact and requires no additional GPU evaluations.
