# Ablation figures

The manuscript forest figures show peptide recall differences in percentage
points with capped 95% CIs, separating training and inference rows. Baselines
are black; a restrained palette identifies ablations consistently across cohorts.
Vertical lines mark zero difference from each comparison family's reference.
The regime view keeps Monodelphis validation beside tryptic, pooled nontryptic,
and phospho tests; the species view separates the four test species. One compact,
dot-separated footer states the replicate count B and the full-G replacement
rule. Each row has one estimate per cohort.
Absolute recall exports remain available as an optional analysis.

Points use all spectra. Each replicate draws G clusters from the G observed
unmodified, I/L-normalized peptide backbones with replacement, sharing cluster
weights across models and retaining spectrum weighting. B = 2,000 is the
replicate count; seed 42 fixes the draws. There is no prescribed percentage of
distinct backbones in a resample. Intervals describe evaluation-sample uncertainty
conditional on the checkpoints; training-seed variability is not estimated.
Degenerate intervals are explicitly labelled unavailable.

Training comparisons use ten beams per available decoder. The C-to-N-only
training model therefore has ten total beams, while joint models have twenty.
Direction comparisons use ten total beams against the pooled 5+5 reference.
No-beam inference uses one constrained greedy candidate per decoder against the
joint ten-beam-per-decoder baseline. Filtering, constraints, scores, and metric
definitions are retained.

## Absolute recall figures

Compute absolute intervals from the verified prediction manifests and render
both views. The study digest must match the original study. Use a fresh output
directory:

```bash
uv run --no-sync python -m experiments.ablations.figures.absolute \
  --study /absolute/study.json --study-sha256 STUDY_SHA256 \
  --output-root /absolute/absolute-recall
```

Every model, including each baseline, receives an interval from its own peptide
successes using the shared backbone draws described above. Absolute intervals
are recomputed; shifting relative interval endpoints would not recover them.
Nontryptic pooling combines spectra and clusters backbones globally across
Chromera and Oryzias, with shared backbones forming one cluster.

The output directory contains:

- `statistics/analysis.json`, `statistics/intervals.csv`, and
  `statistics/paired_replicates.npz`: estimates, intervals, provenance, and draws.
- `by_regime/all_ablations.*`: validation plus tryptic, pooled nontryptic, and
  phospho test columns.
- `by_species/all_ablations.*`: validation and individual species, with grouped
  headings Validation, Test: Tryptic, Test: Nontryptic spanning Chromera and
  Oryzias, and Test: Phospho.

Both views use training and inference row sections and unlettered PNG/PDF/SVG
exports with editable vector text. Add `--allow-partial` for previews; pending
comparisons have no estimate or interval. Run the CPU job with:

```bash
sbatch --partition=small --qos=cpu --account=mel_inst \
  --ntasks=1 --cpus-per-task=4 --mem=4G --time=00:20:00 \
  --output=logs/ablations/figures/absolute-%j.out \
  experiments/ablations/figures/absolute_refresh.sh \
  --study /absolute/study.json --study-sha256 STUDY_SHA256 \
  --output-root /absolute/absolute-recall-final
```

This job uses the existing repository, environment, and Matplotlib cache. Both
views use the completed predictions without further GPU evaluations.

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

## Relative analysis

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

## Relative regime and species figures

For a completed report that already contains the nontryptic pool, reuse every
estimate and paired interval directly without rerunning the bootstrap:

```python
import json
from pathlib import Path

from experiments.ablations.figures.regimes import render_views

report = json.loads(Path("/absolute/regimes/statistics/analysis.json").read_text())
render_views(report, Path("/absolute/relative-paper"))
```

Render both views together. The study digest must match the original study.
Use a fresh output directory:

```bash
uv run --no-sync python -m experiments.ablations.figures.regimes \
  --study /absolute/study.json --study-sha256 STUDY_SHA256 \
  --analysis /absolute/statistics/analysis.json \
  --output-root /absolute/regimes
```

The output directory contains:

- `by_regime/all_ablations.*`: validation plus tryptic, pooled nontryptic, and
  phospho test columns.
- `by_species/all_ablations.*`: validation and individual species, with grouped
  headings Validation, Test: Tryptic, Test: Nontryptic spanning Chromera and
  Oryzias, and Test: Phospho.

Validation and all individual-species estimates and intervals are reused. Only
the pooled nontryptic intervals are computed from the proven manifests, using
the same paired bootstrap method. This pools spectra and clusters peptide
backbones globally across Chromera and Oryzias; shared backbones form one
cluster. It does not average species estimates or interval endpoints.

Section labels identify training and inference. References remain the joint
baseline for training and beam search, and pooled 5+5 for decoder selection.
The unlettered PNG/PDF/SVG outputs retain editable vector text. Add
`--allow-partial` for previews; pending comparisons have no estimate or interval.

Queue a separate CPU callback after the final refresh job succeeds:

```bash
sbatch --partition=small --qos=cpu --account=mel_inst \
  --ntasks=1 --cpus-per-task=4 --mem=4G --time=00:10:00 \
  --dependency=afterok:FINAL_REFRESH_JOB_ID \
  --output=logs/ablations/figures/regimes-%j.out \
  experiments/ablations/figures/regime_refresh.sh \
  --study /absolute/study.json --study-sha256 STUDY_SHA256 \
  --analysis /absolute/final/statistics/analysis.json \
  --output-root /absolute/regimes-final
```

This callback reads the completed statistics and uses the existing repository,
environment, and Matplotlib cache to produce both views. Existing completion
and pooled-figure callbacks remain intact. No additional job or GPU evaluations
are needed for the species view.

## Relative all-species pooled comparison

The secondary combined figure places validation beside all four pooled test
species and reuses the original analysis without recomputing statistics:

```bash
uv run --no-sync python -m experiments.ablations.figures.combined \
  --analysis /absolute/statistics/analysis.json \
  --output-root /absolute/combined
```

`combined_refresh.sh` provides the equivalent CPU callback for this renderer.
