# Ablation figures

The manuscript forest figures show peptide recall differences in percentage
points with capped 95% CIs, separating training and inference rows. Baselines
are black; a restrained palette identifies ablations consistently across cohorts.
Vertical lines mark zero difference from each comparison family's reference.
The published figures place nontryptic Monodelphis validation beside the four
individual test species. Regime-pooled statistics remain available in the analysis,
but regime plots are not exported by the current renderers. One compact,
figure legend states the replicate count B and the full-G replacement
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
New common-baseline studies compare twenty-beam single-direction inference
against the same pooled 10+10 baseline used for training and search ablations.
Historical studies retain their original ten-beam comparisons against pooled 5+5;
they are not relabelled as twenty-beam evaluations.
No-beam inference uses one constrained greedy candidate per decoder against the
joint ten-beam-per-decoder baseline. Filtering, constraints, scores, and metric
definitions are retained.

## Absolute recall figures

Compute absolute intervals from the verified prediction manifests and render
the species view. The study digest must match the original study. Use a fresh output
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
- `by_species/all_ablations.*`: validation and individual species, with grouped
  headings Validation, Test: Tryptic, Test: Nontryptic spanning Chromera and
  Oryzias, and Test: Phospho.

Species figures use training and inference row sections and unlettered PNG/PDF/SVG
exports with editable vector text. Add `task.allow_partial=true` to Submitit
commands for previews; pending
comparisons have no estimate or interval. Run the CPU job with:

```bash
uv run --no-sync python -m experiments.ablations.launch -m task=figure_absolute \
  hydra/launcher=ablation_dais_cpu_small \
  task.study=/absolute/study.json task.study_sha256=STUDY_SHA256 \
  task.output_root=/absolute/absolute-recall-final
```

This job uses the existing repository, environment, and Matplotlib cache. The
species figures use the completed predictions without further GPU evaluations.
Figure analysis examples select the DAIS `small` CPU Submitit launcher; the
evaluation pilot uses the shared launcher's default of one H200. Hydra records the composed configuration under
`.hydra/` and Submitit records scheduler logs in the sweep directory. Use fresh
output directories for every generation. Pure rendering commands can run inline
with `uv run --no-sync python`.

## Prepare evaluations

Existing completed test predictions are reused. Only missing validation and
no-beam predictions need new GPU jobs. A sparse pilot specification declares
absolute `checkpoint`, `inputs`, `output_root`, and `studies` fields; optional
`selectors` list exact `profile`/`dataset` pairs. Inputs follow the inference
runner's YAML schema. Put validation first so every profile is smoked there.

```bash
uv run --no-sync python -m experiments.ablations.launch -m task=figure_pilot \
  task.spec=/absolute/spec.json
```

The pilot validates and reuses the exact final checkpoint read-only, smokes each
selected profile, and writes `full/manifest.json` and a successful `pilot.json`.
Queue the full manifest through the shared launcher as described in
[`inference/README.md`](../inference/README.md), with
`+hydra.launcher.additional_parameters.dependency=afterok:PILOT_ID` and
`hydra.launcher.array_parallelism=1`.

## Relative analysis

A local study JSON declares `models` with every training variant and its exact
`validation_manifest` and `test_manifest`, a `validation_dataset`, unique
`test_datasets`, and `bootstrap: {"replicates": 2000, "seed": 42}`. The baseline
validation manifest also contains the no-beam test predictions.

To use the common 10+10 reference, declare an explicit `direction_comparison`:

```json
{
  "total_beams": 20,
  "validation_manifest": "/absolute/path/to/twenty-beam-validation/manifest.json",
  "test_manifest": "/absolute/path/to/twenty-beam-test/manifest.json"
}
```

These manifests must contain completed `direction_n_to_c_20` and
`direction_c_to_n_20` predictions for the baseline checkpoint and declared
cohorts. The pooled reference is reused from baseline `holdouts` evaluations;
single-direction predictions must be reevaluated with twenty beams. Analysis
checks actual completed-job beam budgets and decoder directions before
bootstrapping and records `direction_total_beams` in the report. Labels and
captions follow that metadata. Omitting this object selects the original
ten-beam direction study and its pooled 5+5 reference.

Direction and beam-search panels require every selected evaluation to record
the same checkpoint identity as its reference, including when the evaluations
come from separate manifests. Different checkpoint paths or file identities
stop analysis before bootstrapping.

The optional `massive_deleaked` model adds the MassiveKB training-data
comparison as the final training row, retaining the existing joint baseline.
Declare its exact validation and test manifests and `"prediction_variant":
"baseline"` because its evaluations use the baseline architecture. This field
selects the manifest checkpoint identity independently of the figure row name.
Studies without this comparison retain their existing rows and layout.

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
uv run --no-sync python -m experiments.ablations.launch -m task=figure_refresh \
  hydra/launcher=ablation_dais_cpu_small \
  task.study=/absolute/study.json task.study_sha256=STUDY_SHA256 \
  task.output_root=logs/ablations/figures/final \
  +hydra.launcher.additional_parameters.dependency=afterok:VALIDATION_ARRAY_ID:LAST_TEST_ARRAY_ID
```

List every unfinished evaluation prerequisite in the colon-separated `afterok`
dependency. Compute `STUDY_SHA256` from the exact study file before submission.
The configured task checks that digest and rebuilds statistics and plots after
all prerequisites succeed. Final refresh requires complete coverage. A separate
preview generation may use `task.allow_partial=true`; it reports missing
comparisons. Array concurrency defaults to one.

## Relative species figures

For a completed report that already contains the nontryptic pool, reuse every
estimate and paired interval directly without rerunning the bootstrap:

```python
import json
from pathlib import Path

from experiments.ablations.figures.regimes import render_views

report = json.loads(Path("/absolute/regimes/statistics/analysis.json").read_text())
render_views(report, Path("/absolute/relative-paper"))
```

Render the species view. The study digest must match the original study.
Use a fresh output directory:

```bash
uv run --no-sync python -m experiments.ablations.figures.regimes \
  --study /absolute/study.json --study-sha256 STUDY_SHA256 \
  --analysis /absolute/statistics/analysis.json \
  --output-root /absolute/regimes
```

The output directory contains:

- `by_species/all_ablations.*`: validation and individual species, with grouped
  headings Validation, Test: Tryptic, Test: Nontryptic spanning Chromera and
  Oryzias, and Test: Phospho.

Validation and all individual-species estimates and intervals are reused. Only
the pooled nontryptic intervals are computed from the proven manifests, using
the same paired bootstrap method. This pools spectra and clusters peptide
backbones globally across Chromera and Oryzias; shared backbones form one
cluster. It does not average species estimates or interval endpoints.

Section labels identify training and inference. References remain the joint
baseline for every family in common-baseline studies. Historical direction
studies retain their pooled 5+5 reference.
The unlettered PNG/PDF/SVG outputs retain editable vector text. Add
`task.allow_partial=true` to Submitit commands for previews; pending comparisons
have no estimate or interval.

Queue a separate CPU callback after the final refresh job succeeds:

```bash
uv run --no-sync python -m experiments.ablations.launch -m task=figure_regimes \
  hydra/launcher=ablation_dais_cpu_small \
  task.study=/absolute/study.json task.study_sha256=STUDY_SHA256 \
  task.analysis=/absolute/final/statistics/analysis.json \
  task.output_root=/absolute/regimes-final \
  +hydra.launcher.additional_parameters.dependency=afterok:FINAL_REFRESH_JOB_ID
```

This callback reads the completed statistics and uses the existing repository,
environment, and Matplotlib cache to produce the species view without further
GPU evaluations.

## Relative all-species pooled comparison

The secondary combined figure places validation beside all four pooled test
species and reuses the original analysis without recomputing statistics:

```bash
uv run --no-sync python -m experiments.ablations.figures.combined \
  --analysis /absolute/statistics/analysis.json \
  --output-root /absolute/combined
```

To queue the same renderer on the configured CPU launcher:

```bash
uv run --no-sync python -m experiments.ablations.launch -m task=figure_combined \
  hydra/launcher=ablation_dais_cpu_small \
  task.analysis=/absolute/statistics/analysis.json \
  task.output_root=/absolute/combined-final \
  +hydra.launcher.additional_parameters.dependency=afterok:FINAL_REFRESH_JOB_ID
```

## Separate scale for the massive-data comparison

Keep the component ablations on their original common relative scale and place
the completed massive-data row immediately below the other training ablations
and above inference, with its own axis ending at zero, without an additional scale label.
Axis titles report percentage points. Each scale is shared across cohorts. This changes only the presentation;
all estimates and confidence intervals come from the completed analysis.

```bash
uv run --no-sync python -m experiments.ablations.figures.separate_scale \
  --analysis /absolute/relative/statistics/analysis.json \
  --output-root /absolute/relative-separate-scale
```

Run the renderer inline. It writes species PNG/PDF/SVG
exports plus metadata recording both tick scales and the unchanged intervals.

## Beam-count performance curve

The beam curve uses the original baseline checkpoint with both decoders and
explicit completed prediction sources. Its JSON specification declares `study`,
`bootstrap`, and `sources`; each source gives `beams_per_decoder`, `profile`,
`validation_manifest`, and `test_manifest`. Both decoders use the declared beam
width, so the total candidate budget is twice that value.

```bash
uv run --no-sync python -m experiments.ablations.figures.beam_curve \
  --spec /absolute/beam-spec.json --output-root /absolute/beam-curve
```

Run analysis on allocated CPUs. The renderer verifies the same checkpoint,
inputs, constraints, and metric settings across widths. It exports one composite
`beam_curves.{png,pdf,svg}` with a curve for Monodelphis validation and each of
the four test species. The full-width composite has one panel per species, with validation/test and regime in each heading. The linear x-axes use regularly spaced numerical ticks and place curves at the actual beam widths; the
y-axes share a nonzero range spanning all species estimates and empirical 95% bootstrap CIs, with a visible axis break above a zero tick.
Sample sizes appear in the headings; bootstrap and decoding details belong in the manuscript legend. The statistics CSV
and source provenance accompany the exports. Counts and intervals use the same backbone-cluster
sampling rule as the ablation figures.
