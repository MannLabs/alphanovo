# Recorded-window versus 50 ppm inference

Use the audited cohort and exact selected checkpoint for both metadata profiles.
`../inference/ISOLATION_WINDOW_HANDOFF.md` records the agreed experiment; any
explicitly approved checkpoint substitution belongs in the run provenance.
Source data are read-only. Acquisition authentication is separate from pairing.

After all paired inference jobs complete, run from the checkout used for inference:

```bash
uv run --no-sync python -m experiments.ablations.isolation_window.run \
  --manifest /absolute/inference/full/manifest.json \
  --output logs/ablations/isolation_window/analysis \
  --acquisition-audit /absolute/acquisition_audit.json
```

The analysis verifies source/checkpoint identities, completed execution receipts,
matching configurations, full paired spectrum coverage and saved truths against
authoritative HDF/Arrow labels. It instantiates the same `Alphabet()` as inference
and records the vocabulary and producer digests. Only precursor matching mode may
differ between the paired configurations.

- `curves.csv`: every native emitted-score threshold, ties admitted together.
- `operating_points.csv`: `score_ge_zero` and `all_emitted` counts and rates.
- `differences.csv`: window-minus-ppm precision, recall and coverage differences
  in percentage points with paired backbone bootstrap intervals.
- `paired_spectra.csv`: native scores, emissions and ungated correctness for both
  modes, linked to authoritative unmodified I/L-normalized backbones.
- `paired_replicates.npz`: all 2,000 paired full-backbone draws; axis order is in
  `pairing_audit.json`. Undefined precision values remain NaN.
- `pairing_audit.json`: exact inputs, alphabet, outputs and bootstrap provenance.
- `methods_results.md`: full methods and measured results for manuscript use.

Rates in CSVs are fractions. Curve origins have zero retained predictions and
undefined precision. Empty predictions never enter emission denominators. Scores
include the native mismatch penalty; no recalibration or penalty removal occurs.
Bootstrap sampling uses the full observed backbone count, seed 42 and shared
cluster multiplicities, preserving spectrum weighting. Undefined precision draws
invalidate the associated interval and are counted explicitly; no draw is dropped.
Intervals condition on the selected checkpoint and do not measure training-seed
uncertainty. The saved methods/results text is a local artifact, not an automatic
edit to the separate manuscript repository.

## Unlabelled applications

For paired immunopeptidomics, metaproteomics and plasma application inference,
use a separate manifest with `inference.compute_metrics=false` in both modes.
Each dataset record carries its `application` and the acquisition audit's
`audit_hdf` path and SHA-256 identity.
HDFs must contain unique `spec_idx`, positive charge and observed precursor m/z,
and recorded isolation-window centres and offsets. The production column resolver
selects `precursor_mz_observed` when present, otherwise `precursor_mz`; each selected
source column is recorded in the audit. The consumer requires exact
prediction coverage and does not invent peptide labels or filter source rows.

```bash
uv run --no-sync python -m experiments.ablations.isolation_window.paired_emissions \
  --manifest /absolute/application/full/manifest.json \
  --output logs/ablations/isolation_window/application_emissions \
  --workers 4 --threads-per-worker 4
```

The output directory must be new. Per-sample `*_paired_emissions.csv` files retain
native scores, emitted token sequences and peptide m/z. Each mode's emissions are
evaluated against both precursor rules using the production float32 peptide-mass
calculation and isotope-adjusted bounds. Accepted isotope errors are explicit.

`emission_summary.csv` reports all-emitted and `score_ge_zero` coverage, with
precursor-match fractions among retained emissions. `prediction_changes.csv`
partitions all source spectra into unchanged paired emissions, changed paired
emissions, ppm-only, window-only and neither-retained states at each operating
point. `emissions_audit.json` records source/checkpoint/output identities and
settings. These are paired inference diagnostics; they provide no peptide
correctness, precision, recall or downstream validation claim.

For the full application cohort, submit this consumer after the inference array
with eight physical CPUs (sixteen SMT threads), 32 GB and a four-hour limit on
`p.hpcl94c`. Four spawned workers each handle one complete paired sample and
stream their own CSV; only small summaries and audits return to the parent.
Aggregation starts after every sample succeeds. A custom frozen Python launcher
must guard execution with `if __name__ == "__main__":` for safe process spawning.
The default is one worker when `--workers` is omitted.

## Prepare and run application comparisons

Every preparation, plan, smoke, analysis and figure destination must be a new
path under the ablation worktree. Original inputs, historical predictions and
existing results remain untouched. Both new precursor modes retain this branch's
approved decoding/preprocessing configuration, including `varlen=true`, minimum
relative intensity `0.01`, both decoders, ten beams per decoder, isotope errors
`[0, 1]`, and the native mismatch penalty. Some historical application runs used
`varlen=false` or intensity `0`; their outputs are not the comparator here.

Prepare plasma derivatives from the original donor HDFs and their mzML files in
a CPU `sbatch` allocation. The CLI preserves all original arrays and row order,
checks observed m/z, charge and retention time against acquisition metadata, and
adds only the three recorded window columns:

```bash
uv run --no-sync python -m experiments.ablations.isolation_window.plasma_inputs \
  --source-root /absolute/original/plasma_hdf \
  --mzml-root /absolute/original/plasma_mzml \
  --output-root /absolute/new/run/plasma_inputs \
  --workers 8
```

The derivative cohort is in `plasma_inputs/hdf/`; per-file receipts and
`plasma_inputs/audit.json` identify its unchanged originals and acquisitions.
Metaproteomics and immunopeptidomics inputs likewise require their own acquisition
audits; merely having three window columns does not authenticate those values.

Declare every application sample in a new input YAML, with the selected checkpoint
under the architecture alias `baseline`. Each record retains its `application`
and must declare a `smoke_group`; use distinct groups for HLA-I and HLA-II:

```yaml
checkpoints:
  baseline: /absolute/selected/checkpoint.ckpt
datasets:
  - name: plasma_donor01
    application: plasma
    smoke_group: plasma
    regime: tryptic
    path: /absolute/new/run/plasma_inputs/hdf/donor01.hdf
    dataset_type: in_memory
    is_preprocessed: false
    audit_hdf:
      path: /absolute/new/run/plasma_inputs/hdf/donor01.hdf
      sha256: COPY_SHA256_FROM_PREPARATION_AUDIT
```

Set `is_preprocessed` from the actual source. The new application specification
JSON contains `checkpoint`, `checkpoint_sha256`, `alphabet`, `checkpoint_selection`,
`inputs` (the YAML path), `input_audits` (a group-to-absolute-audit-path mapping), and
`output_root` (a fresh inference directory). Planning verifies the selected
checkpoint and alphabet, writes both metadata profiles with
`inference.compute_metrics=false`, and retains producer/input provenance:

Use audit keys `plasma`, `metaproteomics`, `immunopeptidomics_hla1` and
`immunopeptidomics_hla2`. Both HLA groups use `application: immunopeptidomics`.

```bash
uv run --no-sync python -m experiments.ablations.isolation_window.applications plan \
  --spec /absolute/new/run/APPLICATION_SPEC.json
```

The GPU smoke evaluates eight spectra from the first sample in each `smoke_group`
in both precursor modes. Submit it after the five-species inference array has
finished. The example below assumes the shell is in the worktree root, `RUN_ROOT`
contains the fresh application run, and `FIVE_SPECIES_JOB` identifies that array:

```bash
uv run --no-sync python -m experiments.ablations.launch -m \
  task=application_smoke task.manifest="$RUN_ROOT/inference/manifest.json" \
  task.output_root="$RUN_ROOT/smoke" \
  hydra.launcher.partition=p.hpcl91 \
  hydra.launcher.additional_parameters.gres=gpu:h100:1 \
  hydra.launcher.timeout_min=30 \
  +hydra.launcher.additional_parameters.dependency="afterok:$FIVE_SPECIES_JOB" \
  +hydra.job.env_set.OMP_NUM_THREADS=8 +hydra.job.env_set.MKL_NUM_THREADS=8

uv run --no-sync python -m experiments.ablations.launch -m \
  task=inference task.manifest="$RUN_ROOT/inference/manifest.json" \
  "task.index=range(0,$TASK_COUNT)" hydra.launcher.array_parallelism=4 \
  hydra.launcher.partition=p.hpcl91 \
  hydra.launcher.additional_parameters.gres=gpu:h100:1 \
  +hydra.job.env_set.OMP_NUM_THREADS=8 +hydra.job.env_set.MKL_NUM_THREADS=8
```

Hydra waits for smoke completion; run the full sweep only after it succeeds.
The shared launcher requests one GPU, one SLURM task, four CPUs, 32 GB and two
hours, with disabled requeue. Set `TASK_COUNT` to the manifest job count and size runtime from
the actual sample workload. Keep the total concurrent GPUs at four across all
arrays and smokes. Record submission IDs before checking effective partition,
CPU, memory, wall-time, task coverage and dependency settings with SLURM. Run the
unlabelled analysis above only after the full paired application array succeeds.

Application prediction agreement is reported separately as `token_exact` and
`mass_matched` in `prediction_changes.csv`. The second uses the production NOVOR
peptide matcher, including its residue-count requirement and mass tolerances;
it is not restricted to I/L substitutions. Per-spectrum CSVs retain both token
spellings and the `same_prediction_mass_matched` result. Agreement between two
inference outputs is not evidence that either peptide is correct.

Application aggregation is emitted automatically by the unlabelled consumer:
`application_emission_summary.csv`, `application_prediction_changes.csv`, and
`application_coverage_differences.csv`. Counts are summed across samples before
rates are calculated, so every rate remains spectrum-weighted. The coverage
comparison is window minus ppm in percentage points. Both agreement definitions
retain the five transition states with all paired spectra as the denominator.
`application_methods_results.md` reports the measured application totals and
bound acquisition/checkpoint provenance. No confidence interval is calculated
for unlabelled output changes. The planner's adjacent `provenance.json` and all
referenced input audits must remain available to the analysis.
