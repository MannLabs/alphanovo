# Isolation-window versus ppm: handoff

## Agreed scope and current state

Continue on the machine holding the recorded isolation-window data. Use the
**same frozen ablation baseline checkpoint as the completed ablation study**.
The user initially selected the main-paper checkpoint, then explicitly switched
to this baseline because it is available. Do not substitute the historical
`joint_bidirectional_epoch08.ckpt`.

The user approved:

- Both signed offset distributions: observed precursor minus recorded window
  centre, and labelled peptide theoretical precursor minus recorded window centre.
- Paired window-versus-50-ppm inference on identical spectra and weights.
- Native-score precision–recall curves, marking the `score >= 0` operating point.

No new inference jobs or performance measurements were run here. Existing
inference planning and smoke tools are ready. The new offset/PR analysis and
figures still need implementation; no unfinished implementation is being handed
over. The DAIS `win14` dataset has not been authenticated against acquisitions.

Code: branch `feat/ablations`, inference/figure implementation at
`abe24e0288cc2e4363a2bc236be0a3e7946f63b5` plus this documentation change.
Use this branch's inference settings for the new comparison. Historical
benchmark scripts are references for data provenance, not launchers to run
unchanged: they select a different checkpoint and preprocessing settings.

## Checkpoint to transfer and verify

Exact existing file on DAIS:

```text
/dais/u/phih/Documents/Git/alphanovo/worktrees/feat/ablations/logs/ablations/submissions/20261001-222042/inference/baseline/checkpoint/final.ckpt
```

| Property | Value |
| --- | --- |
| SHA-256 | `f2b05e9e44c2443418e716ed44e2413da45bc366c27704b095f49bc95873001e` |
| Bytes | `1346625217` |
| Optimizer updates | `58144` |
| Training seed | `3407` |

Keep the transferred file in its own checkpoint directory. Verify its SHA-256
before planning. The original training file was
`logs/ablations/reference/20261001-060713/checkpoints/last.ckpt`; the frozen
`final.ckpt` above is the study input. Completion and optimizer-boundary evidence
is retained in the neighbouring `baseline/pilot.json`. A tested resolved
configuration is at:

```text
logs/ablations/submissions/20261001-222042/inference/baseline/full/holdouts/baseline/holdouts/Phaeodactylum_tricornutum/config.yaml
```

Those paths are relative to the DAIS checkout above. Logs/checkpoints are ignored
artifacts, so fetching the Git branch does not transfer them.

## Recorded windows and cohort identity

The historical independently backfilled HDFs are on Hyde:

```text
/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/curated/five_v083_deleaked_isowin/hdf/{species}.hdf
```

Historical outputs, useful for tracing the earlier experiment, are under the
same suite root at `ablation_precursor_match_mode/{ppm,window}/{species}/`.
These predictions used another checkpoint and cannot supply the new baseline
comparison. The backfill launcher is
`experiments/benchmark/backfill_isolation_windows.sbatch` on
`origin/feat/benchmark-suite` (inspected revision
`c955d10a3e98132fdaee6104c059fa18ba33fa6a`). It calls
`/fs/pool/pool-hartout/pixi/rawiso/backfill_five_species_cell.py`.

Current ablation reference inputs on DAIS:

```text
/dais/fs/scratch/mleb/alphanovo/metaptcm/v0.8.3_holdout10/validation_deleaked_by_species/{species}/
```

| Species identifier | Role/regime | Spectra | Acquisition project |
| --- | --- | ---: | --- |
| `Monodelphis_domestica` | Primary validation / nontryptic | 9,109 | `muller_2024_5` |
| `Phaeodactylum_tricornutum` | Test / tryptic | 19,671 | `muller_2020` |
| `Chromera_Velia` | Test / nontryptic | 11,920 | `muller_2024_5` |
| `Oryzias_latipes` | Test / nontryptic | 26,786 | `muller_2024_5` |
| `N_crassa` | Test / phospho | 15,507 | `muller_2024_2` |

Total: 82,993 spectra; four test species alone: 73,884. Check identities, labels
and spectral contents as well as counts before treating a historical HDF as
the same cohort. Both modes must consume the same audited files.

For metadata-only transfer, export from `library/precursor_df/<column>`:
dataset, `metadata_project_name`, `raw_name`, `source_spec_idx`, `rt`, `charge`,
`precursor_mz_observed`, `precursor_mz`, `isolation_window_target_mz`,
`isolation_window_lower_offset`, `isolation_window_upper_offset`.
Retain source hashes, producer/extraction commands and evidence linking the
windows to raw acquisitions. A declaration that columns are recorded is not
itself acquisition evidence.

If adding windows to the current Arrow cohort:

1. Join on dataset + project + normalized raw name + **`source_spec_idx`**.
   Curated `spec_idx` was reindexed and is not the acquisition scan key.
2. For acquisition filename matching, remove `+` and case-fold raw names;
   Phaeodactylum's stored names include a `+` absent from filenames. Reject
   collisions introduced by normalization.
3. Require unique keys, full coverage, finite positive targets and finite
   nonnegative offsets, and agreement in retention time, charge and observed m/z.
   Start with exact agreement for these mirrored sources; justify any tolerance
   from actual storage precision instead of accepting a near-match silently.
4. Preserve every original column, row and row order. Write a fresh derivative
   and an audit report; leave source data unchanged.

Do not use `validation_deleaked_by_species_win14` as independently verified raw
metadata. Its original Arrow columns agree with the source, but every centre is
exactly `precursor_mz_observed` and every half-width is 0.7 Th. Consequently,
observed-minus-centre is zero by construction there.

## Matched inference and smoke-first commands

Use `+ablations/training=baseline` with the existing
`metadata_window` and `metadata_ppm` profiles. They retain:

- Both decoders, ten beams each, one returned sequence, constrained decoding.
- Isotope errors `[0, 1]`, minimum peptide length six, `varlen=true`.
- Up to 800 peaks, minimum relative intensity 0.01, identical remaining
  preprocessing and no inference augmentation.
- Native confidence and the precursor-mismatch penalty.

Only `inference.precursor_match_mode` changes. This affects decoding bounds,
candidate selection and the final mismatch penalty; it is a complete inference
comparison, not post-hoc score relabelling. The precursor embedding continues
to use the observed precursor, not the isolation-window centre.

Use a compatible `uv` environment on the destination machine. Run from the
repository root. Put local absolute paths in `INPUTS.yaml`, with validation
first so both profiles are smoked there:

```yaml
checkpoints:
  baseline: /absolute/checkpoint/final.ckpt
datasets:
  - name: Monodelphis_domestica
    regime: nontryptic
    path: /absolute/audited/Monodelphis_domestica.hdf
    dataset_type: in_memory
    is_preprocessed: false
  # Add the other four species above, with their regimes and audited paths.
```

The explicit `is_preprocessed` flag must agree with the source. For raw Arrow
derivatives use `dataset_type: streaming` and the species directory. Preserve
the approved preprocessing; do not silently swap preprocessed inputs.

Create an absolute-path `SPEC.json` for the existing pilot:

```json
{
  "checkpoint": "/absolute/checkpoint/final.ckpt",
  "inputs": "/absolute/INPUTS.yaml",
  "output_root": "/absolute/checkout/logs/ablations/inference/window_vs_ppm",
  "studies": ["metadata"]
}
```

Use a fresh output root. The pilot validates checkpoint completion, prepares
the full manifest, runs both eight-spectrum smokes, checks predictions/metrics,
and only writes `pilot.json` after success. Example on Hyde; inspect current
load and the local Code of Conduct before submitting:

```bash
uv run --no-sync python -m experiments.ablations.launch -m \
  task=figure_pilot task.spec=/absolute/SPEC.json \
  hydra.launcher.partition=p.hpcl91 \
  hydra.launcher.additional_parameters.gres=gpu:h100:1 \
  hydra.launcher.cpus_per_task=8 hydra.launcher.timeout_min=15 \
  +hydra.job.env_set.OMP_NUM_THREADS=16 +hydra.job.env_set.MKL_NUM_THREADS=16

uv run --no-sync python -m experiments.ablations.launch -m \
  task=inference \
  task.manifest=/absolute/checkout/logs/ablations/inference/window_vs_ppm/full/manifest.json \
  'task.index=range(0,10)' hydra.launcher.array_parallelism=2 \
  hydra.launcher.partition=p.hpcl91 \
  hydra.launcher.additional_parameters.gres=gpu:h100:1 \
  hydra.launcher.cpus_per_task=8 hydra.launcher.timeout_min=30 \
  +hydra.job.env_set.OMP_NUM_THREADS=16 +hydra.job.env_set.MKL_NUM_THREADS=16
```

Hydra waits for the pilot to finish; run the full sweep only after it succeeds.
Submitit handles `sbatch`, logs and capped arrays. The shared launcher retains
one GPU, one SLURM task, 32 GB and disabled requeue. Ten tasks assumes all five
datasets were supplied. Adapt only site resources
and implementation settings when necessary; record any change affecting the
measurement. Never modify/cancel jobs from other sessions. The planner records
resolved configs and input identities; it validates window columns but cannot
establish raw-data provenance for you.

## Analysis to implement

### Offset distributions

Use the actual stored quantities, in signed Th:

```text
observed offset    = precursor_mz_observed - isolation_window_target_mz
theoretical offset = precursor_mz          - isolation_window_target_mz
```

In these inputs, `precursor_mz` is label-derived/theoretical;
`precursor_mz_observed` is the model input. Verify this interpretation in the
source. Show both separately, by validation/species and ordered by regime.
Retain all rows and describe any tails explicitly. ECDFs avoid arbitrary bins.
Do not silently isotope-correct these raw distributions. Any additional
truth-in-ppm/window diagnostic must use the production charge/isotope bounds
and identify itself separately.

### Precision–recall and operating points

Compute mass-matched correctness independently of confidence, using authoritative
source sequences/modifications and the actual inference alphabet. Verify saved
truth tokens against those references before reusing them.

The current ablation metric counts matches only at `score >= 0`; benchmark-suite
removed that default gate. In particular,
`experiments/ablations/figures/data.py:score_predictions` applies the gate and
must not be reused as the correctness vector for a full threshold sweep.

Sweep native scores including negatives, admitting tied scores together:

```text
precision = correct retained predictions / retained predictions
recall    = correct retained predictions / all evaluated spectra
coverage  = retained predictions / all evaluated spectra
```

Mark `score >= 0` and report all-emitted endpoints. Empty predictions are not
emissions. Zero-retained precision is undefined. Preserve the mismatch penalty:
do not use `remove_precursor_penalty`, add one to negative scores, recalibrate
confidence or replace the scores by unpenalized token probabilities.

Require exact paired spectrum and backbone identities. For pointwise 95% CIs
on window-minus-ppm recall/precision differences, retain this study's existing
convention: 2,000 paired peptide-backbone percentile bootstrap replicates, seed
42, drawing the full observed number of unmodified I/L-normalized backbones
with replacement. Keep all associated spectra and identical cluster weights
for both modes; rates remain spectrum-weighted. Do not silently discard
replicates with undefined precision. Intervals condition on this one trained
checkpoint and do not measure training-seed uncertainty. Curve bands are not
needed for the first figure.

Reusable references on `origin/feat/benchmark-suite` include
`experiments/benchmark/pr_reporting.py`, `species_precision_curves.py`, and
`export_psm.py`. The old curve bootstrap uses a different resampling convention;
do not inherit it unchanged. Current bounds live in
`alphanovo/utils/window_scoring.py`.

## Deliverables and interpretation

- Acquisition-provenance and pairing audit; per-spectrum signed offsets.
- Per-species native-score PR curves with the zero-score operating points.
- Precision, recall and coverage table, including paired operating-point CIs.
- Compact editable PDF/SVG and PNG panels with Arimo, a separate shared legend,
  explicit denominators and bootstrap details. Suggested comparison styling:
  recorded-window mode in AN-blue and 50 ppm in black.
- Short Results reference and full Methods explanation in the manuscript once
  the new results exist. Keep this as a baseline-checkpoint comparison, separate
  from the headline model benchmark.

The earlier study suggested larger effects for N. crassa/Phaeodactylum, but those
are leads, not results for this checkpoint. Their label provenance also differs:
the two projects used MaxQuant, while the three `muller_2024_5` cohorts used
MSFragger. Off-centre label masses alone do not establish poor instrument mass
accuracy; interpret acquisition, co-isolation and search-label selection
separately. Do not claim a causal search-engine effect from these cohorts.

## Existing manuscript draft

The DAIS manuscript is at
`/dais/u/phih/Documents/papers/alphanovo_paper`. It already contains local edits
to `sections/02_results.tex`, `sections/04_methods.tex` and
`sections/08_supplementary.tex`, plus
`figures/fig_supp/ablations/ablations.pdf`: the completed relative ablation
figure is Supplementary Fig. S3, and its Methods subsection is
`sec:methods-ablations`. Those paper-repository edits were not pushed to Overleaf
and are separate from this code branch. Preserve or transfer them separately
before integrating the new metadata comparison.
