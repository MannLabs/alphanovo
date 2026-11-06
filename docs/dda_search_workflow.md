# DDA search workflow

The DDA workflow shares inference, FASTA extension and stage submission with the [DIA workflow](dia_search_workflow.md) through [`config/search_stages/shared.yaml`](../config/search_stages/shared.yaml) and [`alphanovo/cli/search.py`](../alphanovo/cli/search.py); [`config/dda_search.yaml`](../config/dda_search.yaml) adds the search and analysis stages:

```mermaid
flowchart LR
    I[Inference array] --> F[Extend FASTA]
    F --> S[MSFragger search and confidence estimation]
    S --> A[Analyze accepted matches]
```

Stock FragPipe digests reference proteins and added AlphaNovo (AN) entries alike, as the DIA spectral library does. Reference decoys are reversed proteins; AN decoys are reversed with the C-terminal residue kept, and a decoy identical to an AN target is left out. A spectral-library generation stage is unnecessary for this DDA search.

Run from the repository root:

```bash
uv run python -m scripts.dda_search \
  dda_search/dataset=cross_species \
  cross_species.species=E_coli
```

The cross-species profile uses the measured DDA acquisitions, HDF inputs, checkpoint and species proteomes used by the cross-species experiments. It defaults to `E_coli`; the profile lists the other supported species. Its output directory is separate from the entrapment experiment outputs.

Hydra composes native Submitit configuration. `workflow.executor` supplies `AutoExecutor` constructor arguments; each stage supplies native `update_parameters` arguments. The workflow submits each stage with its own `workflow.stages.<stage>` settings and an `afterok` dependency on the preceding stage. Do not add Hydra's `-m` flag. Stage resources can be changed directly:

```bash
uv run python -m scripts.dda_search \
  dda_search/dataset=cross_species \
  workflow.stages.search.cpus_per_task=64 \
  workflow.stages.search.mem_gb=128 \
  msfragger.ram_gb=96
```

SLURM-specific stage parameters use the `slurm_` prefix, such as `slurm_partition` and `slurm_array_parallelism`. Set the log directory through `workflow.executor.folder`.

Inference arrays allow four concurrent GPU tasks by default. Keep partition choices and concurrency within the cluster's current limits.

To use existing predictions, set `paths.predictions` and start at `extend_fasta`:

```bash
uv run python -m scripts.dda_search \
  dda_search/dataset=cross_species \
  'paths.predictions=[/path/to/*_predictions.csv]' \
  workflow.from_stage=extend_fasta
```

`workflow.from_stage` selects that stage and everything downstream. `workflow.only_stage` selects one stage. The available values are `inference`, `extend_fasta`, `search` and `analysis`; combine neither selector with a non-default value of the other. Starting at a later stage requires its inputs to exist. Before submitting the search stage, the workflow checks the FragPipe workflow template with its overrides (decoy tag `rev_`, MSFragger enabled) and refuses an existing `search_inputs/` or `search/` directory; move or remove them to rerun the search.

`extend_fasta` checks predictions against all configured reference FASTAs using exact sequences, resolved sequence stretches around ambiguous positions, and up to two mass-equivalent substitutions by default. Adjust these through `filter`; include contaminants in `paths.reference_fastas` when they belong in the reference search.

The search stage builds the target/decoy FASTA, FragPipe workflow and DDA manifest. The defaults use the digestion and modifications of the DIA searches (7–30 residues, one missed cleavage, at most one variable modification, no methionine clipping or protein N-terminal acetylation) with FragPipe 22: MSFragger 4.1, MSBooster predictions, Percolator and Philosopher; mass calibration and ProteinProphet are disabled. Philosopher applies separate nominal 1% filters to peptide-spectrum matches, peptides and ions. The analysis counts target peptide-spectrum matches with reported `Probability >= 0.99` before peptide deduplication and stops on a missing or nonfinite probability. A match counts as AlphaNovo-only when every target protein it maps to is an AN entry. [`alphanovo/utils/entrapment.py`](../alphanovo/utils/entrapment.py) holds this acceptance and source-credit rule for the analysis, the entrapment experiment and Figure 5.

Installed tool paths live under `tools`. `msfragger.workflow_template` supplies the base FragPipe workflow; `msfragger.workflow_overrides` changes individual fields. `msfragger.database_slices` controls database splitting, and `msfragger.ram_gb` sets FragPipe's RAM budget within the search allocation. MSFragger writes its outputs next to each acquisition, so the search reads acquisitions from a private directory: `paths.scratch_root` places copies and temporary search files on local scratch, which are removed after the search; without it, the search links to the acquisitions from `search/inputs/`.

Experiment code can prepare specialized candidate FASTAs and search populations, then use the same search worker with explicit `paths.target_decoy_fasta`, `paths.fragpipe_workflow` and `paths.fragpipe_manifest`. Experiment-specific discovery, entrapment estimates and Figure 5 analyses remain in their experiment modules.

`paths.output_dir` has no default; dataset profiles or an explicit override set it, so two runs never share prediction CSVs or `extended.fasta`.
The output directory contains `predictions/`, `extended.fasta`, prepared search files under `search_inputs/`, MSFragger and confidence reports under `search/`, and the summary `dda_search_report.txt`.
Permanent outputs use normal directory permissions, allowing the parent's default ACLs or the process umask to govern sharing. Temporary working directories remain private.

FragPipe outputs remain unchanged. Source classification uses complete protein assignments, which are retained in the analysis records.

## Pseudo-FDR filtering

`uv run python -m alphanovo.cli.pseudo_fdr --config /path/to/pseudo_fdr.yaml` filters existing AlphaNovo predictions using reference-search labels. Each prediction CSV is read once, and pooled and group calculations reuse the same peptide matches. Example configuration:

```yaml
paths:
  output_dir: /path/to/pseudo_fdr
acquisitions:
  sample.a:
    predictions: /path/to/predictions.csv
    source_file: /path/to/sample.a.hdf
  sample.b:
    predictions: /path/to/predictions.csv
    source_file: /path/to/sample.b.hdf
psm_reports: [/path/to/psm.tsv]
groups: {condition_a: [sample.a], condition_b: [sample.b]}
```

Acquisition keys are the basenames in FragPipe's `Spectrum` column, including any dots. `source_file` must equal the prediction CSV value, and `spec_idx` must be the acquisition's actual scan number. Each labelled scan's FragPipe `Observed M/Z` must lie within 0.01 m/z of the prediction's `prec_mz`, so a scan-numbering offset stops the run. Predictions use the current `Alphabet` token IDs in `peptide_prediction`, with `score` and `beam_rank`; only rank zero contributes, once per acquisition and scan. Labels retain modifications through AlphaBase's MSFragger translator and use the existing mass-based peptide matching, including I/L equivalence. Conflicting labels for one scan raise an error naming the scans, as do a configured acquisition without predictions or accepted labels, and two modifications on one residue.

Supply reference-only Philosopher `psm.tsv` reports after the existing 1% filters. Labels must pass `Probability >= 0.99` and have at least one protein in `Protein` or `Mapped Proteins` without the `rev_` decoy prefix, the rule used by the DDA search report. A label on an appended `a|` protein raises an error, because it would let AlphaNovo agree with itself. To run a search first, set `search` to a prepared DDA YAML with explicit reference target/decoy FASTA, FragPipe workflow and manifest paths. Its digestion and modification settings are used unchanged. The existing Submitit search stage runs the DDA worker followed by filtering. Its output directory must differ from the pseudo-FDR output directory. Labels are read from every `psm.tsv` under its output directory, so omit `psm_reports`.

The cutoff is the lowest score giving at least `1 - fdr` agreement on labelled spectra, accepting tied scores together with `score >= threshold`. Defaults are `fdr: 0.05` and `filtering: pooled`. The pooled calculation always runs; configured groups must partition acquisitions and are calculated separately. Set `filtering: group` to apply each group's own cutoff. Groups without a valid cutoff accept nothing, with no pooled substitution. Omit `groups` for a pooled-only calculation. Pseudo-FDR filtering reads DDA labels only.

Predictions at or above the cutoff are accepted, except labelled spectra whose prediction disagrees with the reference label. `accepted_predictions.csv` keeps `source_file`, `spec_idx`, `score`, `beam_rank`, `prec_mz`, `peptide_prediction`, the two detokenized sequences and `sequence_with_bags`, and adds acquisition (`raw_name`) and group. `thresholds.csv` reports each cutoff (infinite when none is valid), population size, labelled count, accepted and accepted labelled counts, and agreement. Pooled counts include all groups; group rows partition that population. Their accepted counts describe each row's own cutoff and, like `accepted_predictions.csv`, leave out predictions that disagree with their reference label, so the rows of the selected filtering add up to the written predictions. Accepted labelled counts and agreement include those disagreeing predictions, because they measure the cutoff. The resolved configuration (`pseudo_fdr.yaml`) and log (`pseudo_fdr.log`) are saved alongside these outputs. This surrogate FDR transfers labelled-subset agreement to unlabelled spectra; it does not separately estimate errors among novel peptides.

To append accepted peptides to one combined reference FASTA, add:

```yaml
extend_fasta:
  reference_fastas: [/path/to/reference.fasta]
  options: {}
  workers: 1
```

Pseudo-FDR filtering passes `accepted_predictions.csv` to the existing `alphanovo.cli.extend_fasta.extend_fasta` function and writes `extended.fasta` under `paths.output_dir`. Selection uses `score >= threshold`, including ties, with each prediction's pooled or group cutoff, and excludes predictions that contradict their reference label. The extension applies no additional score cutoff. Its existing I/L deduplication, exact reference matching, anchor-bag matching and mass-equivalent reference matching determine which sequences are appended. With no accepted predictions, the output contains the references alone.

Prediction CSVs must contain every column listed above for `accepted_predictions.csv`; FASTA extension uses `peptide_prediction_detokenized_unmodified`, `peptide_prediction_detokenized` for modification-aware matching, and `sequence_with_bags` for anchor-bag or full-coverage filtering. `options` accepts the existing `FilterOptions` settings, such as `require_full_coverage: true` or `use_mass_equiv: false`; leave it empty to use their defaults. The pseudo-FDR cutoff supplies `score_min`. Omit `extend_fasta` to produce the calibrated predictions without extending a reference.
