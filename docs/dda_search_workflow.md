# DDA search workflow

The DDA workflow follows the DIA workflow's Hydra configuration and Submitit stage dependencies:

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

`workflow.from_stage` selects that stage and everything downstream. `workflow.only_stage` selects one stage. The available values are `inference`, `extend_fasta`, `search` and `analysis`; combine neither selector with a non-default value of the other. Starting at a later stage requires its inputs to exist.

`extend_fasta` checks predictions against all configured reference FASTAs using exact sequences, resolved sequence stretches around ambiguous positions, and up to two mass-equivalent substitutions by default. Adjust these through `filter`; include contaminants in `paths.reference_fastas` when they belong in the reference search.

The search stage builds the target/decoy FASTA, FragPipe workflow and DDA manifest. The defaults use the digestion and modifications of the DIA searches (7–30 residues, one missed cleavage, at most one variable modification, no methionine clipping or protein N-terminal acetylation) with FragPipe 22: MSFragger 4.1, MSBooster predictions, Percolator and Philosopher; mass calibration and ProteinProphet are disabled. Philosopher applies separate nominal 1% filters to peptide-spectrum matches, peptides and ions. The analysis counts target peptide-spectrum matches with reported `Probability >= 0.99` before peptide deduplication. A match counts as AlphaNovo-only when every target protein it maps to is an AN entry.

Installed tool paths live under `tools`. `msfragger.workflow_template` supplies the base FragPipe workflow; `msfragger.workflow_overrides` changes individual fields. `msfragger.database_slices` controls database splitting, and `msfragger.ram_gb` sets FragPipe's RAM budget within the search allocation. `paths.scratch_root` optionally places temporary search files on local scratch.

Experiment code can prepare specialized candidate FASTAs and search populations, then use the same search worker with explicit `paths.target_decoy_fasta`, `paths.fragpipe_workflow` and `paths.fragpipe_manifest`. Experiment-specific discovery, entrapment estimates and Figure 5 analyses remain in their experiment modules.

`paths.output_dir` defaults to `/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/dda_search`; dataset profiles and explicit overrides can select another output directory.
The output directory contains `predictions/`, `extended.fasta`, prepared search files under `search_inputs/`, MSFragger and confidence reports under `search/`, and the summary `dda_search_report.txt`.
Permanent outputs use normal directory permissions, allowing the parent's default ACLs or the process umask to govern sharing. Temporary working directories remain private.
