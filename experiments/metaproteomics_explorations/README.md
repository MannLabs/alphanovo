# Figure 5: raw inputs to finished artwork

The entry point is `figure5_workflow.py`. It constructs discovery candidates,
runs matched DDA searches, calculates the scientific tables and renders the main
figure and one consolidated validation and mapping supplement. Analysis uses flat files
and the repository's existing Python dependencies.

## Inputs

Copy [figure5.yaml](figure5.yaml) and fill every required path and resource limit.
Paths are relative to that configuration file. The raw cohort CSV has exactly:

```csv
sample,group,injection,prediction_csv,mzml
technical_1,Technical,1,predictions/technical_1.csv,mzml/technical_1.mzML
```

Supply all 48 distinct acquisitions: 12 `Technical`, 15 `Workflow`, 11 `Intra`
and 10 `Inter`. Only technical acquisitions have injection numbers, exactly
1–12. `sample` must match the mzML stem; prediction files retain their original
scan, precursor, charge, peptide, modified peptide, score and ambiguity columns.
Configured file paths are used directly and recorded in configuration and artifact
records; inputs and installed tools are not fingerprinted or monitored for changes.

The configuration also requires:

- Target reference FASTAs for UHGP-90, human and contaminants; complete UHGP-100
  and UniRef100 FASTAs; NCBI nodes, names, merged and deleted taxonomy files.
- Complete UHGP-90 and UHGP-100 membership TSVs, with unheaded representative
  and member columns, matching the supplied catalogues.
- The FragPipe workflow and MSFragger parameter file defining chemistry,
  digestion, tolerances, isotope range and nominal confidence filters.
- Installed FragPipe, its tools folder, the supported MSFragger 4.1 JAR,
  Philosopher, a JDK containing `java`, `javac` and `jar`, and `rsvg-convert`.
- A reviewed food catalogue JSON with its evidence-linked selection files.

Arimo must be installed for publication artwork. Set `output_root` to a fresh
generation under the shared `explorations_anchor_mapping/outputs/` directory.
Set `scratch_root` to a user-owned directory with mode `0700`, preferably on
node-local storage. Existing outputs and original inputs are never overwritten.

## Scientific definitions

Candidate selection uses the original AlphaNovo score ≥0.9, peptide length ≥9
and ≥9 resolved positions outside ambiguity bags, across all saved prediction
rows. Duplicate physical owners remain distinct. Screening uses their own
measured mzML evidence; a sequence is retained only when every discovery owner
has complete negative reference evidence. Incomplete execution cannot establish
reference absence.

Held-out injection sets are A={1,4,7,10}, B={2,5,8,11}, C={3,6,9,12}.
Candidates are constructed separately from each fold's eight discovery runs,
all twelve technical runs, and the pooled 48-run cohort. The all-twelve condition
includes evaluation injections and is not an independent discovery experiment.
Technical injections are not biological replicates.

The five candidate populations feed eleven independent search/rescoring batches:
pooled standard/augmented; standard/augmented for each held-out fold; and the
all-twelve candidate condition evaluated separately in each fold. References
retain native digestion. AlphaNovo entries remain intact peptides, including
internal cleavage sites and leading methionines; targets and decoys use the same
native adapter. Reported AN support requires a complete offered parent form.

Held-out exact full-length recovery uses the shared I/L normalization, so I/L
spellings of the same peptide are equivalent. Other supported full-length
sequences remain compatible-only unless the candidate also has exact recovery.
Every frozen candidate remains in the denominator; shorter products do not
count as recovery.

After confidence estimation, every target condition and source class uses
reported `psm.tsv` `Probability >= 0.99`, inclusively, before counting, peptide
deduplication or aggregation. Peptide-report endpoints require qualifying target
PSM support. This shared predicate is in `alphanovo.utils.entrapment`; it does
not replace the configured nominal PSM, ion and peptide filters.
A PSM is target-owned when its complete, nonempty protein-owner set contains a
non-decoy accession, even if its primary accession is a decoy.

Panel d compares within-series genus PSM compositions. Accepted AN+ target PSMs
are collapsed to complete-hit named genera and normalized by each acquisition's
genus-assigned PSM total. SciPy computes Bray–Curtis distances; the figure reports
the fraction of all accepted PSMs contributing to these profiles. Taxonomically
unresolved or incomplete assignments remain outside the profiles. Unresolved
primary source ownership or duplicate accepted spectrum owners instead stop the
projection; they do not silently change its denominator. The pair and coverage
CSVs support lightweight layout iterations without rereading the observation table.

Publication selection follows peptide-level aggregation. Every verified-omission,
locally distinguishing observation/locus candidate is retained in streamed JSONL
until its peptide's strongest supported claim is known. The publication example
requires measured distinguishing ions and ranks strongest supported claim,
peptide length, then peptide/locus/observation identity.

## Execution

Use the repository environment. `check` reads paths and the small cohort manifest;
scientific stages run inside an existing SLURM allocation or via `submit`.

```bash
uv run --no-sync python -m experiments.metaproteomics_explorations.figure5_workflow check --config figure5.yaml
uv run --no-sync python -m experiments.metaproteomics_explorations.figure5_workflow submit --config figure5.yaml --stage prepare
uv run --no-sync python -m experiments.metaproteomics_explorations.figure5_workflow submit --config figure5.yaml --stage search --search-parallelism 3
```

Wait for each prerequisite to finish. Then submit `--stage report`,
`--stage taxonomy` and `--stage validation` in that order. Search arrays preserve
whole rescoring populations and cap concurrency explicitly. A single batch can
run with `--stage search --search-name crossfit_A_augmented`, using a fresh owned
search directory. Size CPU, memory, heaps and wall time explicitly; local worker
pools stay within the allocation. `submit --stage all` executes the same complete
sequence within one allocation, with searches sequentially.
Prepared search CPU, memory, heap, inventory and wall-time limits must match the
current configuration before submission or execution; changed native limits
require a fresh generation.

Rendering only reads completed scientific tables and does not require SLURM:

```bash
uv run --no-sync python -m experiments.metaproteomics_explorations.figure5_workflow run --config figure5.yaml --stage render
```

## Code and outputs

The direct flow is `figure5_inputs` → `figure5_screening` → native
`alphanovo.cli.dda_search` → `figure5_search_results` → `figure5_taxonomy` /
`figure5_validation` / `figure5_clustering` → `figure5_render`.
`figure5_composition` derives the genus PSM distance panel from projected accepted
observations and completed peptide taxonomy. The mapping and
observation-owned screening helpers retain exhaustive coverage with typed
Parquet files, native Arrow operations and numeric file indexes. Sorting uses
Arrow grouping and sorting; joins use its streaming Acero hash join. Projected
sort inputs and join lookup tables must fit the configured stage memory, with
headroom reserved for native working storage. Insufficient memory fails before
publishing a result; increase both the allocation and configured memory together.
Taxonomy scan memory covers index construction, one shared immutable owner and
aggregate worker scratch. Repetitive seed hits and bag-verification storage are
charged when resolving chunk sizes. An indivisible protein or header that cannot
fit fails instead of being split or omitted. Both complete clustering reference
scans reuse one isolated shared index.
Direct `figure5_taxonomy map` calls require `--memory-gb`; the workflow supplies
the configured stage budget.

Held-out assessment forms and ownership use file-backed mass/owner lookups with
bounded worker caches and stage-wide concurrency limits. Dense precursor windows
or owner spans that cannot fit the declared allowance fail; they never become
negative scientific evidence. Direct assessment calls require a per-worker
`--memory-bytes` allowance; the workflow derives it from total stage memory.

Each generation contains `inputs/`, `sequence_preparation/`, `search_inputs/`,
`PREPARED.json`, `searches/`, `reporting/summary/`, `taxonomy/`, `validation/` and
`artwork/{main,supplement}/`. Each stage writes into its final configured directory
and writes a completion marker after successful processing. Markers record input
and output paths, scientific settings and ownership; they do not certify file
contents or source code. Temporary files for atomic writes and native processing
remain private. Treat inputs as stable during a run.

Yield endpoints are `reinjection_yields.json` and `pooled_endpoints.json`.
Held-out report tables are `observations.parquet`, `candidate_recovery.parquet`
and `per_fold.csv`. Final taxonomy tables contain cohort peptide LCAs, aggregate
species contributions, reviewed food counts and the frozen food catalogue.

Recovery percentages with no discovery candidates are undefined: numeric rows store
`null`, and labels and captions show `n/a` with `0/0`. The pooled evidence stream
is `spectra/examples.jsonl`; ranking consumes it after aggregation.
Individual panels are unlettered and assembled lettering remains editable.

Ruff check and format run through the repository's pre-commit hooks and PR CI.

The main figure follows search gain, replicate consistency and biological interpretation.
Search yield and held-out reference building share the top row. Branching replicate
diagrams sit beside genus PSM composition Bray–Curtis distance in the middle row,
with taxonomic resolution and food-associated peptides side by side below. The
food panel shows named species on one count scale; full counts remain in the
underlying tables. Wheel rim labels are paired
reference-only | AlphaNovo-appended counts within AN+, not fractions. The single
supplement combines recovery and clustering evidence with human-first exclusive
attribution and mapping coverage. Human-compatible peptides receive priority in
that comparison only; main LCA and food definitions remain unchanged. Unmapped
requires completed negative searches against every declared reference.
