# Metaproteomics: adding AlphaNovo peptides to a reference search

This analysis asks whether AlphaNovo predictions recover peptides missing from a
clustered gut protein reference. It compares reference-only searches with searches
that also contain AlphaNovo peptides, tests recovery in held-out injections, and
uses reference mapping to interpret the additional peptides. It produces Figure 5
and its supplementary figure.

[figure5_workflow.py](figure5_workflow.py) is the entry point.
Its search batches use the [shared DDA workflow](../../docs/dda_search_workflow.md),
with stock FragPipe and the digestion settings of the DIA searches.
[figure5.yaml](figure5.yaml) specifies input paths, scientific settings and compute
limits. [figure5_cohort.csv](figure5_cohort.csv) links 48 acquisitions to their
prediction CSVs and mzML files: 12 reinjections, 15 independent preparations,
11 longitudinal samples and ten individuals. `output_root` sets the analysis
directory, currently `/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/figure5`.

Configured paths are trusted. Stage records store input and output paths, settings
and scientific counts; stage dependencies establish execution order. Loading an
artifact does not authenticate its files or replay its producer's work. Scientific
checks retain the distinction between a completed comparison with no match and an
unfinished comparison.

From the repository root:

```bash
uv run python -m experiments.metaproteomics_explorations.figure5_workflow check --config experiments/metaproteomics_explorations/figure5.yaml
uv run python -m experiments.metaproteomics_explorations.figure5_workflow submit --config experiments/metaproteomics_explorations/figure5.yaml --stage inputs
uv run python -m experiments.metaproteomics_explorations.figure5_workflow submit --config experiments/metaproteomics_explorations/figure5.yaml --stage candidates
uv run python -m experiments.metaproteomics_explorations.figure5_workflow submit --config experiments/metaproteomics_explorations/figure5.yaml --stage prepare
uv run python -m experiments.metaproteomics_explorations.figure5_workflow submit --config experiments/metaproteomics_explorations/figure5.yaml --stage search --search-parallelism 3
```

`candidates` submits one array task per discovery set (pooled, all12 and each
fold), which run in parallel after `inputs`. Wait for every `candidates` task
before `prepare`, for `prepare` before `search`, and for every search before `report`. After
`report`, run `taxonomy` and `validation` in parallel; `render` requires both to
finish. Each `submit` command uses `sbatch`. Resources and search concurrency must
fit the cluster's limits. Temporary processing files use `scratch_root`.
Rendering requires Arimo and the configured SVG renderer.

To restart validation after acquisition spectra have been saved, run
`figure5_workflow resume-validation --config <config.yaml> --population reinjection`
or `--population pooled` inside a CPU allocation. This starts at spectrum grouping
and reuses the saved input tables, reference index, alignments and spectra.
If spectrum grouping finished, add `--from-step assessment` to reuse those blocks.
Completed comparison blocks are retained; interrupted blocks are recomputed.

## Terms and counting units

- A **PSM (peptide-spectrum match)** identifies a peptide in one measured spectrum.
  A peptide may have several PSMs, so PSM counts and distinct peptide counts differ.
- A **candidate** is a predicted peptide considered for addition to the reference.
  Candidates are distinct sequences with I and L treated as equivalent.
- **AN−** searches the reference alone; **AN+** also searches retained candidates.
- A **peptide form** specifies the sequence, modifications and their positions.
- An **ambiguity bag** is an interval where residue counts are known but their
  order is unresolved. An **ambiguity group** joins observed peptide sequences
  connected by the shared mass-equivalent replacement rules.
- A **cluster representative** is the protein kept by a clustered catalogue;
  its **members** are the proteins assigned to that cluster.

## From predictions to identified peptides

Discovery predictions require an AlphaNovo score ≥0.9, length ≥9 and at least nine
resolved residue positions. Every eligible saved prediction contributes its
sequence, modifications and ambiguity pattern. Repeated predictions stay separate
when checking whether a candidate has any reference explanation.

Discovery uses the shared [`extend_fasta`](../../alphanovo/cli/extend_fasta.py)
filter. It checks exact I/L-equivalent substrings, ambiguity bags with resolved
ends, and mass-equivalent alternatives with up to two substitutions. These include
D→N/E→Q reversions and alternatives involving carbamidomethylated cysteine. The
reversions replace a predicted D or E with reference N or Q, allowing an apparent
change to be explained by deamidation. If any prediction for a candidate matches
the reference under these rules, that candidate is excluded. The `discovery`
configuration sets these limits.

AN− uses `references.microbial`, `references.human` and `references.contaminant`.
AN+ adds the retained AlphaNovo peptides. MSFragger digests reference proteins and
added peptides alike, so an added peptide with more than one internal cleavage site
is searched only as its pieces. A PSM is AlphaNovo-only when every target protein it
maps to is an added entry. Accepted target PSMs require reported
`Probability >= 0.99`, inclusively.
Peptide-report membership also requires qualifying PSM support.

## Checking identified AlphaNovo spectra against the reference

Every accepted AN+ PSM assigned to an added AlphaNovo peptide receives a final
reference check, including matches with an AlphaNovo entry among alternative
accessions. This uses the original measured spectrum.

Python prepares reference peptides once using the configured enzyme, peptide
lengths, missed cleavages and initiator-methionine clipping. It retains peptides
outside MSFragger's internal bare-residue mass limits to avoid losing alternatives
at numerical boundaries. For each spectrum, the measured precursor mass and
allowed isotope offsets select possible reference peptides. All enabled
modifications and their possible positions are considered. Each alternative must
explain every measured peak assigned to the identified peptide's b/y fragments,
using the same ion series and charge within the configured tolerance.

This check has no substitution-depth limit. A result of no compatible reference
requires the complete comparison to finish; invalid or unfinished comparisons
remain explicit. Compatibility means passing this fragment criterion. It does
not rank the candidate against every alternative.

Doing this after identification keeps the expensive comparison focused on spectra
that support added AlphaNovo peptides. Increasing discovery substitution depth
rapidly increases the number of sequence alternatives. In an October 2026
single-worker sample, 164 distinct peptides reaching the two-substitution stage
produced 125,322 alternatives before deduplication across peptides (median 641,
maximum 3,538 per peptide). That stage took 330 seconds against 13,958,866 proteins
containing 4.44 billion residues. All discovery filters took 735 seconds for the
480 sampled distinct peptides. For the same subset of 64 peptides, depths three
and four generated 719,817 and 8,809,606 alternatives; one peptide generated
1,041,445 alternatives at depth four.

Those timings measure sequence filtering, including full reference scans. They do
not predict spectral-check runtime. The final check shares the prepared reference
and uses precursor-mass ranges to limit comparisons. Full-analysis spectral
runtime remains to be measured.

## Recovery and biological interpretation

Technical holdouts are A={1,4,7,10}, B={2,5,8,11}, C={3,6,9,12}. Each extension
uses the other eight injections. An extension built from all twelve injections is
also evaluated on the same four held-out injections for comparison. With the
pooled AN−/AN+ searches, this gives eleven independent search and rescoring runs.
Recovery counts retain every discovery candidate in the denominator and report
exact I/L-equivalent matches separately from additional compatible matches.
Only candidates that digestion keeps whole can be recovered at full length; they
are reported as a separate denominator.
Technical injections are not biological replicates.

Ambiguity groups contain only observed peptide sequences; unseen intermediates
do not connect groups. An AlphaNovo-only group has no reference-assigned member
in the search being counted. Groups, distinct peptides and PSMs
are reported separately.

Complete UniRef100 mapping supports taxonomic interpretation. Genus composition
counts accepted AN+ PSMs with completed, named-genus assignments and divides by
each acquisition's total number of such PSMs. A catalogue omission requires the
peptide to occur in UHGP-100, be absent from the searched reference, and have a
linked UHGP-90 representative that lacks it. Stronger evidence also requires
measured fragments that distinguish the alternatives and a completed reference
spectrum check.

## Outputs

The default configuration uses shared inputs and results under
`/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/figure5/`.
Results and logs go under `output_root`; temporary files use `scratch_root`.

Under `output_root`, `inputs/` contains selected predictions and acquisition paths;
`sequence_preparation/` records which candidates pass discovery filtering;
`search_inputs/` contains search configurations; and `searches/` contains search
outputs. Each candidate population's `COMPLETE.json` records filtering counts,
with prediction observations counted before peptide deduplication.

`reporting/summary/` contains search yields. `taxonomy/` contains reference mapping
and food-associated taxon summaries. `validation/reference/` holds the shared
reference peptide files. `validation/{reinjection,pooled}/` holds recovery,
reference-spectrum comparisons and catalogue-omission results.
`artwork/{main,supplement}/` contains figures and supporting tables.
