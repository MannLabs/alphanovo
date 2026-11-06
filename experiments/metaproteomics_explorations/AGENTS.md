# Figure 5 metaproteome workflow

`README.md` introduces the analysis and its commands. This file records the rules the code
implements, so changes keep the manuscript numbers reproducible.

## Configuration and stage records

`figure5.yaml` holds input paths, the prediction selection (`selection`), the held-out folds
(`folds`), the discovery filters (`discovery`), the supplementary spectrum example
(`validation.example`), compute limits and tools. FragPipe search settings
come from `config/dda_search.yaml`, which the search stage composes on top of FragPipe's
`Default.workflow`. Configured paths and stage outputs are trusted: stages whose outputs later
stages locate write a `COMPLETE.json` with those paths, settings and counts, and stage order is enforced
by `sbatch --dependency=afterok` chaining (`submit --after`), not by re-reading or re-validating
earlier outputs. Stage outputs are written
once; a rerun of a stage writes to a new directory.

## Candidates

A prediction is eligible with score ≥ `selection.min_score`, length ≥ `selection.min_length` and
at least `selection.min_resolved` residues outside ambiguity bags. Repeated predictions stay
separate when checking whether a candidate has any reference explanation.

Discovery uses the shared `extend_fasta` filter: exact I/L-equivalent substrings, ambiguity bags
with resolved ends, and mass-equivalent alternatives with up to two substitutions, including
D→N/E→Q reversions and alternatives involving carbamidomethylated cysteine. A candidate is
excluded when any of its predictions matches a reference under these rules.

## Searches and counting

AN− searches `references.microbial`, `references.human` and `references.contaminant`; AN+ also
searches the retained candidates. MSFragger digests reference proteins and appended candidates
with the same rule, so a candidate with internal cleavage sites is searched as its pieces.

- A PSM is credited to AlphaNovo only when every target protein it maps to is an appended entry;
  otherwise it is credited to the reference. Decoy-only rows are excluded, not credited. Peptides
  MSFragger digests from appended entries keep this credit; they are not screened against the
  references again.
- Each scan counts once: when a scan is accepted at several charges, the row with the higher
  reported `Probability` is kept (the earlier report row on ties).
- An I/L-normalized peptide of the expanded pooled search counts as reference when any of its
  accepted PSMs is credited to the reference, and as AlphaNovo only when none is. The pooled
  cohort, taxonomy, species and food counts and the catalogue-omission population follow this
  reference precedence.
- Accepted target PSMs require reported `Probability >= 0.99`; FragPipe writes it as one minus the
  Percolator PEP. Peptide-report membership also requires a qualifying PSM.
- A peptide group (`ambiguity_groups` in the tables) joins observed sequences from all searches
  together that differ by one mass-equivalent replacement per link; the D→N and E→Q reversions do
  not link sequences, and unseen intermediates do not connect groups. A group is AlphaNovo-only
  when no member is credited to the reference in the search being counted.
- Groups, distinct peptides and PSMs are reported separately.

## Held-out recovery

Each fold searches its four held-out technical injections with candidates from the other eight,
and again with candidates from all twelve. Yield is the number of AlphaNovo-only peptide groups
with eight-injection candidates divided by the number with twelve-injection candidates. Candidate
recovery counts every discovery candidate in the denominator; a candidate is recovered when an
accepted PSM of the expanded held-out search carries its I/L-normalized sequence or one
mass-equivalent replacement of it, and only candidates the digestion keeps whole can be
recovered. Technical injections are not biological replicates.

## Taxonomy and catalogue omissions

Taxonomy maps each I/L-normalized peptide accepted in the expanded pooled search. Its queries are
the peptide, its alternatives with one mass-equivalent replacement, its carbamidomethylated-cysteine
alternatives and the residue bags of its fragment-annotated PSMs; these are matched against
UniRef100, UHGP-90, the human proteome and cRAP. Taxonomy, held-out recovery and peptide groups use
one mass-equivalent replacement; discovery uses two (`discovery.mass_equiv_max_substitutions`).
The lowest common ancestor covers every UniRef100 cluster TaxID the queries hit, after following
`merged.dmp`. A peptide with a bag too short to search, or with a deleted or unplaceable TaxID,
keeps an `incomplete_*` status and no taxon, and is counted in the supplementary mapping summary. Genus composition counts accepted AN+ PSMs
with named-genus assignments, divided by each acquisition's total of such PSMs. A catalogue
omission is a peptide that occurs in UHGP-100, is absent from every searched reference, and whose
UHGP-90 representative lacks it. The supplementary example spectrum is annotated with alphabase
b/y fragments at the expanded search's fragment tolerance.

## Outputs

Under `output_root`: `inputs/` (eligible predictions, cohort and folds), `sequence_preparation/`
(discovery filtering), `search_inputs/` and `searches/`, `reporting/summary/` (search yields),
`taxonomy/`, `validation/{reinjection,pooled}/` (recovery and catalogue omissions) and
`artwork/{main,supplement}/`. Temporary files go under `scratch_root`.

- Prefer native operations in existing dependencies over custom data-processing
  frameworks, without adding dependencies.

## Shuffled entrapment

The pooled entrapment experiment uses the prepared pooled candidates, including
partially resolved backbones, apart from explicitly approved exclusions. It
searches the same acquisitions with the saved FragPipe settings. Count complete
candidate/control sequences of 9–30 residues;
digestion products do not enter the entrapment estimates.

Every shuffled control must be incompatible with its parent's ambiguity pattern
and every other proposed sequence and ambiguity pattern, across all scores and
beams of all input predictions. Do not restrict this exclusion to eligible or
retained candidates. Patterns without a searchable anchor must still be checked.
Redraw excluded controls and stop before searching if any original candidate
cannot receive a valid partner; never silently shrink the candidate set.

For the Figure 5 pooled experiment, exclude parents with no permitted shuffled
control. The initial exclusions were `ESDNFPFFER` and `INAEHSNIHK`, whose
permitted shuffles are covered by other proposed bags. Exhaustive checks also
exclude `QQQQQQQQQQII`, `QQQQQQQQQQQII`, `EQEEEERGR` and `IFDNDIYTK`: all
alternatives fail the prediction or reference exclusions. Record all six in
the configuration and pairing receipt. Their original sequences and bags still
exclude matching controls. Retain accepted controls across retries and save
accepted pairs after each screening pass.

Interleave each candidate and shuffled entrapment in the FASTA. In the search
database, order each appended group as candidate, entrapment, candidate's reversed
search decoy, entrapment's reversed search decoy, omitting only the decoys excluded
by the shared decoy builder. Preserve the reference entries and their decoys.

Submit through hpcl11 to p.hpcl10 with normal_mann QoS. Keep all generated
outputs, scratch and caches under the configured project-storage output root.

Fold small follow-up fixes for this experiment into the existing Figure 5 PR
branch. Create a separate PR only when the user explicitly requests one.

When the user requests half-hour checks, provide updates to the user at that
interval. Writing scheduler states to local files alone does not satisfy this
request. Verify that a scheduled check can wake the conversation or deliver an
authorized notification before promising updates; state the limitation when no
such mechanism is available. Check the active task's wait/wake tools as well as
scheduled-task controls. An active waiting task can resume and post checks;
absence of a scheduling tool does not establish that monitoring is unavailable.
