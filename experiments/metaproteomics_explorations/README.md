# Metaproteomics: adding AlphaNovo peptides to a reference search

This analysis asks whether AlphaNovo predictions recover peptides missing from a clustered gut
protein catalogue (UHGP-90). It compares a search of the reference alone (AN−) with a search that
also contains AlphaNovo candidates (AN+), tests whether candidates recur in held-out injections,
and maps the additional peptides to taxa and catalogue clusters. It produces Figure 5 and its
supplementary figure.

[figure5_workflow.py](figure5_workflow.py) is the entry point and [figure5.yaml](figure5.yaml) its
configuration. [figure5_cohort.csv](figure5_cohort.csv) lists the 48 acquisitions with their
prediction CSVs and mzML files. Searches run stock FragPipe through the
[shared DDA workflow](../../docs/dda_search_workflow.md) with the settings in
`config/dda_search.yaml`. [AGENTS.md](AGENTS.md) records the counting rules.

From the repository root, submit the stages. Each `submit` prints the
SLURM job ID; `--after` starts a stage only once the named jobs succeed, and
`--array-parallelism` limits how many candidate or search array tasks run at once.

```bash
config=experiments/metaproteomics_explorations/figure5.yaml
figure5() { uv run python -m experiments.metaproteomics_explorations.figure5_workflow "$@" --config "$config"; }
reference=$(figure5 submit --stage reference-prepare)
labels=$(figure5 submit --stage reference-search --array-parallelism 4 --after "$reference")
inputs=$(figure5 submit --stage inputs --after "$labels")
candidates=$(figure5 submit --stage candidates --array-parallelism 2 --after "$inputs")
prepare=$(figure5 submit --stage prepare --after "$candidates")
search=$(figure5 submit --stage search --array-parallelism 4 --after "$prepare")
report=$(figure5 submit --stage report --after "$search")
taxonomy=$(figure5 submit --stage taxonomy --after "$report")
validation=$(figure5 submit --stage validation --after "$report")
figure5 submit --stage render --after "$taxonomy" --after "$validation"
```

The reference-only searches run first because their accepted matches label the spectra on which
the prediction score cutoffs are calibrated: `inputs` keeps the predictions of each acquisition
at a 5% pseudo-FDR (`selection.fdr`) through the
[pseudo-FDR filter](../../docs/dda_search_workflow.md#pseudo-fdr-filtering). Candidates run one
array task per discovery set and each search stage one per search. Rendering requires the Arimo
font.

## Terms

- **PSM**: a peptide identified in one measured spectrum. A peptide can have several PSMs.
- **Candidate**: a distinct predicted peptide (I and L treated as equal) considered for appending.
- **Ambiguity bag**: a stretch of a prediction whose residues are known but not their order.
- **Peptide group**: observed peptides connected by equal-mass residue replacements.
- **Cluster representative**: the protein UHGP-90 keeps for a cluster; the other proteins are its
  members.

## Pooled shuffled entrapment

The entrapment experiment pairs pooled candidates, including candidates with
unresolved residue order, with one shuffled control each. Controls preserve
composition, length and the C-terminal residue. They exclude reference matches,
all proposed sequences and mass-equivalent alternatives, and all proposed
ambiguity patterns at every score and beam.

Controls come from `experiments.entrapment.build.build_shuffled_pairs`, the
routine of the cross-species entrapment panels: every pass draws one random
shuffle for each candidate still without a control and screens the new draws.
A candidate is dropped from the entrapment search after 20 rejected shuffles.
Its predictions remain in the control exclusion checks. The pairing receipt records the original candidate count and the
dropped candidates.

```bash
ssh -F /dev/null hpcl11
cd /fs/gpfs41/lv07/fileset03/home/b_mann/lebedev/alphanovo/worktrees/pr305-fixes
uv run python -m experiments.metaproteomics_explorations.entrapment submit \
  --config experiments/metaproteomics_explorations/entrapment.yaml
```

The configuration selects the saved pooled search and a fresh `paths.output_dir`.
The shared search executor chains preparation, one search, analysis and rendering
on hpcl11. Use `submit --stage prepare` to generate and check inputs without
submitting a search. Each stage's resources use the shared `workflow.stages` format.
The saved FragPipe settings and pooled rescoring population are reused. Each
candidate sits next to its control in the FASTA, followed by their reversed
search decoys; entrapment controls are ordinary search targets.

Analysis refilters the scored search at the existing DDA FDR thresholds and reports
the shared lower, combined and paired estimates, before and after requiring PSM
probability ≥0.99. Counts use distinct complete I/L-equivalent candidate/control
sequences of 9–30 residues. The denominator excludes reference-shared assignments
and shorter digestion products. Per-acquisition summaries use the pooled filters.
The output directory holds the pairing receipt, pooled
and per-acquisition sweep CSVs, the 1% summary and editable PDF/PNG calibration
plots. Temporary files and caches also stay in that directory.
