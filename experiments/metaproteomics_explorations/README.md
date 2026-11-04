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

From the repository root, check the inputs and then submit the stages. Each `submit` prints the
SLURM job ID; `--after` starts a stage only once the named jobs succeed, and
`--array-parallelism` limits how many candidate or search array tasks run at once.

```bash
config=experiments/metaproteomics_explorations/figure5.yaml
figure5() { uv run python -m experiments.metaproteomics_explorations.figure5_workflow "$@" --config "$config"; }
figure5 check
inputs=$(figure5 submit --stage inputs)
candidates=$(figure5 submit --stage candidates --array-parallelism 2 --after "$inputs")
prepare=$(figure5 submit --stage prepare --after "$candidates")
search=$(figure5 submit --stage search --array-parallelism 4 --after "$prepare")
report=$(figure5 submit --stage report --after "$search")
taxonomy=$(figure5 submit --stage taxonomy --after "$report")
validation=$(figure5 submit --stage validation --after "$report")
figure5 submit --stage render --after "$taxonomy" --after "$validation"
```

Candidates run one array task per discovery set and searches one per search. Rendering requires
the Arimo font.

## Terms

- **PSM**: a peptide identified in one measured spectrum. A peptide can have several PSMs.
- **Candidate**: a distinct predicted peptide (I and L treated as equal) considered for appending.
- **Ambiguity bag**: a stretch of a prediction whose residues are known but not their order.
- **Peptide group**: observed peptides connected by equal-mass residue replacements.
- **Cluster representative**: the protein UHGP-90 keeps for a cluster; the other proteins are its
  members.
