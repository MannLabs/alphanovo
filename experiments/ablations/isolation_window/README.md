# Isolation-window comparison

Compare recorded isolation windows with a 50-ppm precursor rule using the same
checkpoint and spectra. Both profiles retain native confidence scores and the
precursor-mismatch penalty. Inputs need recorded window bounds; synthesized
constant-width mirrors do not substitute for acquisition metadata.

For labelled spectra, [run.py](run.py) reports precision, recall and coverage at
native score thresholds, including all emissions and scores at least zero.
Precision is correct peptides per retained prediction; recall is correct peptides
per input spectrum; coverage is retained predictions per input spectrum. Paired
backbone bootstrap intervals describe sampling uncertainty for the selected
checkpoint.

```bash
uv run --no-sync python -m experiments.ablations.isolation_window.run \
  --manifest /absolute/inference/full/manifest.json \
  --output /path/to/alphanovo_paper/supplementary_data/isolation_window/analysis
```

Plan the `metadata` study with the [native inference workflow](../inference/README.md).
Use the same GPU for the two modes of each dataset. The analysis reads completed
predictions, verifies their spectrum pairing and recomputes peptide mass
correctness independently of the saved confidence scores. An existing
acquisition audit can optionally be supplied with `--acquisition-audit`.

For unlabelled applications, [applications.py](applications.py) plans paired
inference and [paired_emissions.py](paired_emissions.py) reports coverage,
precursor agreement and prediction changes. Token-exact and mass-matched
agreement are separate measures; neither establishes peptide correctness.
[plasma_inputs.py](plasma_inputs.py) prepares window annotations from acquisitions.

The paper repository holds the rationale, source tables, exported panels and
manuscript table. Its `datasets.csv` supplies explicit `dataset`, `species`,
`search_workflow` and `acquisition_project` fields. Refresh the table directly in
the supplementary section from native counts at both operating points:

```bash
uv run --no-sync python -m experiments.ablations.isolation_window.paper_table \
  --source /path/to/alphanovo_paper/supplementary_data/isolation_window/analysis/operating_points.csv \
  --datasets /path/to/alphanovo_paper/supplementary_data/isolation_window/datasets.csv \
  --output /path/to/alphanovo_paper/sections/08_supplementary.tex \
  --table-label tab:isolation-window-reference-workflow
```

The table has nine columns: species, label workflow, spectrum count, then ppm
recall, window recall and their difference for all emissions and for score ≥0.
Pooled recalls use summed correct and spectrum counts. The generator replaces
the labelled table's data rows while preserving its header, caption and notes.

Render the supplied paired intervals and correctness gains/losses:

```bash
uv run --no-sync python -m experiments.ablations.isolation_window.figures paired-effects \
  --analysis-root /path/to/alphanovo_paper/supplementary_data/isolation_window/analysis \
  --output-root /path/to/alphanovo_paper/figures/fig_supp/isolation_window/paired_effects
```

Export the original precursor metadata and render one histogram panel per
dataset, plus a shared legend:

```bash
uv run --no-sync python -m experiments.ablations.isolation_window.precursor_inputs \
  --manifest /absolute/inference/full/manifest.json \
  --output /path/to/alphanovo_paper/supplementary_data/isolation_window/precursors.csv

uv run --no-sync python -m experiments.ablations.isolation_window.figures reference-histograms \
  --offsets /path/to/alphanovo_paper/supplementary_data/isolation_window/precursors.csv \
  --datasets /path/to/alphanovo_paper/supplementary_data/isolation_window/datasets.csv \
  --precursor-mass-tol 50 --unit th --bin-width 0.01 --y-scale log \
  --output-root /path/to/alphanovo_paper/figures/fig_supp/isolation_window/reference_th
```

The signed delta is reference-peptide theoretical m/z minus model-input m/z.
Recorded lower and upper window edges and the two ppm boundaries use the same
coordinate, with their actual per-spectrum values. Histograms retain the full
range and normalize each distribution by its cohort's spectrum count. The log
axis changes only the display; exported binned counts retain zeros. Boundaries
are shown at isotope error zero; inference applies the configured isotope-error
range to both modes. To express the same distributions in ppm, use `--unit ppm
--bin-width 10` and a separate output directory. Each family exports PDF and PNG
panels, a standalone legend, exact bin counts and plotting definitions.

All plotting commands use `experiments.ablations.isolation_window.figures`;
run it with `--help` to select other figure families or rerender a completed bundle.
