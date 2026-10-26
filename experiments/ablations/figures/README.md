# Ablation figures

`plot.py` renders peptide recall and beam-budget comparisons as PDF and PNG panels. Recall is the percentage of all evaluated spectra sequenced correctly, with the recorded `score >= 0` gate. Columns show validation and individual test species, grouped by digestion regime.

```bash
uv run --no-sync python -m experiments.ablations.figures.plot recall \
  --study logs/ablations/study.json --output-root logs/ablations/recall
uv run --no-sync python -m experiments.ablations.figures.plot render \
  --analysis logs/ablations/recall/statistics/analysis.json \
  --output-root logs/ablations/figures
```

`recall` and `beam` calculate statistics before plotting. `render` uses saved estimates and intervals without recalculating statistics. Outputs contain the panel, analysis metadata and measured geometry in `layout.json`. Only complete comparisons with consistent spectrum and backbone denominators are plotted.

For recall, `--plot-config` accepts a YAML file whose only setting is `x_ranges`. Its keys are the displayed cohort identifiers:

- `Validation: Monodelphis domestica`
- `Test: Phaeodactylum tricornutum`
- `Test: Chromera Velia`
- `Test: Oryzias latipes`
- `Test: N crassa`

Supply every displayed cohort. Each value contains one continuous range, `[[minimum, maximum]]`, or two separated ranges, `[[minimum, break_start], [break_end, maximum]]`, in percent. Studies containing MASSIVE require two explicit ranges for each cohort. Choose these limits from the completed results; the renderer does not infer them. Each estimate and its available interval must fit wholly within one range. The segment widths are proportional to their numerical spans, endpoint labels retain the configured limits, and `layout.json` records the ranges and ticks. Without MASSIVE or a plot configuration, recall uses its continuous automatic scale.

```bash
uv run --no-sync python -m experiments.ablations.figures.plot render \
  --analysis logs/ablations/recall/statistics/analysis.json \
  --plot-config logs/ablations/recall-ranges.yaml \
  --output-root logs/ablations/figures-with-breaks
```

[peptide_recall.py](peptide_recall.py) computes paired 95% percentile confidence intervals by resampling the full observed number of unmodified, I/L-normalized peptide-backbone clusters with replacement. The calculation retains spectrum weighting; the spectrum count varies between draws. Bootstrap settings come from the study. Intervals describe evaluation-sample uncertainty conditional on fixed checkpoints, and do not estimate training-seed variability.

[study_inputs.py](study_inputs.py) selects evaluations from the declared manifests. Saved configurations define checkpoints, beam budgets and inference settings. Analysis records these settings alongside aligned spectrum identities and modified reference peptides. Configure training comparisons with ten beams per available decoder; direction-comparison budgets appear in headings and metadata. No-beam inference uses constrained greedy decoding in both directions.

A study may add a `peaks_200` model with `prediction_variant: baseline` and explicit validation and test manifests. Configure the reference preprocessing to retain 800 peaks and the comparison to retain 200, keeping the other inference settings matched.

Beam sources declare the displayed widths and selected inference profiles. Their study supplies the bootstrap settings.

[forest.py](forest.py) owns measured recall layout and range validation.
Figure creation, typography and export use the shared
[`figure.py`](../../../alphanovo/utils/figures/figure.py) layer introduced in
[#287](https://github.com/MannLabs/alphanovo/pull/287). Shared presets use a
180 mm double-column width and 6 pt titles. The
[`panels.py`](../../../alphanovo/utils/figures/panels.py) helpers measure text and
check canvas overflow, artwork sizes and ink coverage before returning export
metadata. Ablation colours, marker areas, intervals and denominators remain
unchanged; PDF text stays editable.

CE denotes cross-entropy, pseudopeaks are precursor pseudopeaks, and data expansion
is training-data expansion.
