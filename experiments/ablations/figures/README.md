# Ablation figures

Compare peptide recall across model variants, inference settings and beam budgets.
Recall is the percentage of all evaluated spectra sequenced correctly, with the
recorded `score >= 0` gate. Validation and test species are shown separately.

Run from the repository root after completing [inference](../inference/README.md).
The study selects evaluation manifests, cohorts and bootstrap settings; the beam
specification selects beam widths and inference profiles.

```bash
uv run --no-sync python -m experiments.ablations.figures.plot recall \
  --study logs/ablations/study.json --output-root logs/ablations/recall
uv run --no-sync python -m experiments.ablations.figures.plot beam \
  --spec logs/ablations/beams.json --output-root logs/ablations/beams
```

Both commands calculate statistics and save PDF and PNG panels under `figures/`,
alongside measured geometry in `layout.json`. Use a fresh output directory.
To redraw saved estimates and intervals without recalculating statistics:

```bash
uv run --no-sync python -m experiments.ablations.figures.plot render \
  --analysis logs/ablations/recall/statistics/analysis.json \
  --output-root logs/ablations/figures
```

Recall axes scale automatically. For fixed or broken axes, add `--plot-config`
with a YAML file whose `x_ranges` maps every displayed cohort to one range,
`[[minimum, maximum]]`, or two, `[[minimum, break_start], [break_end, maximum]]`,
in percent. Each estimate and confidence interval must fit within one range.

The paired 95% percentile confidence intervals resample unmodified,
I/L-normalized peptide-backbone clusters with replacement, retaining spectrum
weighting. They describe evaluation-sample uncertainty for fixed checkpoints;
training-seed variability is not estimated.
