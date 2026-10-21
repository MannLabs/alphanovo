# Ablation figures

`plot.py` produces the canonical PDF and PNG figures:

- **Absolute recall:** percentage of evaluated spectra sequenced correctly, including baseline uncertainty.
- **Beam curves:** absolute recall across the declared beam budgets.

Columns show validation and individual test species, grouped by digestion regime. Intervals resample paired, unmodified I/L-normalized peptide backbones, retain spectrum weighting, and describe evaluation-sample uncertainty conditional on fixed checkpoints.

```bash
uv run --no-sync python -m experiments.ablations.figures.plot --help
uv run --no-sync python -m experiments.ablations.figures.plot absolute \
  --study logs/ablations/study.json --output-root logs/ablations/absolute
uv run --no-sync python -m experiments.ablations.figures.plot render \
  --analysis logs/ablations/analysis.json --output-root logs/ablations/figures
```

`absolute` and `beam` prepare statistics before plotting; `render` reuses existing statistics. Each output contains one figure, its caption or layout metadata, and any newly computed statistics. Only complete comparisons are plotted.

[inference_results.py](inference_results.py) loads each selected evaluation's `config.yaml` and reads predictions from its `inference.output_path`. Selected checkpoints and source inputs are trusted. Comparisons pair peptide correctness by spectrum and retain source reference alignment, matched inference settings and measured spectrum denominators. [absolute.py](absolute.py) computes absolute recall and backbone-bootstrap confidence intervals from the selections declared in [study_inputs.py](study_inputs.py).

[forest.py](forest.py) renders the absolute-recall forest plot through [plot.py](plot.py). `beam_curve.py` handles beam-budget comparisons, and `intervals.py` contains shared panel helpers. Cluster resampling lives in `alphanovo.utils.bootstrap`.

A study may add a `peaks_200` model with `prediction_variant: baseline` and explicit validation and test manifests for the final 200-peak checkpoint. This comparison requires the reference preprocessing to retain 800 peaks and the new model to retain 200; every other measurement setting, spectrum identity and reference peptide must agree. The existing beam decoding, confidence gate and paired bootstrap remain the same.
