# Ablation figures

`plot.py` produces the canonical PDF and PNG figures:

- **Relative effects:** peptide-recall differences from each comparison's baseline. The MassiveKB comparison has a separate scale.
- **Absolute recall:** percentage of evaluated spectra sequenced correctly, including baseline uncertainty.
- **Beam curves:** absolute recall across the declared beam budgets.

Columns show validation and individual test species, grouped by digestion regime. Intervals resample paired, unmodified I/L-normalized peptide backbones, retain spectrum weighting, and describe evaluation-sample uncertainty conditional on fixed checkpoints.

```bash
uv run --no-sync python -m experiments.ablations.figures.plot --help
uv run --no-sync python -m experiments.ablations.figures.plot render \
  --analysis logs/ablations/analysis.json --output-root logs/ablations/figures
```

`refresh`, `absolute` and `beam` prepare statistics before plotting. Each output contains one figure, its caption or layout metadata, and any newly computed statistics. Only complete comparisons are plotted.

Analysis lives in `run.py`, `absolute.py` and `beam_curve.py`; `forest.py` and `intervals.py` contain reusable panel functions. Cluster resampling lives in `alphanovo.utils.bootstrap`.
