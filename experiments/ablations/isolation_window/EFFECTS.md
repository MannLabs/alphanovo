# Paired effect figures

Render completed labelled analysis in a fresh directory:

```bash
uv run --no-sync python -m experiments.ablations.isolation_window.effect_plot \
  --analysis-root /absolute/completed/analysis \
  --output-root logs/ablations/isolation_window/new_effect_figures
```

Submit this command through CPU `sbatch`. The renderer verifies the input CSV
digests against `pairing_audit.json`. Recall and precision forests use the saved
window-minus-50-ppm differences and paired 95% backbone intervals at score ≥ 0
and all emitted predictions. It does not resample or fit new intervals.

Correctness panels count spectra correct only with the window mode (gains) and
correct only with 50 ppm (losses), using the same two operating points. Their
denominator is every original spectrum, including non-emissions; native negative
scores remain included in the all-emitted comparison. The signed gain-minus-loss
fraction must reproduce the saved recall difference. The companion CSV also
retains both-correct and neither-correct counts, so all rows remain auditable.

Every panel reports spectrum counts. Separate shared legends accompany editable
PDF/SVG and 300 dpi PNG files. Existing output directories are rejected.
