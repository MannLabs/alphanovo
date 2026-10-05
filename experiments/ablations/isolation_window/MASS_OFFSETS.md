# Prediction and precursor offsets

This analysis consumes completed paired inference and acquisition audits. It
retains every source spectrum, including repeated peptides and negative native
scores. All offsets are signed and unshifted; there is no isotope correction.

Keep these quantities separate:

- Prediction minus recorded window centre, in Th, for each inference mode.
- Model-input precursor minus window centre, in Th. In the historical
  five-species HDFs the model input was derived from the isolation centre, so
  this is essentially zero by definition.
- Direct raw-file monoisotopic trailer m/z minus window centre, in Th. A missing
  trailer value remains undefined; never replace it with an isolation centre.
- Recorded lower and upper half-widths in ppm: `1e6 * half_width / centre`.
- Prediction error relative to each precursor definition:
  `1e6 * (predicted_mz - precursor_mz) / precursor_mz`.

The configured 50 ppm half-tolerance is a decoding setting. A measured prediction
error or a window's equivalent ppm width is a different quantity. Averages are
arithmetic means of per-spectrum values, not ratios of mean masses. Summary CSVs
include signed and absolute means, medians, full ranges and explicit populations.
Quantities with no valid values retain their source population, report
`n_values=0`, and leave all descriptive statistics undefined (`NaN`).
Predicted m/z comes from the verified production CSV; its charge and float32
calculation remain unchanged.

Use fresh paths beneath the worktree:

```bash
uv run --no-sync python -m experiments.ablations.isolation_window.mass_offsets \
  --pairing-audit /absolute/completed/analysis/pairing_audit.json \
  --direct-raw-audit /absolute/new/direct_trailer/audit.json \
  --output-root logs/ablations/isolation_window/new_mass_offsets
```

`per_spectrum_offsets.csv` retains all paired rows. `summary.csv` reports pooled
and per-species statistics. `audit.json` binds source digests and formulas.
The separate mass-offset renderer consumes this CSV and writes editable panels
to a fresh figure directory. Submit both analysis and rendering through `sbatch`
on the CPU partition with explicit resources; they do not require a GPU.
