# Precursor matching

AlphaNovo compares each predicted peptide mass with the observed precursor during
constrained decoding and when applying beam confidence penalties. The
`inference.precursor_match_mode` setting selects the bounds used for that comparison.

## Choosing a mode

| Mode | Matching bounds | Requirements | Expected trade-off |
| --- | --- | --- | --- |
| `window` | The per-spectrum isolation window stored in the HDF | A per-spectrum window at inference (enforced there, not at conversion; see below) | Higher recall, lower precision |
| `ppm` | `inference.precursor_mass_tol` around the reported precursor m/z | No isolation-window metadata | Higher precision, lower recall |

Use `window` to maximize recall and discovery when complete isolation-window
metadata is available. Use `ppm` when per-call precision matters more or the input
does not contain isolation windows.

For example, a commonly used isolation window of about ±0.7 Th is considerably
wider than a tolerance of ±50 ppm, which is approximately ±0.035 Th at m/z 700.
A predicted beam whose mass falls outside the selected bounds receives a confidence
penalty of 1.0.

Configure the mode in the inference config:

```yaml
inference:
  precursor_match_mode: window
  precursor_mass_tol: 50
  isotope_error_range: [0, 1]
```

`precursor_mass_tol` is used only in `ppm` mode. `isotope_error_range` specifies
the isotope errors considered with either type of matching bound.

## Missing or invalid isolation windows

The isolation window is only required at inference in `window` mode, and it is
enforced at a single point: the scoring chokepoint (collate, decoding, metrics, and
external evaluation, all via `validate_isolation_window_tensor`).

Everything upstream is deliberately lenient and never aborts on a window problem:

- The mzML and MGF converters record `NaN` for all three isolation-window columns
  when a spectrum has no usable window, has incomplete or nonnumeric metadata, or
  carries a non-finite or negative-offset value. The spectrum is still written; mzML
  logs per-spectrum warnings, while MGF emits the per-file summary described below.
- The HDF/Arrow preprocessing steps (`convert_hdf_arrow`, `preprocess_training_data`,
  `merge_speclibs`, `filter_validation_hdf`, `reshard`, `cap_psm_per_group`,
  `split_materialized_hf_dataset`) coerce the columns to `float64`, warn about missing
  or invalid rows, and pass them through unchanged. A partial column schema (some but
  not all three columns) is warned about and treated as absent.

The problem surfaces only when the data is actually used:

- In `ppm` mode the isolation-window columns are ignored, so data with missing or
  invalid windows converts and runs without error.
- In `window` mode a `NaN` row raises `IsolationWindowMissing` and an infinite or
  negative-offset row raises `IsolationWindowInvalid` at collate time; a source whose
  window columns are entirely absent (or only partially present) raises
  `IsolationWindowMissing` when the dataset is loaded. Use `ppm` mode, or regenerate
  the source with complete windows, to resolve it.

### MGF metadata

The MGF converter always writes the three canonical HDF isolation-window columns. It
recognizes either:

- `ISOLATION_WINDOW_TARGET_MZ`, `ISOLATION_WINDOW_LOWER_OFFSET`, and
  `ISOLATION_WINDOW_UPPER_OFFSET`; or
- `ISOLATION_WINDOW_TARGET_MZ` and `ISOLATION_WIDTH`.

`ISOLATION_WIDTH` is the total width, so the converter writes half of it as each
offset. The target must be explicit: `PEPMASS` is not substituted for a missing
`ISOLATION_WINDOW_TARGET_MZ`. A complete explicit offset pair takes precedence over
`ISOLATION_WIDTH`; a partial pair is treated as incomplete rather than falling back
to width.

Missing, partial, nonnumeric, nonfinite, or negative-offset MGF metadata becomes
`NaN` in all three HDF columns. Conversion continues and emits at most one summary
warning per file. If AlphaNovo inference uses an affected spectrum, select
`inference.precursor_match_mode=ppm`; AlphaNovo window mode rejects that row. This
restriction does not define how other HDF consumers may process the file.

## Isolation-window comparison

The comparison rationale, source tables, figures and manuscript text live in
the `alphanovo_paper` repository. Its `supplementary_data/isolation_window/`
directory records the native operating points, paired differences and precursor
metadata behind the supplementary comparison.
The [isolation-window generators](../experiments/ablations/isolation_window/README.md)
provide analysis, histogram and table regeneration commands.
