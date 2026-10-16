# Portable figure rerendering

The bundle contains reviewed source under `source/` and completed measurements under
`data/`. Rerendering verifies local CSV bytes against unchanged original receipts;
recorded cluster paths are provenance only and are never used as input fallbacks.
It does not run inference or bootstrap new intervals.

Use the reviewed environment with system-installed Arimo. From the bundled source:

```bash
uv run --no-sync python -m experiments.ablations.isolation_window.figures reproduce \
  --bundle-root /absolute/path/to/bundle \
  --output-root /absolute/path/to/fresh-figures
```

For an isolated launcher that explicitly selects bundled code:

```python
import runpy
import sys

bundle = "/absolute/path/to/bundle"
sys.path.insert(0, f"{bundle}/source")
sys.argv = [
    "figures",
    "reproduce",
    "--bundle-root", bundle,
    "--output-root", "/absolute/path/to/fresh-figures",
]
runpy.run_module("experiments.ablations.isolation_window.figures", run_name="__main__")
```

Run that launcher with the environment's Python and `-I`. Submit cluster rendering
with `sbatch` on the CPU partition. The output directory must not exist.

Required bundle paths:

- `data/labelled_analysis/`: `pairing_audit.json`, `curves.csv`,
  `operating_points.csv`, `differences.csv`, `paired_spectra.csv`.
- `data/mass_offsets/`: `audit.json`, `per_spectrum_offsets.csv`, and
  `figure_source.json`, copied unchanged from the original full mass figure
  directory's `source.json`.
- `data/direct_monoisotopic_audit/`: `audit.json`, `offsets.csv`.
- `audits/acquisition/`: `audit.json`, `offsets.csv`.

`--mass-offsets-csv` and `--direct-offsets-csv` explicitly select alternate local
CSV locations. Their hashes must still match the original receipts. Missing or
changed files fail before any figure is written.

Outputs include native PR panels, full-range mass panels, ±1 Th companions,
connected overview/zoom panels, supplied paired-effect intervals and correctness
transitions, and direct raw-mass availability. PDF text remains editable;
legends stay separate, and zooms reuse the new full-range mode legend. The final
`reproduction.json` records verified local inputs and figure directories.

Completed application figures are also rendered when `data/applications/` is
present. That directory must contain `application_emission_summary.csv`,
`application_prediction_changes.csv`, and `figure_source.json`. The latter maps
each CSV filename to its source `{ "path": "...", "sha256": "..." }` receipt,
captured from the completed tables during bundling. Missing application data is
reported explicitly as `not_in_bundle`; a present but incomplete directory fails.
The labelled-only bundle does not depend on application inference completion.
