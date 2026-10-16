# Isolation-window comparison

Compare recorded isolation windows with a 50-ppm precursor rule using the same
checkpoint and spectra. Both profiles retain native confidence scores and the
precursor-mismatch penalty. Inputs need recorded window bounds and their
acquisition provenance.

For labelled spectra, [run.py](run.py) reports precision, recall and coverage at
native score thresholds, including all emissions and scores at least zero.
Precision is correct peptides per retained prediction; recall is correct peptides
per input spectrum; coverage is retained predictions per input spectrum. Paired
backbone bootstrap intervals describe sampling uncertainty for the selected
checkpoint.

```bash
uv run --no-sync python -m experiments.ablations.isolation_window.run \
  --manifest /absolute/inference/full/manifest.json \
  --output logs/ablations/isolation_window/analysis \
  --acquisition-audit /absolute/acquisition_audit.json
```

For unlabelled applications, [applications.py](applications.py) plans paired
inference and [paired_emissions.py](paired_emissions.py) reports coverage,
precursor agreement and prediction changes. Token-exact and mass-matched
agreement are separate measures; neither establishes peptide correctness.
[plasma_inputs.py](plasma_inputs.py) prepares window annotations from acquisitions.
