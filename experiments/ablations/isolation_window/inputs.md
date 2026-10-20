# Isolation-window inputs

Use recorded acquisition windows and the same spectra, labels and checkpoint for
the ppm and window inference modes. Input preparation reads source files and
writes fresh derivatives or metadata tables under a supplied output directory.

For the labelled species cohort, `acquisition_metadata` provides `prepare`,
`acquisitions` and `finalize` commands. Preparation checks that adding the window
columns preserved every original HDF value, including spectral arrays and labels.
The acquisition pass reads the recorded Thermo precursor centre, width and
retention time; finalization joins these measurements to the original labels and
writes `offsets.csv`.

Join curated HDF spectra through project, raw name and `source_spec_idx`, rather
than a reindexed `spec_idx`. This cohort uses zero-based `source_spec_idx`, so the
Thermo scan number is that value plus one. Check retention time and precursor
metadata to establish the scan mapping. Multiple peptide labels for one
acquisition remain separate spectrum-label entries in their original order.

Run acquisition extraction through CPU SLURM allocations. Use the rawiso Pixi
environment for Thermo/.NET access and the native `uv run` entry points for
the Python preparation commands.
