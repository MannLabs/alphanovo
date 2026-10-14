# Acquisition and input audits

All input files are opened read-only. Audit outputs belong in a fresh directory
under `logs/ablations/isolation_window/`; existing acquisition, inference and
application outputs remain untouched.

## Published five-species cohort

`audit.py prepare ORIGINAL_CELL WINDOW_CELL STAGED_RAW_ROOT OUTPUT` checks the
published original HDF hashes, every original HDF dataset and attribute, row
order, labels and spectral arrays. The only permitted additions are the three
isolation-window columns. It independently recomputes label masses and exports
signed observed-minus-centre and theoretical-minus-centre offsets without
isotope correction.

`audit.py acquisitions OUTPUT RAWISO_PYTHON --workers 8` reads each original
Thermo acquisition through the existing pixi `rawiso` environment. Its source
hash must match the historical staged copy. The extractor reads recorded scan
events directly: `GetReaction(0).PrecursorMass` and `GetIsolationWidth(0)`.
The original producer's midpoint arithmetic is retained when comparing stored
windows.

Preparation writes `source_offsets.csv`; finalization writes a separate
`offsets.csv`. Every stage rejects its own existing outputs before writing.

`audit.py finalize OUTPUT` requires full acquisition coverage and exact
retention-time and window agreement. The acquisition join uses dataset,
project, normalized raw name and `source_spec_idx`; raw-name normalization
removes `+` and case-folds, rejecting collisions. The raw lookup is unique.
Multiple labels attached to one acquisition remain separate, ordered HDF rows
and use the same independently extracted metadata.

`audit_supplement.py AUDIT_JSON OUTPUT_JSON` checks the observed spectral arrays
of those repeated acquisitions, verifies input modification times remain
unchanged and binds retained producer snapshots. The completed primary audit
is not rewritten.

The HDF comparison establishes identity with the published Hyde cohort. It does
not authenticate an unavailable DAIS Arrow mirror; that limitation is recorded
in the audit.

`direct_monoisotopic.py --acquisition-audit AUDIT_JSON --raw-python RAWISO_PYTHON
--output FRESH_OUTPUT --workers 8` independently reads the original raw trailer
field `Monoisotopic M/Z:`. Run it through a CPU SLURM allocation. Each original
raw must still match its completed acquisition receipt. The direct values join
back to every original HDF row, preserving order and repeated acquisitions.

The legacy `GetMS2MonoMzAndChargeFromScanNum` helper can substitute the scan
precursor mass for an undefined monoisotopic value. This direct audit preserves
the original trailer text and reports absent, empty, malformed, nonfinite and
nonpositive values explicitly as undefined (`NaN`), without substitution. Its
CSV distinguishes `raw_monoisotopic_mz` from `legacy_helper_monoisotopic_mz` and
includes `raw_monoisotopic_mz_valid`, status and fallback flags. A raw-mass plot
must report both the valid-value denominator and the full source-row count.

The model-input precursor and direct monoisotopic precursor are separate
quantities. Signed offsets subtract the audited isolation-window target m/z
without isotope correction or clipping; their units are Th. The model-input
values and predicted peptide charge remain unchanged by this metadata audit.

## Application inputs

`mzml_windows.read_mzml_metadata(path, scan_ids)` streams mzML metadata and hashes
the complete source in one pass. It does not decode peak arrays. The result
maps native acquisition scan numbers to recorded retention time, its source
unit, selected-ion m/z, charge and all three isolation-window fields. Requested
scans must be unique, covered and complete. Retention times retain source units.

Index conventions belong to each producer. The five-species HDF uses zero-based
`source_spec_idx`, so its Thermo scan number is that value plus one. Inputs made
by `MzMLParser` instead retain native scan numbers in both `scan_id` and
`spec_idx`. Verify retention times before applying either convention.

Run `audit_metaproteomics.py INPUT_ROOT SOURCE_ROOT HISTORICAL_LOGS OUTPUT
--workers 8` through a CPU SLURM allocation. It reads the historical run list,
binds the recorded inference logs, validates every stored window and precursor
field against its mzML acquisition, and writes per-run receipts, offsets in
Parquet and an `INPUTS.yaml` dataset list. Existing HDFs already contain windows,
so the two new modes can read those same files without making derivatives.
Their `precursor_mz` is the observed selected-ion mass, and empty sequence labels
provide no ground-truth correctness or theoretical-offset measurement.

`audit_raw_links.py --raw-root RAW_ROOT --mzml-root MZML_ROOT --output OUTPUT_JSON
--workers 8` independently links mzML acquisitions to original raw bytes. It
reads a bounded XML header, requires exact filename coverage, and compares each
recorded SHA-1 with the complete raw under the supplied local root. Source-file
locations may name a directory or full file, including a historical Windows
path; their original location and name remain in the receipt. The receipt
also records SHA-256, source sizes and unchanged modification times. Run the
full raw hashing through a CPU SLURM allocation. Match these header records to
the full mzML receipts before claiming a raw-to-HDF acquisition chain.

The new application comparison uses the agreed branch settings for both modes:
`varlen=true`, minimum relative intensity `0.01`, up to `800` peaks and ten beams.
Historical configuration differences are retained as context; historical
predictions are not one side of the new paired comparison.
