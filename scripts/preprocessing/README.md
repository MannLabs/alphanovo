MASSIVE preparation reuses `convert_hdf_arrow.hdf_to_arrow`, the sequence holdout
matcher from `filter_annotate_split`, and the shared Arrow split writer. The
glue adds globally unique spectrum IDs, retention-time normalization, and genuine
MetaPTCM fragment annotations for the current training baseline.
Each HDF is copied once into the private scratch directory; hashing and HDF
conversion then use that copy while receipts retain the original source identity.
Use the node's NVMe-backed `/scratch` rather than its smaller `/tmp`.

Export an exclusion manifest from the exact evaluation Arrow inputs. It must
contain `normalization: bare_uppercase_L_to_I`, a sorted `sequences` union, and
`sources` with input paths, roles, row counts and file fingerprints. Peptide
identity ignores modifications and treats I/L as equivalent. Evaluation inputs
remain fixed; overlapping MASSIVE rows are retained in `excluded/`.
Other rows that cannot fit the current vocabulary, encoded length or charge
range are retained in `unsupported/`, with `training_rejection_reason` and
per-source reason counts. Preparation preserves the model vocabulary and all
source rows; the model limits default to the current baseline's length and charge.

Run from the repository root, in a CPU allocation:

```bash
uv run python scripts/preprocessing/prepare_massive.py \
  --input-dir /path/to/massive/training \
  --exclusion-manifest /path/to/evaluation_manifest.json \
  --output-root /path/to/fresh/output \
  --scratch-root /path/to/node-local/scratch \
  --workers "$SLURM_CPUS_PER_TASK"

uv run python scripts/preprocessing/verify_training_arrow.py \
  --dataset-root /path/to/fresh/output \
  --exclusion-manifest /path/to/evaluation_manifest.json \
  --scratch-root /path/to/node-local/scratch \
  --workers "$SLURM_CPUS_PER_TASK"
```

Use a bounded `--max-source-files` pilot first. Full submissions must depend on
successful pilot verification. Large conversions can supply disjoint
`--source-manifest` files containing `{source_id, path}` records; source IDs must
be unique across all groups. Finalize combined group shards with the existing
`finalize_dataset` helper, then verify the complete dataset.
For wide worker pools, stage the uv-managed Python runtime, environment and
frozen producer code on NVMe too. This avoids hundreds of workers importing
the same files from GPFS. Keep BLAS, OpenMP and Numba threads at one per worker,
and match worker count to the CPUs actually exposed by SLURM.
Set `TQDM_DISABLE=1` for grouped conversions. Keep verbose stderr on NVMe and
copy it back when the job ends; many workers writing progress bars through one
GPFS file descriptor can serialize the entire pool.
The verifier stages Arrow shards with buffered reads and writes; large GPFS
`sendfile` calls can block a wide worker pool while copying to NVMe.

Training peaks are annotated at 20 ppm using MetaPTCM's ion series and charges
up to two, capped by precursor charge. The excluded split preserves peaks but
has unannotated labels and must not be used for training. The unsupported split
also has unannotated labels. `rt_norm` uses the
available source HDF's maximum RT before exclusions; full acquisition RT is not
available. Keep retention-time conditioning disabled for this derivative.
Legacy residue-specific terminal sites are migrated onto the terminal residue
for the current tokenizer; `source_mod_sites` preserves their original spelling.

The verifier checks all training rows and zero evaluation overlap, then exercises
the actual baseline loader, annotation-aware augmentation, collation and exact
loader restart. It writes `verification.json` only on success. It does not run
a GPU training step.

To use the verified derivative on either machine:

```bash
export ALPHANOVO_MASSIVE_DATA_ROOT=/path/to/verified/output
export ALPHANOVO_METAPTCM_EVAL_ROOT=/path/to/validation_deleaked_by_species
uv run python scripts/train.py +ablations/training=baseline \
  data=massive_metaptcm_deleaked_hf \
  data.version=massive_metaptcm_deleaked \
  data.training_data_path="$ALPHANOVO_MASSIVE_DATA_ROOT/train" \
  data.validation_data_path="$ALPHANOVO_METAPTCM_EVAL_ROOT/Monodelphis_domestica" \
  data.context_path=null model.precursor_encoding.include_rt=false \
  'logs.wandb.tags=[alphanovo,ablations,massive,metaptcm_deleaked]' \
  ablation.name=massive_baseline training.resume_from_checkpoint=none
```

The first launch uses its own checkpoint directory and logger IDs. To resume that
MASSIVE run, keep `ablation.name=massive_baseline` and set
`training.resume_from_checkpoint=auto`.

The remaining four species in that evaluation root are the current test cohorts;
`Monodelphis_domestica` is the validation cohort. Preparation does not change the
existing validation/test overlap.
