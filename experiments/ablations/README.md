# Ablation studies

Executable Hydra studies matched to W&B run
[410748](https://forge.coreweave.com/wandb/BorgwardtLab/alphapeptseq/runs/410748).
The scientific reference is [base.yaml](base.yaml); each named study is a flat
`+ablations=<name>` override. Full training remains pending launch approval.
Smoke jobs exercise training, inference, checkpoint saving, and restart.

## Verified smoke: 2026-09-30

All 29 studies passed on four B200 GPUs with packed FlashAttention: fresh
training from step 0 to 2, a new-process restart at step 2, and continuation to
step 4. Model, optimizer, and scheduler hashes matched the restored checkpoint,
and both sessions emitted finite Monodelphis decoded-validation metrics.
The longer baseline passed across separate allocations: 0 → 364 → 733 updates.
These checks cover 60 validation-bearing sessions, not a scientific performance
evaluation; smoke validation is limited to two batches per validation pass.

The CPU suite passed 1537 tests (52 hardware-dependent skips), and three focused
CUDA/NCCL/FlashAttention tests passed. Ruff, formatting, targeted type checks,
and diff checks are clean. Local reports and retained checkpoints are under
`logs/ablations/smoke/session-20260930/full-matrix/`; `jobs.json` records the
original jobs and the quota-safe replacement array. Full training is unlaunched.

## Reference

| Setting | Value |
| --- | --- |
| Training split | `/dais/fs/scratch/mleb/alphanovo/metaptcm/v0.8.3_ptmsplit/train_peptdeep_bootstrap_5` |
| Fixed validation | `/dais/fs/scratch/mleb/alphanovo/metaptcm/v0.8.3_holdout10/validation_deleaked_by_species/Monodelphis_domestica` |
| Fixed context | `/dais/fs/scratch/mleb/alphanovo/metaptcm/v0.8.3_holdout10/tto/context.json`; conditioning disabled |
| Architecture | Width 512, 8 heads, FFN 2048, 9 encoder layers and 9 layers per decoder, SwiGLU |
| Decoders | Joint N-to-C and C-to-N; reporting direction C-to-N |
| Mass geometry | Partial RoPE 0.5, multislope cross-attention, both precursor pseudopeaks |
| Auxiliary losses | Fragment annotation 0.2, composition 0.2; contrastive disabled |
| Augmentation | Recorded annotation-aware curves, target retention 0.9; token dropout 0.2 |
| Peak budget | 800 |
| Optimizer | Muon LR 0.001; AdamW component LR 0.0003 |
| Batch and topology | 512 per process × 8 GPUs × accumulation 2 = 8192 |
| Schedule | 58144 updates, epoch cap 9, warmup 1000, cosine, bf16-mixed |
| Seed | 3407 |

The explicit validation and context paths stay fixed when the training split
changes. All dataset variants use the same PTM-split parent. The observed-only
`train` split uses an epoch cap of 10 to retain the update budget;
`train_baseline_bootstrap_5` selects the observed-noise intermediate.

The reference run used uncommitted joint-decoder changes without an uploaded
source patch. This reproduces its recorded configuration, not an exact historical
code snapshot.

## Studies

| Component | Config names |
| --- | --- |
| Reference | `baseline` |
| RoPE | `rope_off`, `rope_full`, `rope_quarter` |
| Pseudopeaks | `pseudo_none`, `pseudo_z1_only`, `pseudo_z2_only` |
| Objective families | `loss_ce_only`, `loss_no_fragment`, `loss_no_composition` |
| Fragment terms | `loss_no_ion_ce`, `loss_no_charge_ce`, `loss_no_open_set`, `loss_no_retrieval`, `loss_no_retrieval_prior` |
| Single decoder | `direction_n_to_c_train`, `direction_c_to_n_train` |
| Training corpus | `bootstrap_none`, `bootstrap_observed_noise` |
| Interactions | `rope_off_pseudo_none`, `rope_off_no_retrieval`, `pseudo_none_no_retrieval`, `direction_n_to_c_no_bootstrap`, `direction_c_to_n_no_bootstrap` |
| Spectrum and token controls | `augmentation_none`, `augmentation_uniform`, `token_dropout_none`, `peaks_150`, `geometry_parity_z1` |

`rope_off` sets `model.partial_rotary_factor=0`: encoder attention, decoder
self/cross attention, and fragment retrieval use content attention. Peak, token,
position, and ordinary precursor embeddings remain. Positive factors rotate the
specified fraction of each head. The contrastive peptide encoder has its own RoPE;
contrastive learning is disabled throughout this matrix.

Pseudopeak variants remove only the synthetic encoder anchors. The parity study
keeps the z=1 anchor and removes z=2; compare it with `pseudo_z1_only` to hold
anchors fixed while changing geometry.

Removing one of the four equal fragment terms sets the outer fragment weight to
0.15, preserving the surviving coefficients at 0.05. Removing the retrieval prior
keeps the four-term weight at 0.2. Ion and charge heads can still receive gradients
through retrieval priors when their direct CE term is removed. Fragment labels
remain available to annotation-aware augmentation when the fragment objective is
disabled.

`model.decoder_directions` controls decoder construction, training, validation,
and inference. Single-direction studies decode only their configured direction
and publish that prediction as the main output. Joint studies expose both
directional metrics and fuse predictions by confidence. `model.decode_direction`
selects the reported directional CE and must name an active decoder. Compare
single-direction models with both the matching joint direction and fusion, and
report their changed parameter count.

`augmentation_uniform` clears the empirical curves, selects masking probability
0.1, and retains the intensity, fragment-m/z, and precursor-m/z noise transforms.

The paired removals test interactions: RoPE and pseudopeaks may supply overlapping
mass cues; retrieval may depend on either cue; and synthetic expansion may help
single-direction models differently from the joint model. These targeted pairs
distinguish redundancy from complementarity without an exhaustive factorial sweep.
The observed-noise intermediate separates noise-based expansion from PeptDeep
replacement, rather than comparing only the final corpus with observed-only data.

## Smoke and restart

Run from this worktree root after `uv sync --frozen --extra dev`. Packed GPU
attention additionally requires FlashAttention built against the installed Torch.
The H200-only DAIS build helper uses a CPU-only allocation and populates uv's wheel cache:

```bash
sbatch --partition=small --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=192G --time=01:00:00 experiments/ablations/build_flash.sh
```

Wait for that build to succeed, then install the cached wheel with
`uv sync --frozen --extra dev --extra flash --no-build-isolation` before submitting
smoke jobs. The GPU wrappers use `--no-sync`, so no dependencies build during a
GPU allocation. The submitter checks required imports first.
A pre-existing environment can be selected with
`ABLATION_ENVIRONMENT`; the default is the worktree's `.venv`.

For B200 nodes, [build_flash_multi.sh](build_flash_multi.sh) builds both SM90
and SM100 kernels against the worktree's installed Torch. Set `FLASH_SOURCE_DIR`
to an extracted FlashAttention 2.8.3 source tree and `ABLATION_OUTPUT_DIR` to an
ignored wheel directory, then submit it on `small` with 16 CPUs, 192G memory,
and a one-hour limit. Install its resulting wheel with
`uv pip install --python .venv/bin/python --no-deps --reinstall-package flash-attn <wheel>`.
Do not replace an environment while jobs are using it.

Layer a smoke profile after the study config:

```bash
uv run python scripts/train.py +ablations=baseline +ablations/smoke=quick --cfg job --resolve
```

[quick.yaml](smoke/quick.yaml) uses the full study architecture and dataset paths,
batch 8 per GPU, four GPUs on one node, accumulation 1, a shuffle buffer of 1024,
and two workers per process.
Its schedule lasts four updates; each invocation stops after two updates.
Validation uses two batches. A four-batch training limit and fractional interval
0.5 resolve validation every two training batches. Checkpoints are saved every
update.

[resume_short.yaml](smoke/resume_short.yaml) runs two approximately three-minute
training sessions in separate allocations with batch 16 per GPU, four GPUs,
a shuffle buffer of 4096, and two workers per process. It preserves
the full 58144-update schedule and warmup, saves periodically every 50 updates,
and limits validation to two batches with full greedy directional/fused inference.
Its validation interval is a fraction of the streaming epoch. Startup, validation,
and checkpoint writes add overhead beyond the three-minute training limit.
Every GPU smoke allocation requests four whole B200 GPU cards on `gpudev`, with a
15-minute SLURM limit. The runner launches four ranks using `srun --ntasks=4`.

Run these commands inside an appropriate SLURM allocation:

```bash
uv run python experiments/ablations/run.py smoke --variant baseline --profile quick --output-root ./logs/ablations/smoke/quick
uv run python experiments/ablations/run.py smoke-matrix --index 0 --output-root ./logs/ablations/smoke/quick
uv run python experiments/ablations/run.py resume-session --session-index 0 --output-root ./logs/ablations/smoke/resume_short
uv run python experiments/ablations/run.py resume-session --session-index 1 --output-root ./logs/ablations/smoke/resume_short
```

The quick runner trains twice; the longer restart check executes one session per
allocation. Session 1 requires the checkpoint produced by session 0. The runner
verifies restoration and writes `smoke-report.json`. The matrix manifest covers
every named study. Pass additional Hydra settings with repeated
`--override KEY=VALUE` options. Submit the smoke array and restart sessions
through `sbatch` using the helper:

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --no-sync python experiments/ablations/run.py submit-smoke --output-root ./logs/ablations/smoke --environment .venv
```

Pass `--gres gpu:h200:4` when using an H200-only FlashAttention build.
Disabling bytecode writes avoids consuming the DAIS home file-count quota across
worker processes; it does not alter the experiment or checkpoint contents.

Development smoke runs use four GPUs to fit the DAIS `debug` QoS group limit.
The full scientific reference retains its eight-GPU configuration.

Both launchers use `--gpu-bind=none --gres-flags=allow-task-sharing` and
`CUDA_DEVICE_ORDER=PCI_BUS_ID`. Lightning selects an allocated GPU by local rank,
so every process must see all configured GPUs on its node. The preflight checks
that visibility on every rank before training; it does not reduce `compute.devices`
to fit a restricted mask. Production performs the same check with eight GPUs.

The two restart jobs use `afterok` dependencies; the matrix follows the completed
restart check. The array runs with concurrency `%1`, keeping total simultaneous
usage at four GPUs. Each array task runs one of the 29 study configurations.
Only smoke jobs are submitted. Full training still requires a separate launch
instruction.

Smoke profiles disable W&B, Comet, TensorBoard, and expensive logging callbacks;
CSV metrics remain enabled. Their output prefixes are configurable. They retain
the full materialized training splits and the same Monodelphis selection.

## Full training and resumption

Preview the resolved scientific config before any approved full launch:

```bash
uv run python scripts/train.py +ablations=baseline --cfg job --resolve
```

The corresponding approved training command is:

```bash
uv run python scripts/train.py +ablations=baseline
```

The baseline-only production wrapper is:

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --no-sync python -m experiments.ablations.baseline submit
```

It requests eight B200 GPUs on DAIS `gpu` (`g0008`), preserving the hero's
58,144-step schedule rather than compressing it into an overnight budget.
Each allocation checkpoints cleanly after 22 hours within an explicit 24-hour
wall limit and requeues its own job until the full schedule completes. Scheduler
USR1/USR2 requests synchronize a stop at a completed optimizer step.
Failed sessions do not automatically requeue. The ablation sweep remains held.

The wrapper archives the resolved config, source digest, hero config and raw
history under a fresh `logs/ablations/reference/` directory. W&B keeps one run ID
across allocations. Compare curves against `BorgwardtLab/alphapeptseq/410748`
using `trainer/global_step`, not W&B's internal history index. `train/ce_loss`
is the mean directional CE; `train/train_teacher_forcing_loss` includes auxiliary
losses. The hero's CE was approximately 1.041 at step 999 and 0.715 at step 1999;
these are reference landmarks, not pass/fail tolerances. Its executed uncommitted
source patch is unavailable, so config reproduction is not a claim of identical
historical source or initialization.

The scientific reference uses eight GPUs
on one node; its accumulation and per-process batch size give an effective batch
of 8192. The four-GPU development profiles are execution checks rather than
scientific training runs.

Logs and checkpoints default to
`./logs/ablations/<name>/seed_<seed>/`. W&B IDs also include the study and seed.
`training.resume_from_checkpoint=auto` discovers the retained checkpoint;
`none` requests a fresh run. Keep a fresh run in a fresh output prefix.
For an independent repeat with the same seed, also choose a new `logs.wandb.id`.
The session limits control an invocation without replacing the scientific
`training.max_steps` schedule.

Keep model weights, optimizer, scheduler, and loader state together across
restarts. The checkpointable Arrow shuffle now saves compact ordered row
references, source cursor, RNG/index queue and final-drain position. Worker RNG,
loader generators and prefetched batches are restored too. Uninterrupted order
matches Hugging Face datasets 4.8.3; continuation tests compare sample order,
augmented inputs, model, optimizer and LR bitwise across interruptions and epoch
boundaries. This requires immutable source data and unchanged rank/worker counts.
Changing those fails loudly. Partial-accumulation best-model checkpoints remain
valid inference artifacts but are excluded from training resumption; recovery
uses the latest completed optimizer-boundary save and may redo subsequent steps.

The September 30 all-variant smoke reports predate exact-shuffle restoration;
they prove model/optimizer/scheduler restoration and decoded validation, not
bitwise sample continuation. The new exactness tests cover that stronger contract.
New caches go under `/dais/fs/scratch/$USER/ablations-cache`, not home;
`ABLATION_CACHE_ROOT` can select another cache root outside home.

## Stonks logging

[Stonks](https://github.com/pjhartout/stonks) is disabled in the ordinary defaults
(`logs.stonks.enable=false`) and enabled for every ablation, including smoke
profiles. It runs alongside the existing loggers. The SDK's Lightning integration
is pinned to commit `c08dac6505d00db870841b7876df87a19c9131f0` in `uv.lock`;
installing this private dependency requires GitHub access.

Metrics and resolved hyperparameters are written by rank zero to
`${logs.path}/stonks`. A stable run ID shared with W&B resumes the same Stonks
run across allocations. Storage failures raise; logging does not silently fall
back to a different store. `logs.stonks.save_dir` can select a different durable
directory with working advisory locks and atomic renames. Keep only one active
writer per run, and retain the store when resuming on another node.
After a hard interruption, replayed optimizer steps can append duplicate metric
points; analysis should keep the newest timestamp for each `(metric, step)`.
