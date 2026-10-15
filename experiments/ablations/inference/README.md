# Inference ablations

Reuse the final training checkpoints. Each evaluation loads the exact supplied
file with its matching `training/` architecture, then selects decoders for
inference. This leaves the checkpoint weights and training setup intact.
Keep the selected file in a directory without other `last*.ckpt` files, which
the current runtime may select instead.

For the recorded isolation-window versus 50-ppm comparison, see the
[handoff](ISOLATION_WINDOW_HANDOFF.md): exact study checkpoint, source-data
locations, agreed offset/precision–recall analyses, and smoke-first commands.

| Study | Settings |
| --- | --- |
| `metadata` | Both decoders, ten beams each; isolation window vs 50 ppm. |
| `directions` | N-to-C only, C-to-N only, or pooled; ten beams total (10, 10, or 5+5). |
| `directions_20` | N-to-C only or C-to-N only, twenty beams each; compare with the existing 10+10 `holdouts` reference. |
| `beam_count` | Baseline checkpoint, both decoders; two or twenty beams per decoder for the beam-count curve. |
| `holdouts` | Every supplied training checkpoint on every supplied dataset; ten beams per available decoder. |
| `beam_search` | Baseline checkpoint, both decoders; ten beams each vs one constrained greedy candidate each. |

All profiles use constrained decoding, isotope errors `[0, 1]`, one returned
sequence, minimum peptide length six, up to 800 peaks, and minimum intensity
0.01. Existing confidence scores and precursor-mismatch penalties are retained.
Predictions, metrics, and resolved settings are saved per evaluation.

The no-beam profile sets `n_beams=1` in the existing constrained generation
path, retaining mass/length constraints and confidence scoring. Plan it with
`--study beam_search` and the baseline checkpoint.

## Plan

Run from the repository root. Set an exact, stable checkpoint file, then plan the
direction comparison on the four paper species holdouts:

```bash
export ALPHANOVO_BASELINE_CHECKPOINT=/absolute/path/to/final/baseline.ckpt
uv run --no-sync python -m experiments.ablations.inference.run plan \
  --inputs experiments/ablations/inference/species_panel.yaml \
  --study directions \
  --output-root logs/ablations/inference/directions
```

This creates twelve evaluation tasks and launches nothing. The manifest records
checkpoint and dataset file identities and freezes each resolved configuration.
Use a fresh output directory for each plan. Plan after checkpoints are ready;
if a checkpoint or dataset changes, make a new plan.

For the training-checkpoint panel, copy [inputs.example.yaml](inputs.example.yaml)
to an ignored local directory and fill in the exact checkpoint and dataset paths.
Use `--study holdouts`. Partial panels are allowed; the manifest records missing
models and regimes. Relative input paths resolve from the input YAML directory.
The ready-made species panel covers tryptic, nontryptic, and phospho datasets;
HLA and PTM paths remain explicit in the full template.

For `--study metadata`, supply identical annotated spectra for both profiles,
with `isolation_window_target_mz`, `isolation_window_lower_offset`, and
`isolation_window_upper_offset` in every input shard. The planner rejects missing
window fields. The standard species panel lacks them. The existing `win14` copy
has window fields but its bounds' provenance must be verified before use.

## Run

Inspect one command without executing it:

```bash
uv run --no-sync python -m experiments.ablations.inference.run run \
  --manifest logs/ablations/inference/directions/manifest.json --index 0
```

Start with one DAIS single-GPU pilot through Hydra's Submitit launcher to measure
memory and runtime. Run all commands from the repository root:

```bash
uv run --no-sync python -m experiments.ablations.launch -m \
  task=inference \
  task.manifest=/absolute/logs/ablations/inference/directions/manifest.json \
  task.index=0
```

The default `ablation_dais_h200_gpu1` launcher selects the site's H200 partition
and requests one GPU, four CPUs, 32 GB, and two hours, with one concurrent task
and no requeue. After sizing from that pilot, replace `task.index=0` with
`'task.index=range(1,12)'` to submit the remaining direction tasks as an array.
Set `hydra.launcher.array_parallelism=2` to allow two evaluations at once.
For another site, override `hydra.launcher.partition` and
`hydra.launcher.additional_parameters.gres` on the same single-GPU profile, as in
the [isolation-window handoff](ISOLATION_WINDOW_HANDOFF.md). Adjust memory, CPUs
and wall time with `hydra.launcher.*` overrides. Submitit submits with `sbatch` from the current
uv environment. Completed result directories are never overwritten.

For an inspection-only local sweep, add `hydra/launcher=local task.execute=false`.
The task still prints the exact command from the saved plan. Remove those two
overrides to submit the planned evaluations.

To queue evaluations behind running training jobs and smoke each inference
profile first, use the [deferred pilot](DEFERRED.md).
