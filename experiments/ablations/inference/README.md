# Inference ablations

Each study pairs explicitly selected checkpoints and datasets. Architecture comes
from the training variant; inference profiles select the comparison settings.
`inference.decoder_directions` accepts `n_to_c`, `c_to_n`, or `both` (the default).
The selected decoders must exist in the checkpoint. The number of returned
sequences cannot exceed the selected decoder count times the beams per decoder.
Other values, including `null` and lists, are invalid.

| Study | Comparison |
| --- | --- |
| `metadata` | Recorded isolation windows versus 50 ppm; ten beams per decoder. |
| `directions` | N-to-C, C-to-N or pooled; ten beams total. |
| `directions_20` | Each decoder alone with twenty beams, alongside the 10+10 reference. |
| `beam_count` | Two or twenty beams per decoder for the beam-count curve. |
| `holdouts` | Supplied training variants on supplied peptide regimes. |
| `beam_search` | Ten beams versus one constrained greedy candidate per decoder. |

Profiles retain scores, precursor-mismatch penalties and mass
constraints. The [metadata analysis](../isolation_window/README.md) defines the
paired precision, recall and coverage comparison.

Select exact checkpoint files and datasets in an input YAML. For example:

```yaml
checkpoints:
  baseline: /absolute/baseline.ckpt
datasets:
  - name: species
    regime: tryptic
    path: /absolute/species/arrow_split
    dataset_type: streaming
    is_preprocessed: false
```

`regime` identifies the peptide cohort (`tryptic`, `nontryptic`, `phospho`,
`hla` or `ptm`). Use `in_memory` for HDF inputs and `streaming` for Arrow inputs.
`is_preprocessed` states whether peak preprocessing has already been applied.
[species_panel.yaml](species_panel.yaml) supplies a recorded species panel.
Paths resolve relative to the input YAML.

Prepare configurations from the repository root with a fresh output directory:

```bash
study_root="$PWD/logs/ablations/inference/my-study"
uv run --no-sync python -m experiments.ablations.inference.evaluate_checkpoints plan \
  --inputs /absolute/inputs.yaml --study metadata \
  --output-root "$study_root"
```

Repeat `--study` to include multiple comparisons. Each evaluation has its own
directory at `<study>/<training variant>/<inference profile>/<dataset>/`.
Planning validates input formats and window columns, then writes `config.yaml`
in each directory. `manifest.json` is a small analysis index containing the
selected checkpoints, datasets and evaluation directories.

Submit the saved configurations through Hydra/Submitit, one SLURM task per
evaluation. This Bash example selects every prepared configuration:

```bash
configs=("$study_root"/*/*/*/*/config.yaml)
printf -v config_sweep '%s,' "${configs[@]}"
uv run --no-sync python -m experiments.ablations.launch --multirun \
  task=inference "+task.config_path=${config_sweep%,}" \
  "hydra.sweep.dir=$study_root/launcher"
```

The executor calls inference through `uv run` and propagates failures directly.
It writes `runner.log` beside the config; predictions and metrics use the config's
`inference.output_path`. Analysis reads the selected configs and predictions,
trusting the checkpoint and input paths. To run one config inside an existing allocation:

```bash
uv run --no-sync python -m experiments.ablations.inference.evaluate_checkpoints run \
  --config "$study_root/metadata/baseline/metadata_window/species/config.yaml"
```

Validation, planning and execution live in [validation.py](validation.py),
[planning.py](planning.py) and [executors.py](executors.py), respectively.

For a one-batch smoke before the full launch, use the same checkpoint, training
variant, inference profile and dataset settings as the planned evaluation. This
example matches `baseline`/`holdouts` on an unprocessed Arrow split:

```bash
smoke_root="$PWD/logs/ablations/inference/my-study-smoke"
uv run --no-sync python -m scripts.inference --multirun \
  +ablations/training=baseline +ablations/inference=holdouts \
  hydra/launcher=slurm_dais_gpu1 \
  inference.model.checkpoint=/absolute/baseline.ckpt \
  inference.peak_path=/absolute/tryptic/arrow_split \
  data.dataset_type=streaming loaders.is_preprocessed=false \
  debug.enable=true debug.limit_predict_batches=1 loaders.val_batch_size=8 \
  "inference.output_path=$smoke_root/results" "logs.path=$smoke_root" \
  "hydra.sweep.dir=$smoke_root/launcher"
```

Use a fresh smoke directory and check for predictions and finite metrics.
The submission commands use the single-GPU DAIS launcher. Select another existing
`hydra/launcher` configuration when running on a different site.
