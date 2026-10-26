# Inference ablations

Each study pairs explicitly selected checkpoints and datasets. Architecture comes
from the training variant; inference profiles select the comparison settings.
`inference.decoder_directions` accepts `n_to_c`, `c_to_n`, or `both` (the default).
The selected decoders must exist in the checkpoint. The number of returned
sequences cannot exceed the selected decoder count times the beams per decoder.
Other values, including `null` and lists, are invalid.

Select the inference profile for the comparison:

- Metadata: `metadata_window` and `metadata_ppm`, with ten beams per decoder.
- Directions, ten beams total: `direction_n_to_c`, `direction_c_to_n` and `direction_pooled`.
- Directions, twenty beams total: `direction_n_to_c_20` and `direction_c_to_n_20`, with `holdouts` as the 10+10 reference.
- Beam counts: `joint_beams_2` and `joint_beams_20`, alongside the ten-beam `holdouts` reference.
- Training variants: `holdouts` with each selected training variant.
- Beam search: `holdouts` and `no_beam_search`, which uses one constrained greedy candidate per decoder.

Profiles retain scores, precursor-mismatch penalties and mass
constraints. The [metadata analysis](../isolation_window/README.md) defines the
paired precision, recall and coverage comparison.

Prepare each evaluation with an explicit checkpoint file, training variant,
inference profile and dataset. Use `in_memory` for HDF inputs and `streaming`
for Arrow inputs; `loaders.is_preprocessed` states whether peak preprocessing
has already been applied. [species_panel.yaml](species_panel.yaml) lists the
recorded test datasets.

From the repository root, compose a resolved config into a fresh evaluation
directory. `--cfg job --resolve` prints the config without running inference:

```bash
study_root="$PWD/logs/ablations/inference/my-study"
variant=baseline
profile=metadata_window
dataset=species
destination="$study_root/metadata/$variant/$profile/$dataset"
mkdir -p "$destination"
uv run --no-sync python -m scripts.inference --cfg job --resolve \
  "+ablations/training=$variant" "+ablations/inference=$profile" \
  inference.model.checkpoint=/absolute/baseline.ckpt \
  inference.peak_path=/absolute/species/arrow_split \
  data.dataset_type=streaming loaders.is_preprocessed=false \
  "inference.output_path=$destination/results" "logs.path=$destination" \
  > "$destination/config.yaml"
```

Repeat for the selected profiles, variants and datasets, keeping each evaluation
in its own `<study>/<training variant>/<inference profile>/<dataset>/` directory.
Use absolute checkpoint, input, log and output paths outside the source data.
Execution validates the dataset format and loader, requires recorded isolation
windows for window scoring, and rejects existing results or writes into source
directories.

The agent prepares `manifest.json` as a small analysis index. Dataset entries
describe the source population and list its files; jobs identify the training
variant, inference profile, dataset and directory containing `config.yaml`:

```json
{
  "datasets": [
    {
      "name": "species",
      "regime": "tryptic",
      "path": "/absolute/species/arrow_split",
      "dataset_type": "streaming",
      "is_preprocessed": false,
      "files": [
        "/absolute/species/arrow_split/data-00000-of-00001.arrow",
        "/absolute/species/dataset_info.json"
      ]
    }
  ],
  "jobs": [
    {
      "variant": "baseline",
      "profile": "metadata_window",
      "dataset": "species",
      "destination": "/absolute/my-study/metadata/baseline/metadata_window/species"
    }
  ]
}
```

Include every source shard (or HDF file); `dataset_inputs` in
[validation.py](validation.py) resolves these files and checks the loader.
`regime` identifies the cohort: `tryptic`, `nontryptic`, `phospho`, `hla` or `ptm`.
The index locates configs and source datasets. Each saved config remains
authoritative for its checkpoint, inference input and prediction output paths.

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

Validation and saved-config execution live in [validation.py](validation.py)
and [executors.py](executors.py).

For a one-batch smoke before the full launch, use the same checkpoint, training
variant, inference profile and dataset settings as the saved evaluation. This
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
