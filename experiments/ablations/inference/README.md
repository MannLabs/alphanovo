# Inference ablations

Each study pairs explicitly selected checkpoints and datasets. Architecture comes
from the training variant; inference profiles select the comparison settings.

| Study | Comparison |
| --- | --- |
| `metadata` | Recorded isolation windows versus 50 ppm; ten beams per decoder. |
| `directions` | N-to-C, C-to-N or pooled; ten beams total. |
| `directions_20` | Each decoder alone with twenty beams, alongside the 10+10 reference. |
| `beam_count` | Two or twenty beams per decoder for the beam-count curve. |
| `holdouts` | Supplied training variants on supplied peptide regimes. |
| `beam_search` | Ten beams versus one constrained greedy candidate per decoder. |

Profiles retain native confidence scores, precursor-mismatch penalties and mass
constraints. The [metadata analysis](../isolation_window/README.md) defines the
paired precision, recall and coverage comparison.

Fill in [inputs.example.yaml](inputs.example.yaml), then plan from the repository
root with a fresh output directory:

```bash
uv run --no-sync python -m experiments.ablations.inference.run plan \
  --inputs /absolute/inputs.yaml --study holdouts \
  --output-root logs/ablations/inference/my-study
```

The manifest contains resolved configurations and one task per evaluation.
[relaunch.sh](../relaunch.sh) runs smokes and submits those tasks through
Hydra/Submitit. Paths in the input YAML resolve relative to that file.
