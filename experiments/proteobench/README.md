# ProteoBench de novo DDA-HCD benchmark

This workflow evaluates `joint_bidirectional_epoch08.ckpt` with constrained
bidirectional beam search, width 10, on the complete
[ProteoBench DDA-HCD resource](https://proteobench.cubimed.rub.de/denovo_DDA_HCD).
It prepares spectra, runs AlphaNovo, adapts predictions to the official Custom
CSV format, scores them with pinned ProteoBench code, and renders comparisons
with the seven saved public submissions. Artifacts default to the ignored
`outputs/proteobench/` directory. Results are local assessments; this workflow
does not submit them to the public leaderboard.

The saved original annotations give 76.1194% peptide mass recall and native
precision–coverage AUC 0.935112. The separate equivalent initial-pyro-Q rescore
gives 77.1120% recall and AUC 0.940354. Both use all 779,879 spectra from the same
inference run. Training membership and benchmark overlap for this checkpoint
remain unverified. [Detailed methods and results](manuscript/dda.md) and the
[artifact digest inventory](manuscript/dda_sources.json) retain the original
scientific protocol and evidence.

## Inputs and pinned references

Run commands from the repository root after `uv sync --frozen --extra dev`.
`downloads.json` declares the official combined MGF; `scoring_downloads.json`
declares the ground-truth CSV and published peptide sets. The download jobs
resume `.part` files, verify recorded byte sizes, and write local SHA-256
sidecars. The server supplied no independent checksum manifest.

```bash
sbatch experiments/proteobench/download.sbatch
sbatch experiments/proteobench/download_scoring.sbatch

git clone https://github.com/Proteobench/ProteoBench.git \
  outputs/proteobench/references/ProteoBench
git -C outputs/proteobench/references/ProteoBench checkout --detach \
  cdbbe5506b1a23206a043ea36d88de08963233fd

git clone https://github.com/Proteobot/Results_denovo_lfq_DDA_HCD.git \
  outputs/proteobench/references/comparison_dda
git -C outputs/proteobench/references/comparison_dda checkout --detach \
  6d6e1dab90293ebe37d57880968e16d929c16687
```

The scorer is ProteoBench 0.18.5 at the pinned revision above. Keep its tracked
checkout clean: scoring verifies its revision and source before importing it.
The public repository's name includes `lfq`, but this checkout contains the
DDA-HCD submission objects. Each public result is a 40-character hexadecimal
JSON filename directly under `references/comparison_dda/`. The saved comparison
uses commit `6d6e1dab90293ebe37d57880968e16d929c16687`; its seven mass-metric
objects match the earlier snapshot `f16c90e71392813c31e1dd1f94d9013cf0d916c1`.

Plotting also requires `comparison_dda/comparison-summary.json`, which is local
provenance rather than a file supplied by that public repository. Existing
artifacts include the original download summary and manifest. For a fresh
checkout, record the pinned revision and submission content digests before
plotting:

```bash
uv run --no-sync python - <<'PY'
import hashlib
import json
import re
import subprocess
from pathlib import Path

root = Path("outputs/proteobench/references/comparison_dda")
commit = subprocess.check_output(
    ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
).strip()
assert commit == "6d6e1dab90293ebe37d57880968e16d929c16687"
submissions = sorted(
    path for path in root.glob("*.json")
    if re.fullmatch(r"[a-f0-9]{40}\.json", path.name)
)
assert len(submissions) == 7
summary = {
    "source_repo": "https://github.com/Proteobot/Results_denovo_lfq_DDA_HCD",
    "source_commit": commit,
    "submission_sha256": {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in submissions
    },
}
destination = root / "comparison-summary.json"
with destination.open("x") as handle:
    handle.write(json.dumps(summary, indent=2) + "\n")
PY
```

This recipe creates fresh provenance; it does not reproduce or overwrite the
historical download receipt in the artifact inventory. Public JSONs include
native precision-versus-coverage curves and their submitted AUCs. Competitor
checkpoints and full prediction archives are unnecessary for rendering this
saved comparison; no competitor is retrained or rerun.

## Preparation and inference

`settings.yaml` contains `paths.output_root`, `paths.checkpoint`, and inference
settings. Set artifact/checkpoint paths for the intended run before freezing.
The recorded protocol uses both decode directions, beam 10, 50-ppm precursor
matching, isotope errors `[0, 1]`, batch size 32, BF16, padded attention and no
external context. Standard preprocessing retains up to 800 highest-intensity
peaks over m/z 50–2500, removes peaks within 2 Da of the precursor, applies
square-root intensity scaling and L2 normalization, and uses minimum intensity
0.0. No confidence cutoff is applied to DDA evaluation.

Preparation preserves every official scan and its raw peaks, checks scan IDs
against the independent ground truth, and creates a positional sidecar and
species shards. Placeholder training labels prevent tokenizer filtering;
reference peptide sequences are not supplied to decoding. Prepared shard paths
are absolute, so frozen-source inference and completion share their identities.

```bash
uv run --no-sync python -m experiments.proteobench.freeze \
  --settings experiments/proteobench/settings.yaml

uv run --no-sync python -m experiments.proteobench.dda prepare \
  --mgf-path outputs/proteobench/inputs/dda/nine_species_balanced_De_Novo.mgf.gz \
  --ground-truth outputs/proteobench/inputs/dda/De_Novo_module_ground_truth.csv.gz \
  --output outputs/proteobench/prepared/dda

uv run --no-sync python -m experiments.proteobench.infer \
  --input SHARD.hdf --output outputs/proteobench/predictions/dda/WORKER \
  --settings SNAPSHOT/experiments/proteobench/settings.yaml
```

`freeze` returns an immutable source directory containing the producers,
resolved artifact paths and `SOURCE.sha256`. Freeze a new directory when
producers change; keep existing snapshots unchanged. Repeat `--input` to load
the checkpoint once for a bounded worker group. Every worker records its token
map, configuration and completed inputs in `timings.json`; predictions are
checked against the exact input spectrum identities.

On the cluster, submit large preparation, inference and scoring stages with
`sbatch` using the supplied wrappers. `prepare.sbatch` and `inference.sbatch`
receive the absolute frozen-source root, Python executable and corresponding
CLI arguments. `complete_dda.sbatch` and `normalize_dda.sbatch` receive the
absolute repository root followed by the frozen-source root. Their headers
show argument order and resource requests. Balance inference groups using the
preparation manifest and follow the cluster Code of Conduct. Preserve submitted
job IDs and effective scheduler resources in local receipts.

## Completion and native scoring

The completion command requires the whole prepared population. It rejects
missing or duplicate producers, accepts only inputs with completed timing
records, and requires a common token map. It collects every best-beam prediction,
serializes the official CSV and calculates original-annotation metrics:

```bash
uv run --no-sync --with ./outputs/proteobench/references/ProteoBench \
  python -m experiments.proteobench.complete \
  --settings SNAPSHOT/experiments/proteobench/settings.yaml
```

For independent adapter/scorer use, repeat `--predictions` for each native CSV:

```bash
uv run --no-sync python -m experiments.proteobench.dda adapt \
  --predictions PREDICTIONS.csv --token-map WORKER/token-map.json \
  --output outputs/proteobench/predictions/dda_custom.csv

uv run --no-sync --with ./outputs/proteobench/references/ProteoBench \
  python -m experiments.proteobench.dda score \
  --custom-csv outputs/proteobench/predictions/dda_custom.csv \
  --inputs outputs/proteobench/inputs/dda \
  --source outputs/proteobench/references/ProteoBench \
  --output outputs/proteobench/results/dda
```

The adapter validates native display strings up to EOS and removes zero-mass
control tokens with their paired token scores. Scalar peptide confidence,
biochemical annotations, prediction rows and raw CSVs are preserved. Standalone
C-terminal annotations remain in ProForma; their confidences are omitted from
the adapted amino-acid score vector because the native scorer's tokenizer does
not emit C-terminal annotation tokens. Residue and N-terminal token scores are
preserved. Scoring relocates official input paths while retaining the native
parser, matching rules, complete ground-truth denominator and aggregators.

Chain `complete_dda.sbatch` after successful completion of every inference worker
using `--dependency=afterok:...`. An interrupted worker's unfinished shards can
be processed into a new worker directory; completion does not consume CSVs
without successful timing records.

## Separate annotation-normalized result

The saved sensitivity analysis rewrites only literal initial `Q[UNIMOD:28]` to
the chemically equivalent reference annotation `[UNIMOD:385]-Q`. It preserves
residue sequence, theoretical mass, scalar confidence, IDs, order and spectrum
population. Internal pyro-Q, pyro-E and already-prefixed forms remain unchanged.
The prefix and Q share the original Q-token confidence. The native scorer treats
terminal and residue annotations as different token layouts, so the saved score
difference reflects representation rather than a new inference run.

```bash
uv run --no-sync --with ./outputs/proteobench/references/ProteoBench \
  python -m experiments.proteobench.normalization --root outputs/proteobench \
  --source outputs/proteobench/references/ProteoBench
```

The original CSV and `results/dda/` remain available. Normalization saves a
separate `predictions/dda_custom_pyro_normalized.csv`, native intermediate,
`results/dda_pyro_normalized/metrics.json`, and receipt. Submit
`normalize_dda.sbatch` after DDA completion when repeating this stage.

## Reading results and rendering comparisons

Both metrics files contain peptide and amino-acid mass/exact variants, species
results and native confidence curves. Peptide recall uses all reference spectra;
precision uses reported predictions. Native AUC integrates precision against
coverage before display downsampling. The headline is mass matching, with
strict identity and native ambiguity relaxations reported separately.

Plotting requires both original and normalized local metrics and the pinned
public JSONs/summary described above. Use a fresh output directory to preserve
existing publication artifacts:

```bash
uv run --no-sync python -m experiments.proteobench.plots \
  --root outputs/proteobench \
  --output outputs/proteobench/results/dda_comparison
```

The consumer emits standalone recall and precision–coverage panels, a separate
legend, a comparison CSV, input/producer digests and measured render audits.
PDF/SVG text remains editable. It uses the shared model styles, system Arimo and
manuscript sizes. `plots.sbatch` receives the frozen-source root, Python
executable and these CLI arguments for cluster rendering. The saved normalized
result is the primary comparison; the original curve remains visible as a
separate annotation policy for the same inference run.

Public tools used different checkpoints, training sets, beam widths and scorer
versions. Their submitted AUC is authoritative; the downsampled display curves
cannot recover it exactly. The full-resource comparison establishes neither
species-held-out performance nor leakage-free generalization for this model.

```bash
uv run --no-sync --with ./outputs/proteobench/references/ProteoBench \
  pytest tests/unit/test_proteobench_dda.py tests/unit/test_proteobench_dda_native.py \
  tests/unit/test_proteobench_complete.py tests/unit/test_proteobench_infer.py \
  tests/unit/test_proteobench_normalization.py tests/unit/test_proteobench_plots.py
uv run --no-sync ruff check experiments/proteobench
```
