#!/bin/bash
set -euo pipefail

# Checkpoint, input directory and output directory are explicit Hydra overrides.
uv run --no-sync python -m experiments.benchmark.run_alphanovo \
    +benchmark=run_alphanovo --multirun "$@"
