#!/bin/bash
set -euo pipefail

# Checkpoint, input directory and output directory are explicit Hydra overrides.
uv run --no-sync python scripts/inference.py \
    +benchmark=run_alphanovo --multirun "$@"
