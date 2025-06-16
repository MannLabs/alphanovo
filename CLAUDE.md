# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

AlphaNovo is a deep learning research project for de novo peptide sequencing from mass spectrometry data. It uses PyTorch Lightning with Hydra configuration management to train transformer models that predict peptide sequences from MS/MS spectra.

## Core Architecture

**Configuration System**: Uses Hydra for hierarchical configuration management. Main config is in `config/config.yaml` with composable modules in subdirectories (data/, model/, training/, etc.).

**Model Structure**: 
- Primary models: Encoder-decoder (Casanovo-style) and decoder-only (GPT2, LLaMA variants)
- Key components: `alphanovo/model/casanovo.py` (main model), `decoder.py`, `transformers.py`
- Tokenization: Custom peptide tokenizers in `alphanovo/tokenizers/`

**Data Pipeline**: 
- Dataset loading: `alphanovo/dataset/dataset.py` with collation in `collate.py`
- Data module: `alphanovo/model/datamodule.py` (PyTorch Lightning)
- Transforms: `alphanovo/dataset/transforms.py`

## Development Commands

```bash
# Environment setup
pip install -e ".[dev]" && pre-commit install

# Training (local)
python scripts/running.py

# Training with debug config
python scripts/running.py '+debug=debug'

# HPC cluster training (SLURM)
python scripts/running.py hydra/launcher=raven_gpu

# Inference/benchmarking
python experiments/species_benchmark/single_species_inference_benchmark.py

# Testing
python -m pytest
python -m pytest tests/test_specific_module.py  # single test file

# Linting (Ruff with comprehensive rules)
ruff check .
ruff check --fix .
```

## HPC Integration

**Cluster Configs**: 
- Raven: `config/hydra/launcher/raven_gpu.yaml` (A100 GPUs)
- MPIB: `config/compute/mpib.yaml` (H100/L30 partitions)

**Data Paths**:
- MPIB: `/fs/pool/pool-mann-borgwardt/alphapeptseq/`
- Raven: `/u/phih/data/alphapeptseq/`

Configuration automatically switches based on detected environment.

## Key Configuration Patterns

**Hydra Overrides**: Use `+debug=debug` for debug configs, `data=massivekb_full` for datasets, `model=encoder_decoder` for architectures.

**Experiment Configs**: Override files in `config/overrides/experiments/` for reproducible experiment setups.

**Multi-run**: Use `hydra/launcher=submitit_slurm` with `-m` flag for parameter sweeps.

## Data Handling

**Dataset Types**: MassiveKB (large PSM database), Nine Species (validation), MetaPTCM (training v0.7)

**File Formats**: HDF5 for processed data, MGF for raw spectra

**Validation**: Datasets are filtered to prevent train/validation leakage - check data loading logic when adding new datasets.

## Model Training Details

**Metrics**: Peptide-level (recovery, Levenshtein), amino acid-level (F1, accuracy), mass-based validation

**Logging**: WandB (experiment tracking), CSV logger (local), TensorBoard (visualization)

**Callbacks**: Custom callbacks in `alphanovo/utils/callbacks.py` for model checkpointing and evaluation

## Testing Notes

Tests use pytest with xdist for parallel execution. Test data fixtures are in `tests/data/`.

**Critical**: When modifying tokenizers or model architectures, run full test suite as these affect the entire pipeline.

## Code Quality

Uses Ruff with "ALL" rules enabled. Pre-commit hooks enforce formatting. Type hints are partially implemented (ANN rules have some exceptions).

## Research Context

This is a research codebase comparing transformer architectures for peptide sequencing. Key research areas: model scaling, architecture comparison (encoder-decoder vs decoder-only), and multi-species generalization.