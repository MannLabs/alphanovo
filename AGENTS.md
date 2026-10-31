# Agents Markdown specification

This file is intended for AI coding agents working in this repository.

Persist project-specific agent guidance in the narrowest applicable `AGENTS.md`. Keep root guidance high-level and applicable across branches. Create experiment- or figure-specific `AGENTS.md` files under `experiments/<experiment_name>/` for local rules; keep task-specific decisions and operational details in documentation or configuration.

Always take time to ask precise, thought-through questions before implementing ambiguous or high-impact changes. Clarify design choices and make sure the user has a clear picture of the change being made. Do this without being naggy: use concrete trade-offs and targeted questions to surface important decisions.

Focus on technical implementation, not on owning product decisions. Surface relevant trade-offs and constraints clearly, but leave final calls to the user.

## Thinking instructions

Spend reasoning effort on pragmatic, logical analysis: constraints, trade-offs, failure modes, implementation details, and concrete next steps. Do not spend thinking tokens on emotional self-talk, self-reassurance, or performative empathy.

## Project overview

This repository contains `alphanovo`, a deep learning project for de novo peptide sequencing.

Main paths:

- `alphanovo/dataset/`: dataset loading, transforms, collate logic, preprocessing, peak features, and context lookups.
- `alphanovo/model/`: model components, Lightning modules, training/evaluation logic, distributed helpers, and decoding.
- `alphanovo/tokenizers/`: peptide tokenizers and sequence converters.
- `alphanovo/utils/`: metrics, callbacks, spectrum processing, FASTA helpers, plotting, IO, and shared utilities.
- `alphanovo/runtime/`: runtime controllers and mixins.
- `config/`: Hydra defaults for model, data, preprocessing, training, inference, logging, compute, loaders, and Submitit launchers.
- `experiments/`: Hydra experiment overrides and experiment-specific scripts.
- `scripts/`: training, inference, and preprocessing entry points.
- `tests/`: pytest test suite and small committed fixtures under `tests/test_data/`.
- `nbs/`, `docs/`: notebooks and project documentation.

When changing repository organization, public workflows, training/inference entry points, or major data/model flow, update the relevant documentation in the same change so docs do not drift.

Brainstorm, plan, review, and similar working documents under `docs/` are local planning artifacts unless the user explicitly asks to version them.

## Environment and project management

Use `uv` for dependency management.

Common commands:

```bash
uv sync --extra dev
uv run pytest
uv run ruff check .
uv run ruff format .
uv run ty check
```

Avoid adding ad hoc virtualenv, conda, or pip workflows unless explicitly requested. Keep `pyproject.toml` and `uv.lock` in sync when changing dependencies.

Run Hydra commands from the project root. The `experiments/` directory is added to Hydra's config search path via the `searchpath` directive in each entry-point root (`config/train.yaml`, `config/inference.yaml`), so the relative path `file://experiments` must resolve from the repository root.

## SLURM jobs

- Never cancel or modify jobs you did not submit.
- Only cancel jobs that you explicitly started in the current session.
- Always use `sbatch` to submit jobs. Never SSH to partition names.
- Give SLURM jobs descriptive names for their purpose; do not use script filenames as job names.
- Test representative corner cases before scaling. Use job arrays or pack related checks into allocations to use hardware efficiently.
- Be conservative with resources (workers, memory) while avoiding OOM; estimate usage before submitting jobs, and start small when uncertain.
- Prefer Hydra experiment entry points under `experiments/` with Submitit launchers from `config/hydra/launcher/` for cluster training/evaluation workflows. Keep one configuration per workflow and one launcher preset per cluster and partition; override settings for each run instead of adding variants or duplicating resource configuration in Bash scripts.
- Keep job-specific commands, paths and resource overrides beside their workflows under `experiments/`. Reserve `config/` for reusable defaults and shared hardware launchers; do not add a separate job-recipe tree there.
- Keep generated logs, checkpoints, and run outputs out of git unless the user explicitly asks to version a small artifact.

## Git commits and pull requests

- No co-authorship: do not add yourself as a co-author on commits or PR descriptions.
- Use conventional commit syntax: `feat:`, `fix:`, `chore:`, `docs:`, `test:`, `refactor:`, etc., followed by a lowercase description.
  - Example: `fix: use product for peptide confidence score`.
- Stage only files that belong to the requested change. Do not include unrelated local modifications.
- PR descriptions should be minimal: include only a summary of the changes and the motivation for the PR.
- During rebases/merges, do not regenerate or modify `uv.lock` unless explicitly asked. Restore the original version or leave it unchanged.
- Do not include image shields, badges, or similar visual markers advertising specific skills, workflows, agents, or tools used to produce the PR.

## Worktrees

All git worktrees should be created in the `worktrees/` directory and based on `main` unless explicitly specified otherwise:

```bash
git worktree add worktrees/<branch-name> -b <branch-name> main
```

## Code style

- Add defensive code only for failure modes encountered during development or in actual input files.

- Use TigerStyle big-endian naming for variables introduced or renamed in the PR: put the quantity or subject first, followed by units and qualifiers in descending significance, for example `latency_ms_max`. Keep naming changes within code changed by the PR; do not perform a repository-wide naming sweep.
- In user-facing text, name what entries represent (spectra, PSMs, peptides, samples, runs, etc.). Avoid unqualified "rows"; write the entity directly or qualify it immediately, for example "rows (one per spectrum)". Distinguish unique entities from repeated benchmark entries.
- Keep documentation concise and direct. Remove unnecessary caveats and repeated qualifications. Avoid the words, phrases, and framing listed at https://claudisms.ai/ unless no clear alternative preserves the meaning.
- Document repository-specific behavior without restating dependency documentation or APIs. Omit warnings about invalid invocations when the resulting error already explains the problem.
- Cite copied or adapted source code beside the implementation, with the upstream project, function, and a commit-pinned link when available. Preserve existing attribution and identify local adaptations.
- All imports belong at the top of the module. Do not put `import`/`from ... import` statements inside functions, methods, or other nested scopes.
- Do not hide imports behind `if TYPE_CHECKING:` or similar type-only conditionals; import those dependencies normally at module import time.
- Do not add `from __future__ import annotations`. The project targets Python 3.12+, where PEP 604 unions and builtin generics already work at runtime, so the import is unnecessary noise.
- Do not add comments that simply restate the code. Use comments only to explain non-obvious reasoning, constraints, or domain assumptions.
- Do not use section-separator comments such as `# ------- section -------`.
- Do not put hard measurements in comments or docstrings. Timings, module counts, row counts, and test counts go stale silently and then mislead. State the mechanism and the direction of the trade-off instead, and keep the measured numbers in the commit message or PR description, where they are timestamped.
- Prefer clear, explicit code over clever abstractions.
- When a parameter's documentation is inaccurate, correct the docstring instead of renaming the parameter.
- Add batching or resource-management parameters only when representative workloads establish a resource constraint.
- When unifying new output paths, prefer the dependency's existing behavior over changing its shared semantics. A difference introduced within an unmerged PR does not by itself justify changing the dependency's behavior for downstream users.
- Edit existing implementations in place and use stable filenames and names; do not add numbered iteration suffixes or parallel versioned copies. Remove superseded implementations after verification. Keep actual model, dataset and dependency versions and required schema/cache version fields.
- Reserve "publish" for papers, articles, or artifacts released on a public platform. Name local and internal operations with concrete verbs such as write, save, export, copy, apply, install, or log.
- Follow TigerStyle assertions in functions you change: check both positive space (required states) and negative space (forbidden states), including meaningful preconditions and postconditions. Avoid trivial checks and unrelated assertion sweeps.
- Do not call the two decode directions "arms" (no `_arm` suffixes, no "decoder arm" prose). Use "decoder" or "direction"; "arm" is reserved for bandits and limbs.
- Do not preserve backwards compatibility unless the user explicitly asks for it. Prefer clean renames, direct migrations, and removing old paths or shims over compatibility layers.
- Do not introduce silent fallbacks for required configuration. Access required config values directly so misconfiguration fails loudly.
- Avoid defensive defaults that hide data, model, or training problems.
- Avoid using `getattr` to access required attributes. Fail loudly when required state is missing.
- Use Typer for new package CLIs and experiment entry points. Do not add new argparse-based CLIs; migrate existing CLI surfaces to Typer when refactoring them.

## Docstrings

Use NumPy-style docstrings for public functions, classes and methods. Keep examples complete and runnable, including imports and expected output; pytest checks them through xdoctest.

## Testing

Use the pytest-based test suite. Prefer focused pytest runs while iterating, then run broader checks before finishing changes that affect imports, CLIs, data contracts, or training behavior.

```bash
uv run pytest <tests-or-files>   # focused; single-process, so it starts fast
make test                        # quick CPU-only lane over the whole suite
make test-cluster                # GPU and distributed lanes on SLURM
```

Testing guidelines:

- Keep tests minimal and focused on repository logic and scaffolding. Mock external systems such as Submitit and DIA-NN at their boundaries; do not retest their execution or algorithms, or snapshot resource defaults. Prefer real lightweight helpers and temporary files over mocking internal call chains.
- For every test change, consolidate shared setup into fixtures and repeated test logic into `@pytest.mark.parametrize`. Preserve distinct regression cases, behavioral coverage, and assertion strength.
- Every test should assert meaningful production behavior.
- Keep the automated test surface small. Review figure rendering, styling and layout visually; retain tests for the underlying scientific calculations, populations and data contracts.
- Remove dead test code when you encounter it:
  - unused fixtures
  - duplicate fixtures shadowing equivalent broader fixtures in `conftest.py`
  - unused imports
  - cosmetic tests with no assertions
  - permanently skipped tests with no realistic path to running
  - dead fixture data that tests never access
- Keep tests deterministic and avoid relying on local large datasets unless explicitly marked/skipped.

### Real-hardware distributed testing

Test distributed GPU behavior on real hardware through `make test-cluster`. Skip tests when the required devices or backends are unavailable, and use the runner's `DDP_TIMEOUT_SECONDS` to fail promptly on deadlocks. Keep site-specific resource overrides in the documented cluster workflow.

## Metrics and multi-GPU support

All metrics inherit from `torchmetrics.Metric` and must work correctly in distributed training environments.

- Use `self.add_state(name, default=..., dist_reduce_fx="sum"|"cat")` for all state variables.
- Keep tensors on their original device during metric updates. Do not move tensors to CPU before updating metrics, because that breaks distributed synchronization.
- Use `sync_dist=True` in PyTorch Lightning logging when metrics must synchronize across processes.
- Add corresponding multi-GPU consistency tests for new metrics.
- Document distributed training behavior in the metric docstring.

## Data and artifacts

- Do not modify any file outside this repository unless explicitly instructed to do so and, in those cases, ask for confirmation before writing. External paths may be read for reference when explicitly requested.
- Treat raw data, materialized datasets, model checkpoints, TensorBoard logs, W&B outputs, Comet outputs, and run outputs as local artifacts by default.
- Preserve frozen deployed sources and run artifacts on the pool during repository changes. Use Git history for superseded implementations rather than retaining versioned source archives.
- Do not commit files from `data/`, `.venv/`, `.ruff_cache/`, `logs/`, `runs/`, `output/`, `outputs/`, `multirun/`, `wandb/`, or `results/` unless explicitly requested and appropriate.
- When adding scripts that produce artifacts, make output paths configurable and default to ignored directories.
- Test fixtures derived from real data must remain tiny, portable files committed under `tests/test_data/`; aggressively subsample them so tests run quickly and never depend on large local or cluster-only paths.

## Figures

Before creating or editing publication figures, read the shared
[Publication figure guidelines](/fs/pool/pool-mann-borgwardt/alphanovo/figure_guidelines/AGENTS.md).

- Use shared `plot_settings` for dimensions, typography, ticks, legends, line widths and export settings. Apply `alphanovo.utils.figures.figure.apply_panel_style()` and take model colours, markers and names from `panel_style`.
- Author compact panels at the smallest suitable preset width. Set canvas heights explicitly and measure rendered content, titles and gaps rather than guessing reserved space.
- Use the shared layout helpers to place panels. Verify ink coverage and canvas overflow in rendered output; keep editable text and save panels at their authored size.
- State the denominator wherever a rate is plotted. Keep artwork text minimal and maintain manuscript captions outside plotting code.
- Keep figure data and layout configuration in its experiment directory. Keep reusable styling in `alphanovo/utils/figures/`; put figure-specific agent guidance beside its experiment.
- Export editable PDFs and PNG previews using the shared DPI. Do not generate SVG outputs.

## Logging

Use `loguru` for logging. Logs should go to standard output and to a file when adding or changing logging setup.
