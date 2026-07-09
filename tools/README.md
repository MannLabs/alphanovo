# External-tool environments (pixi)

`pixi.toml` here defines **isolated environments** for the external tools used in alphanovo
benchmarks — de novo models, HLA binding predictors, and proteomics search tools. It is separate
from the uv-managed alphanovo core on purpose.

## Why pixi (and not the core uv env)

- These tools have **mutually incompatible Python stacks**: MHCnuggets (keras/tf 2.15), BigMHC
  (torch 2.13), MHCflurry (its own tf), AlphaPeptDeep (numpy<2 via numba/alphabase). They cannot
  coexist in one lockfile — e.g. folding AlphaPeptDeep into the core as a uv extra forces the whole
  project's numpy from 2.4 down to 1.26.
- Some need **conda/system packages uv can't provide** (Java for FragPipe/MSFragger; .NET runtime
  for AlphaPeptDeep's pythonnet). That is pixi's remit.

alphanovo core stays on **uv** (the primary pure-Python project). This manifest owns only the
external-tool zoo, one environment per tool.

## Usage

```bash
pixi install -e <env>            # materialize one environment (e.g. bigmhc)
pixi run -e bigmhc python ...    # run inside it
```

Environments are independent; installing one does not touch the others.

## Status

Validated this session (versions confirmed working, `pixi lock` resolves all of them):
`peptdeep`, `mhcflurry`, `mhcnuggets`, `bigmhc`, `fragpipe`.

De novo model environments (`casanovo`, `instanovo`, `modanovo`, `primenovo`, `rnova`) are stubbed
in `pixi.toml` but not pinned — their predictions were consumed, not re-run, this session.

## Not managed here

Precompiled / licensed binaries are vendored on the pool and put on `PATH`, not installed by pixi:
NetMHCpan-4.2, NetMHCIIpan-4.3, MixMHCpred-2.2, MixMHC2pred-2.0, DIA-NN. pixi `tasks` can wrap their
invocation, but pixi cannot install them.
