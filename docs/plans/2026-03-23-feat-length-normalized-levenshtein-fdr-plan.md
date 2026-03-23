---
title: "feat: add length-normalized Levenshtein for FDR control"
type: feat
date: 2026-03-23
---

# feat: add length-normalized Levenshtein for FDR control

## Overview

The alignment workflow's target-decoy FDR currently thresholds on **raw integer Levenshtein distances**. Because peptides range from 8 to 14 amino acids, a raw distance of 3 means 37.5% error for an 8-mer but only 21.4% for a 14-mer. Normalizing by query length converts distances to a 0-1 scale, making the FDR threshold length-fair and more interpretable.

## Problem Statement

`compute_fdr()` in `alignment_analysis.py:185-225` iterates integer thresholds 1..max_d. This conflates short and long peptides: a distance-2 match on an 8-mer (25% error) and a distance-2 match on a 14-mer (14% error) are treated identically. The FDR estimate is therefore biased by the length distribution of aligned peptides.

## Proposed Solution

1. Add a `levenshtein_norm` column: `raw_levenshtein / qlen` (query peptide length)
2. Switch `compute_fdr()` to operate on normalized (float) distances with continuous 0.01-step bins
3. Keep the raw `levenshtein` column for backward compatibility and debugging

## Technical Approach

### Phase 1: Core normalization (`alignment_analysis.py`)

**`load_alignment_data()` (lines 121-172)**

Add `levenshtein_norm` column immediately after computing `levenshtein`, for both real and shuffled dataframes:

```python
# After line 147: df_all["levenshtein"] = compute_alignment_levenshtein(df_all)
df_all["levenshtein_norm"] = df_all["levenshtein"] / df_all["qlen"]

# After line 157: df_shuffled["levenshtein"] = compute_alignment_levenshtein(df_shuffled)
df_shuffled["levenshtein_norm"] = df_shuffled["levenshtein"] / df_shuffled["qlen"]
```

No changes to `compute_alignment_levenshtein()` itself.

**`FDRResult` dataclass (line 175-183)**

Change `threshold` type from `int` to `float`:

```python
@dataclass
class FDRResult:
    fdr_df: pd.DataFrame
    threshold: float
    n_confident: int
    fdr_target: float
```

**`compute_fdr()` (lines 185-225)**

Rewrite to use continuous float bins:

```python
def compute_fdr(
    real_distances: pd.Series,
    decoy_distances: pd.Series,
    decoy_scale: int = 10,
    fdr_target: float = 0.05,
    step: float = 0.01,
) -> FDRResult:
    max_d = max(real_distances.max(), decoy_distances.max())
    thresholds = np.arange(step, max_d + step, step)

    records = []
    for d in thresholds:
        n_real = int((real_distances <= d).sum())
        n_decoy = int((decoy_distances <= d).sum())
        n_decoy_scaled = n_decoy / decoy_scale
        fdr = n_decoy_scaled / n_real if n_real > 0 else np.nan
        records.append({"threshold": round(d, 4), "n_real": n_real, "n_decoy_scaled": n_decoy_scaled, "fdr": fdr})

    fdr_df = pd.DataFrame(records)
    passing = fdr_df.loc[fdr_df["fdr"] <= fdr_target]
    threshold = float(passing["threshold"].max()) if len(passing) > 0 else 0.0
    n_confident = int((real_distances <= threshold).sum()) if threshold > 0 else 0

    return FDRResult(fdr_df=fdr_df, threshold=threshold, n_confident=n_confident, fdr_target=fdr_target)
```

Key decisions:
- **Bin range**: `step` to `max(observed) + step` (not capped at 1.0). Normalized distances can exceed 1.0 when partial alignments inflate the raw distance. Capping at 1.0 would silently exclude those rows from cumulative counts.
- **`step` parameter**: configurable, default 0.01. Adds flexibility at no cost.
- **`round(d, 4)`**: avoids floating-point accumulation artifacts in `np.arange`.
- **No guard for `qlen=0`**: per project convention ("no silent fallbacks"), `min_len=8` ensures this never happens; if it does, let it crash.

### Phase 2: Pipeline integration (`run_pipeline.py`)

**`process_dataset()` (line 510-514)**

Switch FDR call to use normalized column:

```python
fdr = compute_fdr(
    data.df_partial["levenshtein_norm"],
    data.df_shuffled["levenshtein_norm"],
    decoy_scale=n_shuffles,
)
```

**`summarize_results()` (lines 408-440)**

The `fdr_threshold` field now contains a float. Round to 2 decimal places for JSON readability:

```python
"fdr_threshold": round(fdr.threshold, 2),
```

### Phase 3: Interactive notebook (`explore_results.py`)

This is a marimo notebook used for exploration. Updates needed:

1. **Histogram** (line ~188): change `discrete=True` to `discrete=False` with appropriate `binwidth` (~0.05), use `levenshtein_norm` column
2. **FDR call** (line ~230): pass `["levenshtein_norm"]` columns
3. **FDR bar chart** (line ~240-257): adjust bar `width` from 0.8 to match 0.01-step bins, update threshold line logic
4. **FDR table** (line ~264): remove `int()` cast on threshold, use float formatting `f"{r['threshold']:.2f}"`
5. **Statistical tests** (line ~205-206): use `levenshtein_norm` for Mann-Whitney U and KS tests, update narrative text
6. **Axis labels**: update from "Levenshtein distance" to "Normalized Levenshtein distance"

### Phase 4: Tests

Add tests in a new or existing test file using pytest fixtures:

| Test | What it asserts |
|---|---|
| Normalized distance for exact match | `levenshtein_norm == 0.0` when `levenshtein == 0` |
| Normalization correctness | `levenshtein_norm == levenshtein / qlen` for known inputs |
| Normalized distance > 1.0 | Partial alignment with high mismatch produces value > 1.0 without error |
| `compute_fdr` with float distances | Correct FDR values and threshold selection on synthetic data |
| `FDRResult.threshold` is float | Type check |
| `step` parameter | Custom step size produces correct bin count |

## Acceptance Criteria

- [x] `levenshtein_norm` column present in `df_partial`, `df_exact`, `df_shuffled`, `df_combined`
- [x] `compute_fdr()` operates on normalized (float) distances with configurable `step` (default 0.01)
- [x] `FDRResult.threshold` is a float, not an int
- [x] `summarize_results()` writes float `fdr_threshold` to JSON
- [x] `explore_results.py` visualizations work correctly with normalized distances
- [x] Existing `levenshtein` (raw int) column preserved for backward compatibility
- [x] Tests cover normalization, FDR with floats, and edge cases
- [ ] All existing datasets re-analyzed (alignment TSVs already cached; only analysis step re-runs)

## Files to Modify

| File | Change |
|---|---|
| `experiments/alignment_workflow/alignment_analysis.py` | Add `levenshtein_norm` column, update `FDRResult`, rewrite `compute_fdr()` |
| `experiments/alignment_workflow/run_pipeline.py` | Pass `levenshtein_norm` to `compute_fdr()` |
| `experiments/alignment_workflow/explore_results.py` | Update histograms, FDR chart, table rendering, statistical tests |
| `tests/` (new or existing) | Add normalization and float-FDR tests |

## Dependencies & Risks

- **Backward compatibility**: existing `summary.json` files contain integer `fdr_threshold`. New runs produce floats. Any downstream consumer that casts to `int()` will break. Mitigation: re-run all datasets so results are consistent.
- **Floating-point precision**: normalized distances are `int / int`, which is exact in Python float for the values involved (max raw ~14, max qlen ~14). No precision issues expected.
- **Sparse bins**: with 0.01 step and peptides of length 8-14, many bins will be empty (achievable normalized distances are multiples of `1/qlen`). This is fine because FDR uses cumulative counts (`<= d`), so empty bins just repeat the previous count.
