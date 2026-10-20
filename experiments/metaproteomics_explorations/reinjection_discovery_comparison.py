"""Identification-yield comparison without spectral absence claims."""

CONDITION = "all_injection_discovery"
CONDITIONS = {"standard": "baseline", "augmented": "heldout_augmented", CONDITION: CONDITION}


def _ratio(numerator: int, denominator: int) -> dict:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "value": numerator / denominator if denominator != 0 else None,
        "status": "defined" if denominator != 0 else "undefined_zero_denominator",
    }


def _metrics(sets: dict[str, set[str]], fold: str, unit: str) -> dict:
    baseline, heldout, all_injection = (sets[name] for name in CONDITIONS.values())
    row = {"fold": fold, "unit": unit}
    for condition, values in sets.items():
        row.update(
            {
                f"{condition}_yield": len(values),
                f"{condition}_shared_with_baseline": len(values & baseline),
                f"{condition}_gains_over_baseline": len(values - baseline),
                f"{condition}_losses_vs_baseline": len(baseline - values),
                f"{condition}_net_extra_yield": len(values) - len(baseline),
            }
        )
    row.update(
        heldout_all_shared=len(heldout & all_injection),
        heldout_only=len(heldout - all_injection),
        all_injection_only=len(all_injection - heldout),
        heldout_all_union=len(heldout | all_injection),
        all_minus_heldout_yield=len(all_injection) - len(heldout),
    )
    ratios = {
        "heldout_over_all_yield": _ratio(len(heldout), len(all_injection)),
        "heldout_over_all_net_extra_yield": _ratio(len(heldout) - len(baseline), len(all_injection) - len(baseline)),
        "heldout_over_all_baseline_exclusive_gain": _ratio(len(heldout - baseline), len(all_injection - baseline)),
    }
    for label, values in ratios.items():
        row.update({f"{label}_{key}": value for key, value in values.items()})
    return row
