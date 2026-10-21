"""Read the complete AlphaNovo peptide forms actually offered by MSFragger.

Appended entries represent whole peptides rather than proteins to digest. The
shared search adapter therefore preserves internal cleavage sites and leading
methionines while withholding protein-terminal modifications. This module reads
its exported sequences, modification positions and masses and associates each
form with its complete appended peptide. Those forms define eligible AlphaNovo
assignments and the candidates used for held-out recovery comparisons.
"""

import json
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pyarrow as pa

from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import reinjection_screen as screen
from experiments.metaproteomics_explorations.validation import require as _require
from scripts.dda_search import peptide_inputs

BOUNDARY = peptide_inputs.BOUNDARY
PRODUCT_SCHEMA = pa.schema(
    [
        ("candidate_id", pa.string()),
        ("protein_id", pa.string()),
        ("parent_sequence", pa.string()),
        ("sequence", pa.string()),
        ("parent_start0", pa.int64()),
        ("parent_end0", pa.int64()),
        ("search_start0", pa.int64()),
        ("search_end0", pa.int64()),
        ("protein_nterm", pa.bool_()),
        ("full_length", pa.bool_()),
        ("searchable", pa.bool_()),
        ("native_oxidation_sites", pa.string()),
        ("native_form_masses", pa.string()),
    ]
)


def searchable_product_forms(product: dict, settings: screen.ScreenSettings) -> Iterator[screen.ReferenceForm]:
    """Yield the modified forms offered for one complete appended AlphaNovo peptide.

    Parameters
    ----------
    product : dict
        Search-export record containing the peptide and one-based oxidation positions.
    settings : ScreenSettings
        Configured chemistry used for the spectrum comparisons.

    Yields
    ------
    ReferenceForm
        Complete appended peptide forms actually enumerated by MSFragger.
    """
    if not product["searchable"]:
        return
    _require(not product["protein_nterm"], "Artificial AN entry cannot grant protein-terminal chemistry")
    _require(
        product["full_length"]
        and product["parent_start0"] == 0
        and (product["parent_end0"] == len(product["parent_sequence"]))
        and (product["sequence"] == product["parent_sequence"]),
        "AlphaNovo search products must retain the intact parent",
    )
    for sites in json.loads(product["native_oxidation_sites"]):
        _require(
            len(sites) == len(set(sites)) and (not len(sites) > settings.max_variable_mods),
            "Native candidate modification sites violate frozen chemistry",
        )
        form = screen.ReferenceForm(
            product["candidate_id"],
            product["sequence"],
            ";".join(screen.OXIDATION_MODIFICATION for _ in sites),
            ";".join(str(site) for site in sites),
            int(product["parent_start0"]),
            int(product["parent_end0"]),
            protein_nterm=False,
        )
        screen.form_neutral_mass(form, settings)
        yield form


def _native_products(path: Path, candidates: pd.DataFrame) -> tuple[list[dict], dict]:
    parents = candidates.set_index("protein_id").to_dict("index")
    products = {}
    forms = targets = decoys = 0
    with path.open() as handle:
        for line in handle:
            native = json.loads(line)
            forms += 1
            _require(
                not native["acetyl"] and "X" not in native["sequence"],
                "Native engine admitted forbidden boundary chemistry",
            )
            sequence = normalize_peptide_sequence(native["sequence"])
            sites = tuple(native["oxidation_sites"])
            for occurrence in native["occurrences"]:
                protein = occurrence["protein_id"]
                start, end = int(occurrence["start0"]), int(occurrence["end0"])
                _require(
                    not start < len(BOUNDARY) and end - start == len(native["sequence"]),
                    "Native engine admitted a boundary-spanning product",
                )
                parent = parents[protein.removeprefix("rev_")]
                _require(
                    not occurrence["protein_nterm"]
                    and start == len(BOUNDARY)
                    and (end == len(BOUNDARY) + len(parent["sequence"])),
                    "Native targets and decoys must be intact, internal peptide entries",
                )
                if protein.startswith("rev_"):
                    decoys += 1
                    continue
                targets += 1
                left, right = start - len(BOUNDARY), end - len(BOUNDARY)
                _require(
                    left == 0 and right == len(parent["sequence"]) and (parent["sequence"] == sequence),
                    "Native index must contain only intact AlphaNovo parents",
                )
                key = protein, left, right
                if key not in products:
                    products[key] = {
                        "candidate_id": parent["candidate_id"],
                        "protein_id": protein,
                        "parent_sequence": parent["sequence"],
                        "sequence": sequence,
                        "parent_start0": left,
                        "parent_end0": right,
                        "search_start0": start,
                        "search_end0": end,
                        "protein_nterm": False,
                        "full_length": True,
                        "searchable": True,
                        "forms": {},
                    }
                _require(
                    sites not in products[key]["forms"] or products[key]["forms"][sites] == native["neutral_mass"],
                    "Native duplicate form has inconsistent mass",
                )
                products[key]["forms"][sites] = native["neutral_mass"]
    rows = []
    for key in sorted(products):
        product = products[key]
        modifications = sorted(product.pop("forms").items())
        product["native_oxidation_sites"] = json.dumps([sites for sites, _ in modifications])
        product["native_form_masses"] = json.dumps([mass for _, mass in modifications], allow_nan=False)
        rows.append(product)
    return rows, {
        "addition_only_unique_native_forms": forms,
        "target_form_occurrences": targets,
        "decoy_form_occurrences": decoys,
        "target_parent_products": len(rows),
        "count_scope": "addition-only native index; not additive with reference unique peptide/form counts",
    }
