"""Native reference digestion with intact, non-protein-terminal AlphaNovo inputs."""

import json
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pyarrow as pa
import typer

from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import reinjection_screen as screen
from experiments.metaproteomics_explorations.validation import require as _require
from scripts.dda_search import peptide_inputs

app = typer.Typer(add_completion=False)
BOUNDARY = peptide_inputs.BOUNDARY
NATIVE_ADAPTER = peptide_inputs.ADAPTER_SOURCE
NATIVE_DIGEST_EXPORTER = Path(__file__).with_name("NativeSearchSpace.java")
REFERENCE_COMPONENT = Path("provenance/intact_search/REFERENCE_COMPONENT.json")
POLICY = {
    "search_type": "DDA/FragPipe",
    "digestion": "native reference digestion unchanged; intact AlphaNovo targets and decoys ignore internal cleavage sites and missed-cleavage limits; both use native length and bare-residue mass bounds before water and modifications",
    "artificial_n_boundary": "XK: nonsearchable unknown residue followed by an enzymatic K boundary",
    "artificial_c_boundary": "AlphaNovo entry end bounds the intact peptide, not a biological protein terminus",
    "candidate_terminal_chemistry": "no protein-N-terminal acetylation or initiator-methionine clipping",
    "decoys": "Philosopher on unencoded additions, then identical XK encoding on targets and decoys",
    "reference": "reuse the existing common reference target and target-decoy components unchanged",
    "deduplication": "native engine peptide/form deduplication with exact intact parent occurrences retained",
    "counting": "accepted observations first; reference/shared precedence, AN-only, explicit unresolved; AlphaNovo support requires an offered intact form, never a substring accession",
}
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
    """Yield native-engine-permitted forms without granting artificial terminal chemistry.

    Parameters
    ----------
    product : dict
        Bound native searchable-product row with one-based oxidation-site lists.
    settings : ScreenSettings
        Frozen package chemistry used for final spectrum verification.

    Yields
    ------
    ReferenceForm
        Parent-linked forms actually enumerated by the search engine.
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
            ";".join(screen.OXIDATION for _ in sites),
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


if __name__ == "__main__":
    app()
