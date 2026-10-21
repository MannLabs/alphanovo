"""Held-out recovery preserves the scientific discovery/acquisition split."""

import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from alphanovo.utils.entrapment import REPORTED_PSM_ACCEPTANCE
from experiments.metaproteomics_explorations import figure5_search_results as native_reports
from experiments.metaproteomics_explorations import figure5_validation as validation
from experiments.metaproteomics_explorations import reinjection_screen as screen
from experiments.metaproteomics_explorations import reinjection_search_space as search_space


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def _validation_workspace(root: Path, *, empty_search: str | None = None) -> dict:
    """Build native reports; ``all`` makes every accepted table empty."""
    root.mkdir(parents=True, exist_ok=True)
    run_root, output = root / "native", root / "validation"
    reference = root / "reference.faa"
    reference.write_text(">reference\nPEPTIDEK\n")
    _write_json(run_root / "validation/reference/screen_reference.json", {"inputs": [str(reference)]})
    settings = screen.ScreenSettings()
    runs = [
        {"run": f"run{number}", "group": "Technical", "mzml": str(root / f"run{number}.mzML")} for number in range(12)
    ]
    owners = {row["run"] for row in runs}
    folds, populations, searches, receipts, observations = {}, {}, [], {}, []
    for number, fold in enumerate("ABC"):
        heldout = [row["run"] for row in runs[number * 4 : (number + 1) * 4]]
        folds[fold] = {"discovery": sorted(owners - set(heldout)), "heldout": heldout}
        retention = pd.DataFrame(
            [
                {
                    "candidate_id": f"{fold}-{label}",
                    "protein_id": f"a|alphanovo_{fold}_{label}",
                    "sequence": sequence,
                    "normalized_sequence": sequence,
                    "literal_sequences": json.dumps(["PEPTIDEK", "PEPTLDEK"] if label == "observed" else [sequence]),
                    "status_set": "complete_no_hit" if retained else "complete_hit",
                    "retained": retained,
                    "observation_count": 2,
                }
                for label, sequence, retained in [
                    ("observed", "PEPTIDEK", True),
                    ("unobserved", "ACDEFGK", True),
                    ("excluded", "VCDEFGK", False),
                ]
            ]
        )
        retention_path = root / f"retention_{fold}.parquet"
        retention.to_parquet(retention_path, index=False)
        populations[fold] = {"retention": str(retention_path)}
        for arm in ("standard", "augmented"):
            name = f"crossfit_{fold}_{arm}"
            searches.append({"name": name, "run_stems": heldout, "settings": {"msfragger.chemistry": "fixed"}})
            completion = run_root / f"searches/{name}/COMPLETE.json"
            _write_json(completion, {"status": "complete", "search_name": name, "run_stems": heldout})
            report_dir = run_root / "reporting/searches" / name
            report_dir.mkdir(parents=True)
            products = [
                {
                    "candidate_id": row.protein_id,
                    "protein_id": row.protein_id,
                    "parent_sequence": row.sequence,
                    "sequence": row.sequence,
                    "parent_start0": 0,
                    "parent_end0": len(row.sequence),
                    "search_start0": len(search_space.BOUNDARY),
                    "search_end0": len(search_space.BOUNDARY) + len(row.sequence),
                    "protein_nterm": False,
                    "full_length": True,
                    "searchable": True,
                    "native_oxidation_sites": "[[]]",
                    "native_form_masses": json.dumps(
                        [screen._chemistry(row.sequence, "", "", settings, protein_nterm=False)[2]]
                    ),
                }
                for row in retention.loc[retention.candidate_id.eq(f"{fold}-observed")].itertuples()
            ]
            product_path = report_dir / "searchable_products.parquet"
            pq.write_table(pa.Table.from_pylist(products, schema=search_space.PRODUCT_SCHEMA), product_path)
            protein = f"a|alphanovo_{fold}_observed" if arm == "augmented" else "reference"
            row = {
                "observation_id": f"{name}:{heldout[0]}:1:2",
                "search_name": name,
                "fold": fold,
                "condition": "baseline" if arm == "standard" else "heldout_augmented",
                "arm": arm,
                "run": heldout[0],
                "scan": 1,
                "charge": 2,
                "spectrum": f"{heldout[0]}.1.1.2",
                "sequence": "PEPTLDEK",
                "normalized_sequence": "PEPTIDEK",
                "modified_form": "PEPTLDEK",
                "assigned_modifications": "",
                "calculated_mass": 927.4549,
                "observed_mass": 927.4549,
                "precursor_mz": 464.7347,
                "retention": 1.0,
                "protein_start": "1",
                "primary_protein": protein,
                "psm_report_row": 2,
                "target": True,
                "accepted": True,
                "peptide_report_member": False,
                "ion_report_member": False,
                "reference_assignment": arm == "standard",
                "appended_assignment": arm == "augmented",
                "unresolved_assignment": False,
                "primary_reference_assignment": arm == "standard",
                "primary_appended_assignment": arm == "augmented",
                "primary_unresolved_assignment": False,
                "protein_ids": json.dumps([protein]),
                "appended_protein_ids": json.dumps([protein] if arm == "augmented" else []),
                "rejected_appended_protein_ids": "[]",
                "unresolved_protein_ids": "[]",
                "mapped_proteins_complete": True,
                "psm_raw": json.dumps({"Probability": "0.99", "Spectrum": f"{heldout[0]}.1.1.2"}),
            }
            accepted = [] if empty_search in ("all", name) else [row]
            accepted_path = report_dir / "accepted.parquet"
            pq.write_table(pa.Table.from_pylist(accepted, schema=native_reports.OBSERVATION_SCHEMA), accepted_path)
            observations.extend(accepted)
            receipt = report_dir / "COMPLETE.json"
            _write_json(
                receipt,
                {
                    "schema": native_reports.REPORT_FORMAT,
                    "status": "complete",
                    "policy": native_reports.POLICY,
                    "search_name": name,
                    "run_stems": heldout,
                    "inputs": {"prepared": str(run_root / "PREPARED.json"), "search_complete": str(completion)},
                    "outputs": {"accepted": str(accepted_path), "searchable_products": str(product_path)},
                    "counts": {"accepted_psms": len(accepted)},
                },
            )
            receipts[name] = str(receipt)
    raw_path = root / "raw.json"
    _write_json(raw_path, {"runs": runs, "folds": folds})
    prepared = {
        "execution": "fresh_raw_inputs",
        "acceptance": REPORTED_PSM_ACCEPTANCE,
        "raw_inputs": str(raw_path),
        "candidate_populations": populations,
        "searches": searches,
    }
    _write_json(run_root / "PREPARED.json", prepared)
    summary_path = run_root / "reporting/summary/COMPLETE.json"
    source = summary_path.parent / "observations.parquet"
    source.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(observations, schema=native_reports.OBSERVATION_SCHEMA), source)
    _write_json(
        summary_path,
        {
            "schema": native_reports.RESULTS_FORMAT,
            "status": "complete",
            "scope": "all",
            "policy": native_reports.POLICY,
            "inputs": {"prepared": str(run_root / "PREPARED.json"), "search_reports": receipts},
            "outputs": {"reinjection_observations": str(source)},
        },
    )
    return {"run_root": run_root, "output": output, "folds": folds, "receipts": receipts, "source": source}


@pytest.fixture
def validation_workspace(tmp_path):
    return _validation_workspace(tmp_path)


@pytest.mark.parametrize("empty_search", [None, "crossfit_A_augmented", "all"])
def test_prepare_validation_inputs_preserves_frozen_population_and_heldout_owners(tmp_path, empty_search):
    workspace = _validation_workspace(tmp_path, empty_search=empty_search)
    record = validation.prepare_validation_inputs(workspace["run_root"], workspace["output"])
    candidates = pd.read_parquet(record["outputs"]["candidates"])
    products = pd.read_parquet(record["outputs"]["searchable_products"])
    observations = pd.read_parquet(record["outputs"]["observations"])
    assert set(candidates.candidate_id) == {f"{fold}-{label}" for fold in "ABC" for label in ("observed", "unobserved")}
    assert candidates.groupby("fold").size().to_dict() == dict.fromkeys("ABC", 2)
    assert candidates.set_index("candidate_id").full_length_searchable.to_dict() == {
        f"{fold}-{label}": label == "observed" for fold in "ABC" for label in ("observed", "unobserved")
    }
    assert products.set_index("candidate_id").protein_id.to_dict() == {
        f"{fold}-observed": f"a|alphanovo_{fold}_observed" for fold in "ABC"
    }
    assert json.loads(candidates.set_index("candidate_id").loc["A-observed", "literal_sequences"]) == [
        "PEPTIDEK",
        "PEPTLDEK",
    ]
    assert len(observations) == (0 if empty_search == "all" else 6 - int(empty_search is not None))
    expected_searches = {f"crossfit_{fold}_{arm}" for fold in "ABC" for arm in ("standard", "augmented")} - (
        {empty_search} if empty_search else set()
    )
    assert set(observations.search_name) == (set() if empty_search == "all" else expected_searches)
    assert observations.accepted.all()
    assert observations.observation_id.is_unique
    for row in observations.itertuples():
        assert row.search_name == f"crossfit_{row.fold}_{row.arm}"
        assert row.run in workspace["folds"][row.fold]["heldout"]
        assert row.run not in workspace["folds"][row.fold]["discovery"]


def test_prepare_validation_inputs_rejects_an_observation_from_another_fold(validation_workspace):
    workspace = validation_workspace
    observations = pd.read_parquet(workspace["source"])
    observations.loc[observations.search_name.eq("crossfit_A_augmented"), "run"] = workspace["folds"]["B"]["heldout"][0]
    observations.to_parquet(workspace["source"], index=False)
    with pytest.raises(ValueError, match="another acquisition cohort"):
        validation.prepare_validation_inputs(workspace["run_root"], workspace["output"])


def test_preflight_preserves_disjoint_eight_four_folds(tmp_path):
    runs = [{"run": f"run{number}", "group": "Technical"} for number in range(12)]
    owners = {row["run"] for row in runs}
    folds = {}
    for index, fold in enumerate("ABC"):
        testing = {row["run"] for row in runs[index * 4 : (index + 1) * 4]}
        folds[fold] = {"discovery": sorted(owners - testing), "heldout": sorted(testing)}
    raw = {"runs": runs, "folds": folds}
    prepared = {
        "searches": [
            {
                "name": f"crossfit_{fold}_{mode}",
                "run_stems": split["heldout"],
                "settings": {"msfragger.chemistry": "fixed"},
            }
            for fold, split in folds.items()
            for mode in ("standard", "augmented")
        ]
    }
    record = validation._preflight(prepared, raw, {"inputs": ["/reference.faa"]}, tmp_path)
    assert record["settings"]["acceptance"] == REPORTED_PSM_ACCEPTANCE
    assert len(record["runs"]) == 12
    assert set().union(*(set(split["heldout"]) for split in record["folds"].values())) == owners
    assert all(len(split["discovery"]) == 8 and len(split["heldout"]) == 4 for split in record["folds"].values())
    folds["A"]["discovery"][0] = folds["A"]["heldout"][0]
    with pytest.raises(ValueError, match="eight/four split"):
        validation._preflight(prepared, raw, {"inputs": ["/reference.faa"]}, tmp_path)


@pytest.mark.parametrize(("memory_gb", "requested", "expected"), [(1, 8, 1), (2, 8, 2), (16, 4, 4)])
def test_assessment_workers_share_one_stage_pool_budget(memory_gb, requested, expected):
    memory_bytes = memory_gb * 1024**3
    plan = validation._worker_memory_plan(memory_bytes, requested, 2048)
    assert plan["workers"] == expected
    assert plan["pool_bytes_per_worker"] > 0
    assert (
        plan["coordinator_bytes"] + plan["workers"] * (plan["worker_base_bytes"] + plan["pool_bytes_per_worker"])
        <= memory_bytes
    )
    with pytest.raises(MemoryError, match="cannot fit"):
        validation._worker_memory_plan(256 * 1024**2, requested, 2048)
