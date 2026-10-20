"""Held-out recovery preserves the scientific discovery/acquisition split."""

import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from alphanovo.utils.entrapment import REPORTED_PSM_ACCEPTANCE
from experiments.metaproteomics_explorations import figure5_search_results as native_reports
from experiments.metaproteomics_explorations import figure5_validation as validation
from experiments.metaproteomics_explorations import reinjection_index as index_io
from experiments.metaproteomics_explorations import reinjection_screen as screen
from experiments.metaproteomics_explorations import reinjection_search_space as search_space


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def _validation_reference(root: Path) -> tuple[Path, screen.ScreenSettings]:
    reference = root / "reference.faa"
    reference.write_text(">reference\nPEPTIDEK\n")
    index_root = root / "index"
    partition_dir = index_root / "partitioning"
    partition_dir.mkdir(parents=True)
    index_io.prepare_partitions(reference, partition_dir, 1)
    partitioning = partition_dir / "PARTITIONS.json"
    settings = screen.ScreenSettings()
    digest = json.loads((Path(__file__).parent / "test_data/msfragger_native_digest.json").read_text())
    digest.update(mass_lower=settings.min_mass, mass_upper=settings.max_mass)
    digest_path = root / "native_digest.json"
    _write_json(digest_path, digest)
    shard = index_root / "partitions/0"
    shard.mkdir(parents=True)
    database = shard / "reference.json"
    coverage = index_io.build_partition(partitioning, 0, database, settings, native_digest=digest_path)
    _write_json(
        shard / "COMPLETE.json",
        {
            "binding": {"partitioning": str(partitioning), "settings": asdict(settings), "shard": 0},
            "outputs": {"index": str(database)},
            "coverage": coverage,
        },
    )
    return index_io.merge_partitions(partitioning, index_root, settings), settings


def _validation_workspace(root: Path, *, empty_search: str | None = None) -> dict:
    """Build native reports; ``all`` makes every accepted table empty."""
    root.mkdir(parents=True, exist_ok=True)
    run_root, output = root / "native", root / "validation"
    reference_index, settings = _validation_reference(root)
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
        populations[fold] = {"retention": str(retention_path), "reference": str(reference_index)}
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
            pq.write_table(pa.Table.from_pylist(accepted, schema=native_reports.OBS_SCHEMA), accepted_path)
            observations.extend(accepted)
            receipt = report_dir / "COMPLETE.json"
            _write_json(
                receipt,
                {
                    "schema": native_reports.REPORT_SCHEMA,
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
    pq.write_table(pa.Table.from_pylist(observations, schema=native_reports.OBS_SCHEMA), source)
    _write_json(
        summary_path,
        {
            "schema": native_reports.RESULTS_SCHEMA,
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


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("foreign_receipt", "another search workspace"),
        ("summary_preparation", "another preparation or search scope"),
        ("receipt_preparation", "ownership, preparation or scientific policy"),
        ("receipt_search", "ownership, preparation or scientific policy"),
        ("receipt_runs", "ownership, preparation or scientific policy"),
        ("declared_count", "accepted PSM counts differ"),
        ("accepted_count", "accepted PSM counts differ"),
        ("summary_count", "accepted PSM counts differ"),
        ("wrong_run", "another acquisition cohort"),
    ],
)
def test_prepare_validation_inputs_rejects_foreign_owners_and_count_mismatches(validation_workspace, case, message):
    workspace = validation_workspace
    name = "crossfit_A_augmented"
    receipt_path = Path(workspace["receipts"][name])
    receipt = json.loads(receipt_path.read_text())
    summary_path = workspace["run_root"] / "reporting/summary/COMPLETE.json"
    summary = json.loads(summary_path.read_text())
    if case == "foreign_receipt":
        foreign = workspace["run_root"] / "foreign/COMPLETE.json"
        _write_json(foreign, receipt)
        summary["inputs"]["search_reports"][name] = str(foreign)
    elif case == "summary_preparation":
        summary["inputs"]["prepared"] = str(workspace["run_root"] / "foreign/PREPARED.json")
    elif case == "receipt_preparation":
        receipt["inputs"]["prepared"] = str(workspace["run_root"] / "foreign/PREPARED.json")
    elif case == "receipt_search":
        receipt["inputs"]["search_complete"] = str(
            workspace["run_root"] / "searches/crossfit_B_augmented/COMPLETE.json"
        )
    elif case == "receipt_runs":
        receipt["run_stems"] = workspace["folds"]["B"]["heldout"]
    elif case == "declared_count":
        receipt["counts"]["accepted_psms"] = 2
    elif case == "accepted_count":
        accepted_path = Path(receipt["outputs"]["accepted"])
        pq.write_table(pq.read_table(accepted_path).slice(0, 0), accepted_path)
    else:
        observations = pq.read_table(workspace["source"]).to_pandas()
        if case == "summary_count":
            observations = observations.loc[~observations.search_name.eq(name)]
        else:
            observations.loc[observations.search_name.eq(name), "run"] = workspace["folds"]["B"]["heldout"][0]
        pq.write_table(
            pa.Table.from_pandas(observations, schema=native_reports.OBS_SCHEMA, preserve_index=False),
            workspace["source"],
        )
    _write_json(receipt_path, receipt)
    _write_json(summary_path, summary)
    with pytest.raises(ValueError, match=message):
        validation.prepare_validation_inputs(workspace["run_root"], workspace["output"])
    assert not (workspace["output"] / "results/accepted/COMPLETE.json").exists()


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
