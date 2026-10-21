"""DDA stage dependencies, required inputs and peptide-spectrum match counts."""

import csv
from types import SimpleNamespace

import pytest

from alphanovo.cli import dda_search


@pytest.fixture
def pipeline_config(hydra_config, tmp_path):
    config = hydra_config(config_name="dda_search")
    hdf_dir = tmp_path / "hdf"
    hdf_dir.mkdir()
    for name in ("first.hdf", "second.hdf"):
        (hdf_dir / name).write_bytes(b"HDF fixture")
    inputs = {}
    for name in ("checkpoint", "reference", "acquisition.mzML", "fragpipe", "msfragger", "philosopher", "workflow"):
        path = tmp_path / name
        path.write_text("fixture\n")
        inputs[name] = path
    config.paths.checkpoint = str(inputs["checkpoint"])
    config.paths.hdf_dir = str(hdf_dir)
    config.paths.reference_fastas = [str(inputs["reference"])]
    config.paths.dda_files = [str(inputs["acquisition.mzML"])]
    config.paths.output_dir = str(tmp_path / "output")
    for name in ("fragpipe", "msfragger", "philosopher"):
        config.tools[name] = str(inputs[name])
    config.msfragger.workflow_template = str(inputs["workflow"])
    return config


@pytest.mark.parametrize(
    ("first", "only", "expected"),
    [
        ("inference", None, ("inference", "extend_fasta", "search", "analysis")),
        ("extend_fasta", None, ("extend_fasta", "search", "analysis")),
        ("search", None, ("search", "analysis")),
        ("inference", "search", ("search",)),
    ],
)
def test_selected_stages_preserve_execution_order(pipeline_config, first, only, expected):
    pipeline_config.workflow.from_stage = first
    pipeline_config.workflow.only_stage = only
    assert tuple(dda_search.select_steps(pipeline_config)) == expected


def test_conflicting_stage_selectors_fail(pipeline_config):
    pipeline_config.workflow.from_stage = "search"
    pipeline_config.workflow.only_stage = "analysis"
    with pytest.raises(ValueError, match="cannot both select"):
        dda_search.select_steps(pipeline_config)


def test_submit_pipeline_chains_whole_inference_array_to_search_and_analysis(pipeline_config, tmp_path, monkeypatch):
    calls = []

    def executor(launcher, dependencies):
        job_id = str(101 + len(calls))
        record = {"name": launcher.name, "dependencies": dependencies}
        calls.append(record)

        def array(function, configs, repositories, inputs):
            record["function"], record["inputs"] = function, inputs
            return [SimpleNamespace(job_id=f"{job_id}_{number}") for number in range(len(inputs))]

        def submit(function, *arguments):
            record["function"], record["arguments"] = function, arguments
            return SimpleNamespace(job_id=job_id)

        return SimpleNamespace(map_array=array, submit=submit)

    monkeypatch.setattr(dda_search, "submitit_executor", executor)
    jobs = dda_search.submit_dda_search_pipeline(pipeline_config, tmp_path)
    assert jobs == {"inference": "101", "extend_fasta": "102", "search": "103", "analysis": "104"}
    assert [call["dependencies"] for call in calls] == [(), ("101",), ("102",), ("103",)]
    assert [call["function"] for call in calls] == [
        dda_search.run_inference_job,
        dda_search.run_extend_fasta_job,
        dda_search._run_search_job,
        dda_search._run_analysis_job,
    ]
    assert [path.name for path in calls[0]["inputs"]] == ["first.hdf", "second.hdf"]
    assert calls[2]["arguments"][1] == [tmp_path / "acquisition.mzML"]


def test_search_restart_requires_extended_fasta_but_full_pipeline_does_not(pipeline_config):
    steps = dda_search.select_steps(pipeline_config)
    hdf_files, acquisitions = dda_search.validate_selected_steps(pipeline_config, steps)
    assert len(hdf_files) == 2
    assert len(acquisitions) == 1
    pipeline_config.workflow.from_stage = "search"
    with pytest.raises(FileNotFoundError, match=r"extended\.fasta"):
        dda_search.validate_selected_steps(pipeline_config, dda_search.select_steps(pipeline_config))


def test_report_counts_accepted_target_psms_and_shared_alphanovo_assignments(tmp_path):
    search = tmp_path / "search" / "dda"
    search.mkdir(parents=True)
    fields = ("Peptide", "Probability", "Protein", "Mapped Proteins")
    matches = [
        ("PEPTIDEIK", "0.99", "reference", ""),
        ("PEPTIDELK", "0.999", "a|alphanovo_1", ""),
        ("PEPTIDELK", "0.99", "reference", "a|alphanovo_1"),
        ("DECOYPEPTIDEK", "1", "rev_reference", ""),
        ("LOWERPEPTIDEK", "0.989", "a|alphanovo_2", ""),
        ("INVALIDPEPTIDEK", "nan", "reference", ""),
    ]
    with (search / "psm.tsv").open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(fields)
        writer.writerows(matches)
    destination = tmp_path / "dda_search_report.txt"
    dda_search.analyze_dda_reports(search.parent, destination)
    report = destination.read_text()
    assert "Accepted target PSMs (reported probability >= 0.99): 3" in report
    assert "Distinct peptide sequences (I/L equivalent): 1" in report
    assert "AlphaNovo-assigned PSMs (including shared reference assignments): 2" in report
    assert "Distinct AlphaNovo-assigned peptide sequences (I/L equivalent): 1" in report


@pytest.mark.parametrize("missing_input", ["predictions", "unique_stems"])
def test_restart_rejects_missing_predictions_and_colliding_acquisitions(pipeline_config, tmp_path, missing_input):
    if missing_input == "predictions":
        pipeline_config.workflow.from_stage = "extend_fasta"
        pipeline_config.paths.predictions = [str(tmp_path / "missing*_predictions.csv")]
        exception, message = FileNotFoundError, "No prediction CSV"
    else:
        pipeline_config.workflow.from_stage = "search"
        second = tmp_path / "acquisition.raw"
        second.write_text("fixture acquisition")
        pipeline_config.paths.dda_files.append(str(second))
        exception, message = ValueError, "stems must be unique"
    with pytest.raises(exception, match=message):
        dda_search.validate_selected_steps(pipeline_config, dda_search.select_steps(pipeline_config))
