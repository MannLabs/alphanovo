"""Verify native smoke outputs before submitting full studies."""

import json
from pathlib import Path
from types import SimpleNamespace

import lightning.pytorch as pl
import pytest
import torch
from omegaconf import OmegaConf

from alphanovo.runtime.mixins import SetupMixin
from experiments.ablations import run as runner


@pytest.fixture
def validation_csv(tmp_path):
    def write(destination=tmp_path, version=0):
        path = destination / f"csv/csv_logs/version_{version}/metrics.csv"
        path.parent.mkdir(parents=True)
        path.write_text("step,train/train_teacher_forcing_loss,val/valid_greedy_loss,val/pep_recall\n3,4.5,4.1,0.0\n")
        return path

    return write


@pytest.fixture
def smoke_output(tmp_path, validation_csv):
    folder = tmp_path / "checkpoints"
    folder.mkdir()
    torch.save({"global_step": 4}, folder / "last.ckpt")
    validation_csv()
    return tmp_path


def test_smoke_refuses_shared_data_output():
    with pytest.raises(ValueError, match="read-only"):
        runner.validate_output_root(Path("/dais/fs/scratch/mleb/alphanovo/metaptcm/smoke"))


def test_verifier_records_completed_training_and_decoded_validation(smoke_output):
    runner.verify_smoke(smoke_output)

    report = json.loads((smoke_output / "smoke-report.json").read_text())
    assert report["final_step"] == 4
    assert report["validation"][0]["val/valid_greedy_loss"] == 4.1
    assert report["validation"][0]["val/pep_recall"] == 0.0


@pytest.mark.parametrize("step", [0, 3, 5])
def test_verifier_rejects_incomplete_or_changed_budget(smoke_output, step):
    torch.save({"global_step": step}, smoke_output / "checkpoints/last.ckpt")

    with pytest.raises(RuntimeError, match="budget"):
        runner.verify_smoke(smoke_output)

    assert not (smoke_output / "smoke-report.json").exists()


def test_verifier_requires_a_native_checkpoint(smoke_output):
    (smoke_output / "checkpoints/last.ckpt").unlink()

    with pytest.raises(FileNotFoundError, match="checkpoint"):
        runner.verify_smoke(smoke_output)

    assert not (smoke_output / "smoke-report.json").exists()


def test_verifier_requires_decoded_validation_before_reporting_success(smoke_output):
    (smoke_output / "csv/csv_logs/version_0/metrics.csv").unlink()

    with pytest.raises(RuntimeError, match="one fresh"):
        runner.verify_smoke(smoke_output)

    assert not (smoke_output / "smoke-report.json").exists()


def test_verified_smoke_report_cannot_be_overwritten(smoke_output):
    runner.verify_smoke(smoke_output)
    report = smoke_output / "smoke-report.json"
    original = report.read_bytes()

    with pytest.raises(FileExistsError):
        runner.verify_smoke(smoke_output)

    assert report.read_bytes() == original


def test_validation_requires_exactly_one_fresh_run(tmp_path, validation_csv):
    with pytest.raises(RuntimeError, match="one fresh"):
        runner.validation_proof(tmp_path)
    validation_csv()
    evidence = runner.validation_proof(tmp_path)
    assert evidence[0]["val/valid_greedy_loss"] == 4.1
    validation_csv(version=1)
    with pytest.raises(RuntimeError, match="one fresh"):
        runner.validation_proof(tmp_path)


@pytest.mark.parametrize("bad_value", ["nan", "inf"])
def test_validation_rejects_nonfinite_training_loss(tmp_path, validation_csv, bad_value):
    path = validation_csv()
    path.write_text(path.read_text().replace("4.5", bad_value))
    with pytest.raises(RuntimeError, match="finite"):
        runner.validation_proof(tmp_path)


def test_validation_rejects_earlier_nonfinite_metrics(tmp_path, validation_csv):
    path = validation_csv()
    path.write_text(path.read_text().replace("3,4.5,4.1,0.0", "1,4.5,nan,nan\n3,4.5,4.1,0.0"))
    with pytest.raises(RuntimeError, match="nonfinite"):
        runner.validation_proof(tmp_path)


class _NativeCheckpointModule(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(1, 1)

    def training_step(self, batch, batch_idx):
        return self.layer(batch).square().mean()

    def validation_step(self, batch, batch_idx):
        self.log("val/pep_recall", self.layer(batch).mean().detach())

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.01)


def test_native_checkpoint_records_final_update_after_partial_epoch(tmp_path):
    config = OmegaConf.create(
        {
            "training": {
                "checkpoint": {
                    "model_save_folder_path": str(tmp_path / "checkpoints"),
                    "every_n_train_steps": 4,
                    "save_top_k": 1,
                    "save_on_train_epoch_end": True,
                }
            }
        }
    )
    callbacks = SetupMixin._create_checkpoint_callback(SimpleNamespace(config=config))
    model = _NativeCheckpointModule()
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_steps=4,
        max_epochs=2,
        accumulate_grad_batches=2,
        callbacks=callbacks,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        val_check_interval=4,
        limit_val_batches=1,
    )
    loader = torch.utils.data.DataLoader(torch.ones(10, 1), batch_size=1)
    trainer.fit(model, train_dataloaders=loader, val_dataloaders=loader)

    assert trainer.global_step == 4
    assert trainer.num_training_batches == 10
    assert runner.checkpoint_progress(tmp_path) == 4
    saved = torch.load(tmp_path / "checkpoints/last.ckpt", map_location="cpu", weights_only=False, mmap=True)
    assert saved["optimizer_states"]
    assert "alphanovo_training_session" not in saved
