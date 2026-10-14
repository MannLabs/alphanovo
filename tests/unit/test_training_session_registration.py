"""Register per-rank checkpoint restoration outside experiment presets."""

import pytest

from alphanovo.runtime.mixins import SetupMixin
from alphanovo.runtime.resume import TrainingSession


@pytest.mark.parametrize(
    ("dataset_type", "enabled", "expected"),
    [("streaming", False, 1), ("streaming", True, 1), ("in_memory", False, 0)],
)
def test_training_session_registration_without_ablation_config(minimal_config, dataset_type, enabled, expected):
    minimal_config.data.dataset_type = dataset_type
    minimal_config.training.session.enabled = enabled
    setup = SetupMixin()
    setup.config = minimal_config
    setup.callbacks = []

    setup._setup_callbacks()

    sessions = [callback for callback in setup.callbacks if isinstance(callback, TrainingSession)]
    assert len(sessions) == expected
    assert "ablation" not in minimal_config
