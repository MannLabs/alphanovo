"""Read the standalone de novo benchmark settings."""

from pathlib import Path

import yaml


def read_settings(path: Path) -> dict:
    """Load required benchmark paths and inference settings.

    Parameters
    ----------
    path : pathlib.Path
        Benchmark YAML file.

    Returns
    -------
    dict
        Explicit paths and decoding settings.
    """
    settings = yaml.safe_load(path.read_text())
    assert isinstance(settings, dict)
    assert isinstance(settings["paths"], dict)
    assert isinstance(settings["inference"], dict)
    return settings
