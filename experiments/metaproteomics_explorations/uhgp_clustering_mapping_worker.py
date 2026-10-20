"""Run both complete-reference scans without importing native libraries in the index owner."""

import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from experiments.metaproteomics_explorations import uhgp_clustering_mapping as mapping
from experiments.metaproteomics_explorations.uhgp_clustering_mapping_state import CONFIG_ENV


def main(config_path: Path) -> None:
    """Retain the same clean pool and index across baseline and UHGP100 scans.

    Parameters
    ----------
    config_path : Path
        Frozen scan configuration binding both references and the query population.
    """
    if Path(os.environ[CONFIG_ENV]).resolve() != config_path.resolve():
        raise ValueError("Forkserver configuration differs from the coordinator configuration")
    config = json.loads(config_path.read_text())
    context = multiprocessing.get_context("forkserver")
    context.set_forkserver_preload(["experiments.metaproteomics_explorations.uhgp_clustering_mapping_preload"])
    result = {}
    with ProcessPoolExecutor(max_workers=config["workers"], mp_context=context) as pool:
        for source in ("baseline", "uhgp100"):
            found, record = mapping._scan(
                config["references"][source],
                source,
                config_path.parent,
                config["workers"],
                config["query_count"],
                pool,
            )
            result[source] = {"found": sorted(found), "record": record}
    mapping._json(config_path.parent / "RESULT.json", result)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
