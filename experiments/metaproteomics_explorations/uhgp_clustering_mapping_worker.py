"""Scan the baseline and UHGP100 FASTAs with the same worker processes."""

import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from experiments.metaproteomics_explorations import uhgp_clustering_mapping as mapping


def main(config_path: Path) -> None:
    """Search both protein FASTAs with one shared peptide lookup.

    Parameters
    ----------
    config_path : Path
        JSON file specifying both protein FASTAs, peptide query file and worker count.
    """
    config = json.loads(config_path.read_text())
    context = multiprocessing.get_context("forkserver")
    context.set_forkserver_preload(["experiments.metaproteomics_explorations.uhgp_clustering_mapping_preload"])
    result = {}
    with ProcessPoolExecutor(max_workers=config["workers"], mp_context=context) as pool:
        for source in ("baseline", "uhgp100"):
            found, record = mapping._scan(source, config_path.parent, config, pool)
            result[source] = {"found": sorted(found), "record": record}
    mapping._json(config_path.parent / "RESULT.json", result)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
