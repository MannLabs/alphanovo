from pathlib import Path

import pyarrow as pa
from pyarrow import ipc


def write_arrow_stream(path: Path, data: dict[str, list]) -> None:
    """Write a PyArrow table to an Arrow IPC stream file."""
    table = pa.Table.from_pydict(data)
    with path.open("wb") as handle, ipc.new_stream(handle, table.schema) as writer:
        writer.write_table(table)
