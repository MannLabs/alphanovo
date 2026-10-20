"""Complete original-member joins preserve conflicts and empty typed outputs."""

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.metaproteomics_explorations import uhgp_clustering_links as links


@pytest.mark.parametrize("cached", [True, False])
def test_release_membership_join_retains_distinct_originals_and_conflicts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, cached: bool
) -> None:
    if not cached:
        monkeypatch.setattr(links, "_membership_lookup", lambda *_args: None)
    eligible, hits = tmp_path / "eligible.parquet", tmp_path / "hits.parquet"
    pd.DataFrame({"norm": ["N"]}).to_parquet(eligible, index=False)
    pd.DataFrame({"norm": ["N"] * 4 + ["EXCLUDED"], "protein_id": ["u1", "u2", "u3", "u4", None]}).to_parquet(
        hits, index=False
    )
    membership100, membership90 = tmp_path / "uhgp100.tsv", tmp_path / "uhgp90.tsv"
    membership100.write_text("u1\tu1\nu1\ta\nu1\ta\nu2\tu2\nu2\tb\nu3\tc\nu3\tc\n")
    membership90.write_text("r1\tu1\nr2\ta\nr3\ta\nr3\ta\nr4\tu2\nr5\tc\n")
    audits = [{"membership_path": str(path)} for path in (membership90, membership100)]
    count = links._join_membership_tables(
        audits=audits, eligible=eligible, hits=hits, output=tmp_path, memory_bytes=1024**2
    )
    assert count["queries"] == 4
    coverage = pd.read_parquet(tmp_path / "coverage.parquet").set_index("member_id")
    assert coverage.loc["u1", "status"] == "complete"
    assert coverage.loc["u1", "original_members"] == 2
    assert coverage.loc["u1", "representative_links"] == 3
    assert coverage.loc["u2", "status"] == "incomplete_original_member_join"
    assert coverage.loc["u3", "status"] == "missing_uhgp100_self_membership"
    assert coverage.loc["u4", "status"] == "missing_uhgp100_membership"
    conflicts = pd.read_parquet(tmp_path / "conflicts.parquet")
    assert conflicts.to_dict("records") == [{"original_member_id": "a", "representative_count": 2}]
    assert len(pd.read_parquet(tmp_path / "links.parquet")) == 5


def test_empty_membership_queries_export_typed_empty_tables(tmp_path: Path) -> None:
    eligible, hits = tmp_path / "eligible.parquet", tmp_path / "hits.parquet"
    pq.write_table(pa.Table.from_arrays([pa.array([], type=pa.string())], names=["norm"]), eligible)
    pd.DataFrame({"norm": ["N"], "protein_id": ["u1"]}).to_parquet(hits, index=False)
    membership = tmp_path / "membership.tsv"
    membership.write_text("u1\tu1\n")
    count = links._join_membership_tables(
        audits=[{"membership_path": str(membership)}] * 2,
        eligible=eligible,
        hits=hits,
        output=tmp_path,
        memory_bytes=1024**2,
    )
    assert count["queries"] == 0
    assert pq.read_table(tmp_path / "links.parquet").num_rows == 0
    assert pq.read_schema(tmp_path / "coverage.parquet").field("original_members").type == pa.int64()
