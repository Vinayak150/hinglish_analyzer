"""
Tests for the parallel metadata reader.

Background: the previous implementation used one
`pyarrow.dataset(...).to_table(columns=...)` call, which issues a range request
per column chunk per row group -- ~10,000 serialized HTTPS requests for this
corpus. It stalled for 17+ minutes with no output because the whole thing is a
single blocking C++ call.

These tests run against local parquet shards through a local fsspec filesystem,
so they exercise the real code path (fsspec file handle -> pyarrow) without the
network.
"""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from training.metadata_reader import (
    METADATA_COLUMNS,
    benchmark_shards,
    load_cached,
    read_metadata_parquet,
    read_shard,
    save_cache,
)

N_SHARDS = 6
ROWS_PER_SHARD = 500


@pytest.fixture(scope="module")
def shards(tmp_path_factory):
    """Corpus-shaped shards: tiny metadata columns plus one fat binary column."""
    d = tmp_path_factory.mktemp("shards")
    rng = np.random.default_rng(0)
    langs = ["eng", "spa", "hin", "mar", "ben"]
    sources = ["chirp3_1", "chirp3_2", "liva_1", "human_5"]
    paths = []
    for s in range(N_SHARDS):
        blob = rng.integers(0, 255, size=8_000, dtype=np.uint8).tobytes()
        table = pa.table({
            "audio": pa.array([blob] * ROWS_PER_SHARD, type=pa.binary()),
            "id": pa.array([f"{s:03d}-{i:06d}" for i in range(ROWS_PER_SHARD)]),
            "language": pa.array([langs[i % len(langs)] for i in range(ROWS_PER_SHARD)]),
            "dataset": pa.array([sources[i % len(sources)] for i in range(ROWS_PER_SHARD)]),
            "endpoint_bool": pa.array([bool(i % 2) for i in range(ROWS_PER_SHARD)]),
            "midfiller": pa.array([None if i % 5 == 0 else bool(i % 3)
                                   for i in range(ROWS_PER_SHARD)], type=pa.bool_()),
            "endfiller": pa.array([None if i % 5 == 0 else bool(i % 7)
                                   for i in range(ROWS_PER_SHARD)], type=pa.bool_()),
            "synthetic": pa.array([bool(i % 4) for i in range(ROWS_PER_SHARD)]),
        })
        p = d / f"shard-{s:04d}.parquet"
        pq.write_table(table, p, row_group_size=50)
        paths.append(str(p))
    return paths


@pytest.fixture(scope="module")
def local_fs():
    import fsspec

    return lambda: fsspec.filesystem("file")


def test_read_shard_projects_only_requested_columns(shards, local_fs):
    table = read_shard(shards[0], METADATA_COLUMNS, local_fs())
    assert table.num_rows == ROWS_PER_SHARD
    assert set(table.column_names) == set(METADATA_COLUMNS)
    assert "audio" not in table.column_names, "the fat column must never be read"


def test_parallel_read_returns_every_row(shards, local_fs):
    cols, timing = read_metadata_parquet(
        "local/test", METADATA_COLUMNS, workers=4, shards=shards,
        verbose=False, fs_factory=local_fs,
    )
    assert len(cols["id"]) == N_SHARDS * ROWS_PER_SHARD
    assert timing["rows"] == N_SHARDS * ROWS_PER_SHARD
    assert timing["shards"] == N_SHARDS
    assert set(cols) == set(METADATA_COLUMNS)


def test_row_order_is_shard_order_not_completion_order(shards, local_fs):
    """
    Reads finish out of order under a thread pool. If results were concatenated in
    completion order the row ordering would vary run to run, which would make the
    manifest non-reproducible even with a fixed seed.
    """
    a, _ = read_metadata_parquet("local/test", METADATA_COLUMNS, workers=4,
                                 shards=shards, verbose=False, fs_factory=local_fs)
    b, _ = read_metadata_parquet("local/test", METADATA_COLUMNS, workers=1,
                                 shards=shards, verbose=False, fs_factory=local_fs)
    assert a["id"] == b["id"], "row order must not depend on worker count"
    assert a["id"] == sorted(a["id"]), "ids were written in shard order"


def test_nulls_survive_the_round_trip(shards, local_fs):
    """midfiller/endfiller are NaN on ~21% of the real corpus; losing that would
    silently change what the multi-task experiment can test."""
    cols, _ = read_metadata_parquet("local/test", METADATA_COLUMNS, workers=2,
                                    shards=shards, verbose=False, fs_factory=local_fs)
    assert any(v is None for v in cols["midfiller"])
    assert any(v is None for v in cols["endfiller"])
    n_null = sum(1 for v in cols["midfiller"] if v is None)
    assert n_null == N_SHARDS * (ROWS_PER_SHARD // 5)


def test_benchmark_scales_and_projects(shards, local_fs):
    summary = benchmark_shards("local/test", shard_counts=[1, 3, 6], workers=4,
                               verbose=False, shards=shards, fs_factory=local_fs)
    assert [m["shards"] for m in summary["measurements"]] == [1, 3, 6]
    assert summary["measurements"][-1]["rows"] == 6 * ROWS_PER_SHARD
    assert summary["total_shards"] == N_SHARDS
    assert summary["projected_full_seconds"] > 0


def test_cache_round_trip(shards, local_fs, tmp_path):
    cols, _ = read_metadata_parquet("local/test", METADATA_COLUMNS, workers=2,
                                    shards=shards, verbose=False, fs_factory=local_fs)
    p = tmp_path / "meta.parquet"
    save_cache(p, cols)
    back = load_cached(p, METADATA_COLUMNS)
    assert back is not None
    assert back["id"] == cols["id"]
    assert back["midfiller"] == cols["midfiller"]


def test_cache_miss_on_missing_column(tmp_path):
    p = tmp_path / "partial.parquet"
    save_cache(p, {"id": ["a", "b"], "language": ["eng", "hin"]})
    assert load_cached(p, METADATA_COLUMNS) is None, "a partial cache must be treated as a miss"


def test_row_count_mismatch_is_fatal(monkeypatch, shards, local_fs):
    """
    A truncated metadata read would produce a manifest that looks fine and is
    wrong. It must raise, not warn.
    """
    import training.metadata_reader as mr

    monkeypatch.setitem(mr.EXPECTED_ROWS, "local/test", 999_999)
    monkeypatch.setattr(mr, "list_shards", lambda d: ["fake"])
    monkeypatch.setattr(mr, "read_metadata_parquet",
                        lambda *a, **k: (
                            {c: ["x"] for c in METADATA_COLUMNS}, {"backend": "stub"}))
    with pytest.raises(RuntimeError, match="Refusing to sample from a partial read"):
        mr.read_metadata("local/test", cache_dir=None, verbose=False)
