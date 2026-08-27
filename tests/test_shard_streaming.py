"""
Regression tests for shard-bounded extraction.

The failure
-----------
    load_dataset(dataset, data_files={"train": [one_shard]}, split="train")

raised `NonMatchingSplitsSizesError`: expected 270,946 examples / 41.39 GB, got
3,265 / 497 MB. That is correct behaviour -- `download_and_prepare` verifies the
split it produced against the sizes recorded in the dataset card, and one shard
is not the published split. It is simply the wrong tool for reading a subset.

`streaming=True` prepares nothing, so there is no produced split to verify. The
check is not suppressed; it never applies. `verification_mode="no_checks"` would
silence the symptom while still writing the Arrow copy the design exists to avoid.

These tests build real parquet shards on disk and run the real code path --
streaming -> id filter -> audio decode -> feature extraction -> cache -- with no
network and no `datasets` Audio encoder.
"""

from __future__ import annotations

import io

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf

from training.data import CachedTurnDataset, build_cache_from_shards, stream_dataset

ROWS_PER_SHARD = 30
DURATION_S = 1.5


def _wav_bytes(rng, n_samples):
    buf = io.BytesIO()
    sf.write(buf, rng.standard_normal(n_samples).astype(np.float32) * 0.1, 16_000, format="WAV")
    return buf.getvalue()


@pytest.fixture(scope="module")
def shards(tmp_path_factory):
    """
    Two parquet shards using the on-disk layout `datasets` uses for an Audio
    column: struct<bytes, path>, where `path` is an archive-relative name that
    does not exist on this filesystem.
    """
    d = tmp_path_factory.mktemp("shards")
    rng = np.random.default_rng(0)
    paths, ids_by_shard = [], []
    for s in range(2):
        ids = [f"s{s}-{i:04d}" for i in range(ROWS_PER_SHARD)]
        ids_by_shard.append(ids)
        table = pa.table({
            "audio": pa.array(
                [{"bytes": _wav_bytes(rng, int(DURATION_S * 16_000)), "path": f"{i}.wav"}
                 for i in range(ROWS_PER_SHARD)],
                type=pa.struct([("bytes", pa.binary()), ("path", pa.string())]),
            ),
            "id": pa.array(ids),
            "language": pa.array(["hin" if i % 3 else "eng" for i in range(ROWS_PER_SHARD)]),
            "dataset": pa.array(["chirp3_1"] * ROWS_PER_SHARD),
            "endpoint_bool": pa.array([bool(i % 2) for i in range(ROWS_PER_SHARD)]),
            "midfiller": pa.array([None if i % 5 == 0 else bool(i % 3)
                                   for i in range(ROWS_PER_SHARD)], type=pa.bool_()),
            "endfiller": pa.array([None if i % 5 == 0 else bool(i % 7)
                                   for i in range(ROWS_PER_SHARD)], type=pa.bool_()),
            "synthetic": pa.array([True] * ROWS_PER_SHARD),
        })
        p = d / f"shard-{s:04d}.parquet"
        pq.write_table(table, p)
        paths.append(str(p))
    return paths, ids_by_shard


# --------------------------------------------------------------------------- #
# The regression
# --------------------------------------------------------------------------- #

def test_single_shard_is_consumable_without_split_size_error(shards, tmp_path):
    """The exact failure: one shard, no NonMatchingSplitsSizesError."""
    paths, ids_by_shard = shards
    keep = set(ids_by_shard[0][:10])
    cache = tmp_path / "cache"

    build_cache_from_shards("parquet", [paths[0]], cache, keep, context_seconds=2.0)

    ds = CachedTurnDataset(cache)
    assert len(ds) == 10
    assert set(ds.column("id")) == keep


def test_stream_dataset_never_materialises(shards):
    """A streaming view has no length -- proof that nothing was prepared."""
    paths, _ = shards
    stream = stream_dataset("parquet", "train", [paths[0]])
    with pytest.raises(TypeError):
        len(stream)
    first = next(iter(stream))
    assert "audio" in first and "id" in first


def test_shard_bounded_read_touches_only_the_given_shard(shards, tmp_path):
    """Ids from shard 1 must not appear when only shard 0 is supplied."""
    paths, ids_by_shard = shards
    keep = set(ids_by_shard[0][:5]) | set(ids_by_shard[1][:5])
    cache = tmp_path / "cache_one"

    build_cache_from_shards("parquet", [paths[0]], cache, keep, context_seconds=2.0)

    got = set(CachedTurnDataset(cache).column("id"))
    assert got == set(ids_by_shard[0][:5])
    assert not got & set(ids_by_shard[1]), "shard 1 was not supplied and must not appear"


def test_multiple_shards_can_be_supplied(shards, tmp_path):
    paths, ids_by_shard = shards
    keep = set(ids_by_shard[0][:5]) | set(ids_by_shard[1][:5])
    cache = tmp_path / "cache_two"

    build_cache_from_shards("parquet", paths, cache, keep, context_seconds=2.0)

    assert set(CachedTurnDataset(cache).column("id")) == keep


# --------------------------------------------------------------------------- #
# The path is preserved end to end
# --------------------------------------------------------------------------- #

def test_audio_decodes_and_features_are_extracted(shards, tmp_path):
    paths, ids_by_shard = shards
    keep = set(ids_by_shard[0][:8])
    cache = tmp_path / "cache_feat"

    build_cache_from_shards("parquet", [paths[0]], cache, keep, context_seconds=2.0)
    ds = CachedTurnDataset(cache)

    item = ds[0]
    assert tuple(item["input_features"].shape) == (80, 200), "80 mels x 2 s at 100 frames/s"
    assert np.isfinite(np.asarray(item["input_features"])).all()
    for d in ds.column("duration"):
        assert abs(d - DURATION_S) < 0.01


def test_nullable_filler_labels_survive(shards, tmp_path):
    """~21% of the real corpus has no filler annotation; it must not be lost."""
    paths, ids_by_shard = shards
    keep = set(ids_by_shard[0])
    cache = tmp_path / "cache_null"

    build_cache_from_shards("parquet", [paths[0]], cache, keep, context_seconds=2.0)
    ds = CachedTurnDataset(cache)

    assert any(v is None for v in ds.column("midfiller"))
    # -1 encodes "not annotated" for the masked auxiliary loss
    assert any(float(ds[i]["midfiller"]) == -1.0 for i in range(len(ds)))


def test_requested_ids_absent_from_the_shard_truncate_rather_than_pad(shards, tmp_path):
    """
    Zero-filled rows labelled with whatever came last would be worse than a short
    cache: the model would train on silence.
    """
    paths, ids_by_shard = shards
    keep = set(ids_by_shard[0][:5]) | {"does-not-exist-1", "does-not-exist-2"}
    cache = tmp_path / "cache_missing"

    build_cache_from_shards("parquet", [paths[0]], cache, keep, context_seconds=2.0)
    ds = CachedTurnDataset(cache)

    assert len(ds) == 5
    assert np.asarray(ds.features).shape[0] == 5, "the memmap must be trimmed, not padded"


def test_keep_ids_is_required(tmp_path):
    """Streaming has no length, so the cache size cannot be inferred."""
    with pytest.raises(ValueError, match="requires keep_ids"):
        build_cache_from_shards("parquet", ["x.parquet"], tmp_path / "c", None)


# --------------------------------------------------------------------------- #
# The compat-layer bug this surfaced
# --------------------------------------------------------------------------- #

def test_bytes_are_preferred_over_a_nonexistent_path():
    """
    An Audio column carries both `bytes` and a `path` like "0.wav" that points
    inside the original archive. Trying the path first turns a decodable row into
    LibsndfileError.
    """
    from training.audio_compat import decode_audio

    rng = np.random.default_rng(1)
    payload = _wav_bytes(rng, 16_000)
    arr, sr = decode_audio({"bytes": payload, "path": "/nonexistent/0.wav"})
    assert sr == 16_000
    assert arr.shape == (16_000,)


def test_path_is_still_used_when_there_are_no_bytes(tmp_path):
    from training.audio_compat import decode_audio

    rng = np.random.default_rng(2)
    p = tmp_path / "a.wav"
    sf.write(p, rng.standard_normal(8_000).astype(np.float32) * 0.1, 16_000)
    arr, sr = decode_audio({"bytes": None, "path": str(p)})
    assert sr == 16_000 and arr.shape == (8_000,)
