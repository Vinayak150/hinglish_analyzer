"""
Tests for the two failure modes that cost real Colab time.

1. `verify_schema` used `load_dataset(dataset, split="train[:1]")`. That reads as
   "give me one row", but `datasets` is not lazy about it: it runs the full
   `download_and_prepare` and slices afterwards. On this corpus that is 83 shards
   (41.4 GB) plus an Arrow copy of comparable size. It died with
   `OSError: [Errno 28] No space left on device`, 68% through the Arrow
   conversion, 15 minutes in.

2. Nothing checked free disk before starting. The failure was fully predictable
   before the first byte moved.

Both are now contract-tested rather than trusted.
"""

from __future__ import annotations

import numpy as np
import pytest


# --------------------------------------------------------------------------- #
# Schema verification must not materialise the corpus
# --------------------------------------------------------------------------- #

class _FakeAudioSamples:
    def __init__(self, data, sample_rate):
        self.data = data
        self.sample_rate = sample_rate


class _FakeAudioDecoder:
    def __init__(self, n=98_560, sr=16_000):
        self._s = _FakeAudioSamples(np.zeros((1, n), dtype=np.float32), sr)

    def get_all_samples(self):
        return self._s


class _FakeIterableDataset:
    """Stands in for a streaming dataset: iterable, has .features, has no len()."""

    def __init__(self, row, features):
        self._row = row
        self.features = features

    def __iter__(self):
        yield self._row

    def __len__(self):
        raise TypeError("streaming datasets have no length")


ROW = {
    "audio": None,  # replaced per-test
    "id": "abc",
    "language": "hin",
    "dataset": "chirp3_1",
    "endpoint_bool": True,
    "midfiller": None,
    "endfiller": None,
    "synthetic": True,
    "spoken_text": None,
}


@pytest.fixture
def load_dataset_spy(monkeypatch):
    """Records every load_dataset call so the test can assert on how it was made."""
    calls = []

    def fake_load_dataset(*args, **kwargs):
        calls.append({"args": args, "kwargs": kwargs})
        row = dict(ROW, audio=_FakeAudioDecoder())
        return _FakeIterableDataset(row, {k: f"Value({k})" for k in row})

    import datasets

    monkeypatch.setattr(datasets, "load_dataset", fake_load_dataset)
    return calls


def test_verify_schema_uses_streaming(load_dataset_spy):
    from scripts.run_a1 import verify_schema

    report = verify_schema("pipecat-ai/smart-turn-data-v3.2-train", "train")

    assert len(load_dataset_spy) == 1
    kwargs = load_dataset_spy[0]["kwargs"]
    assert kwargs.get("streaming") is True, "schema check must stream"
    assert report["streaming"] is True


def test_verify_schema_never_passes_a_slice_spec(load_dataset_spy):
    """
    The exact regression. `split="train[:1]"` triggers download_and_prepare on the
    whole corpus; it must never appear again.
    """
    from scripts.run_a1 import verify_schema

    verify_schema("pipecat-ai/smart-turn-data-v3.2-train", "train")

    call = load_dataset_spy[0]
    split = call["kwargs"].get("split", "")
    assert "[" not in str(split), f"slice spec {split!r} would materialise the full dataset"
    assert "]" not in str(split)
    for a in call["args"]:
        assert "[:" not in str(a)


def test_verify_schema_reads_exactly_one_row(monkeypatch):
    """Iterating past the first row would pull further row groups for no reason."""
    consumed = {"n": 0}

    class CountingDataset(_FakeIterableDataset):
        def __iter__(self):
            for _ in range(1000):
                consumed["n"] += 1
                yield dict(ROW, audio=_FakeAudioDecoder())

    import datasets

    monkeypatch.setattr(datasets, "load_dataset",
                        lambda *a, **k: CountingDataset(None, {}))
    from scripts.run_a1 import verify_schema

    verify_schema("x/y", "train")
    assert consumed["n"] == 1


def test_verify_schema_fails_loudly_on_missing_columns(monkeypatch):
    import datasets

    incomplete = {k: v for k, v in ROW.items() if k != "endpoint_bool"}
    incomplete["audio"] = _FakeAudioDecoder()
    monkeypatch.setattr(datasets, "load_dataset",
                        lambda *a, **k: _FakeIterableDataset(incomplete, {}))
    from scripts.run_a1 import verify_schema

    with pytest.raises(SystemExit, match="schema mismatch"):
        verify_schema("x/y", "train")


def test_verify_schema_surfaces_the_audio_api(load_dataset_spy):
    from scripts.run_a1 import verify_schema

    report = verify_schema("x/y", "train")
    assert report["audio"]["api"] == "torchcodec.AudioDecoder"
    assert report["audio"]["sampling_rate"] == 16_000
    assert report["spoken_text_first_value"] is None


# --------------------------------------------------------------------------- #
# Disk preflight
# --------------------------------------------------------------------------- #

def test_feature_cache_estimate_matches_the_documented_rate():
    from training.preflight import feature_cache_gb

    # 80 mels x 800 frames x 2 bytes = 128 KB per row at 8 s.
    one_row_kb = feature_cache_gb(1, 8.0) * 1024 ** 2
    assert abs(one_row_kb - 125.0) < 0.1

    # The 50k dev sample at 1.25x oversample.
    assert 7.0 < feature_cache_gb(62_500, 8.0) < 8.0
    # The full corpus.
    assert 30.0 < feature_cache_gb(270_946, 8.0) < 34.0


def test_require_space_passes_when_there_is_room(monkeypatch, tmp_path):
    import training.preflight as pf

    monkeypatch.setattr(pf.shutil, "disk_usage",
                        lambda p: (100 * 1024**3, 20 * 1024**3, 80 * 1024**3))
    report = pf.require_space(10.0, tmp_path, headroom_gb=5.0, what="test")
    assert report["free_gb"] == pytest.approx(80.0)


def test_require_space_refuses_before_starting(monkeypatch, tmp_path):
    """
    The whole point: fail in one second, not 68% through an Arrow conversion after
    a 15-minute download.
    """
    import training.preflight as pf

    monkeypatch.setattr(pf.shutil, "disk_usage",
                        lambda p: (100 * 1024**3, 90 * 1024**3, 10 * 1024**3))
    with pytest.raises(SystemExit) as e:
        pf.require_space(85.0, tmp_path, headroom_gb=5.0, what="full corpus download")
    msg = str(e.value)
    assert "DISK PREFLIGHT FAILED" in msg
    assert "short by" in msg
    assert "rm -rf ~/.cache/huggingface" in msg, "the message must say how to recover"


def test_headroom_is_enforced(monkeypatch, tmp_path):
    """Filling the disk to the last byte fails later at torch.save instead."""
    import training.preflight as pf

    monkeypatch.setattr(pf.shutil, "disk_usage",
                        lambda p: (100 * 1024**3, 88 * 1024**3, 12 * 1024**3))
    with pytest.raises(SystemExit):
        pf.require_space(10.0, tmp_path, headroom_gb=5.0, what="test")


# --------------------------------------------------------------------------- #
# Manifest -> cache population mapping
# --------------------------------------------------------------------------- #

def _write_cache_meta(tmp_path, ids):
    import json

    (tmp_path / "meta.json").write_text(json.dumps({
        "n": len(ids), "context_seconds": 8.0, "n_frames": 800,
        "columns": {"id": ids, "duration": [1.0] * len(ids)},
    }))
    return tmp_path


def test_population_is_derived_from_ids_not_cache_index(tmp_path):
    """
    A --skip-cache preview manifest has cache_index = -1 throughout. Only the ids
    are the contract, so such a manifest must still be usable.
    """
    from scripts.run_a1 import _derive_population

    cache_ids = [f"id-{i}" for i in range(10)]
    _write_cache_meta(tmp_path, cache_ids)

    wanted = ["id-7", "id-2", "id-9"]  # deliberately out of cache order
    pop, missing, _ = _derive_population(tmp_path, wanted)
    assert not missing
    assert sorted(pop.tolist()) == [2, 7, 9]
    assert [cache_ids[i] for i in pop] == sorted(wanted)


def test_missing_manifest_ids_are_reported_not_silently_dropped(tmp_path):
    from scripts.run_a1 import _derive_population

    _write_cache_meta(tmp_path, ["id-0", "id-1"])
    pop, missing, _ = _derive_population(tmp_path, ["id-0", "id-99", "id-100"])
    assert len(pop) == 1
    assert missing == ["id-99", "id-100"]


def test_population_indices_are_unique_and_sorted(tmp_path):
    from scripts.run_a1 import _derive_population

    _write_cache_meta(tmp_path, [f"id-{i}" for i in range(50)])
    pop, _, _ = _derive_population(tmp_path, [f"id-{i}" for i in range(49, -1, -1)])
    assert list(pop) == sorted(set(pop.tolist()))
    assert len(pop) == 50
