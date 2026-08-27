"""
Tests for the stratified development sampler.

The dev sample is the foundation every later comparison rests on. A quietly
skewed sample would not crash anything -- it would produce plausible numbers that
describe one parquet shard instead of the corpus. So these tests check three
things: that the sample preserves the corpus, that it is reproducible, and that
the sanity checks actually fail when they should.
"""

from __future__ import annotations

import numpy as np
import pytest

from scripts.build_dev_sample import build_columns, stratum_keys, subset
from scripts.make_synthetic_metadata import build as build_metadata
from training.sampling import (
    METADATA_DIMS,
    PROTECTED_LANGUAGES,
    CheckThresholds,
    compare,
    distribution,
    duration_bucket,
    filler_annotated,
    largest_remainder_allocation,
    sanity_checks,
    stable_order_key,
    stratified_sample,
)

SEED = 42
DIMS = ["endpoint_bool", "language", "synthetic", "dataset", "filler_annotated"]


@pytest.fixture(scope="module")
def corpus():
    """Corpus-shaped fake metadata: real marginals, real skew, real correlations."""
    return build_columns(build_metadata(40_000, seed=7))


def draw(corpus, target, seed=SEED, floors=None):
    keys = stratum_keys(corpus, list(METADATA_DIMS))
    return stratified_sample(
        corpus["id"], keys, target, seed, floors, language_of_stratum=lambda k: k[1]
    )


# --------------------------------------------------------------------------- #
# Allocation
# --------------------------------------------------------------------------- #

def test_largest_remainder_sums_exactly_to_target():
    sizes = {"a": 1000, "b": 333, "c": 7, "d": 1}
    for target in (10, 137, 500, 1340):
        alloc = largest_remainder_allocation(sizes, target)
        assert sum(alloc.values()) == min(target, sum(sizes.values()))


def test_allocation_never_exceeds_stratum_size():
    sizes = {"tiny": 3, "big": 10_000}
    alloc = largest_remainder_allocation(sizes, 5000)
    assert alloc["tiny"] <= 3


def test_allocation_is_order_independent():
    """Dict iteration order must not change the result -- ties break on the key."""
    a = largest_remainder_allocation({"x": 100, "y": 100, "z": 100}, 50)
    b = largest_remainder_allocation({"z": 100, "y": 100, "x": 100}, 50)
    assert a == b


# --------------------------------------------------------------------------- #
# Determinism
# --------------------------------------------------------------------------- #

def test_same_seed_gives_identical_sample(corpus):
    a = draw(corpus, 4000)
    b = draw(corpus, 4000)
    assert np.array_equal(a.indices, b.indices)


def test_different_seed_gives_different_sample(corpus):
    a = draw(corpus, 4000, seed=1)
    b = draw(corpus, 4000, seed=2)
    assert not np.array_equal(a.indices, b.indices)
    # ...but the same size and the same strata coverage
    assert len(a.indices) == len(b.indices)


def test_sample_is_independent_of_row_order(corpus):
    """
    The corpus arrives as 83 shards written per source. If the sample depended on
    concatenation order, re-downloading or re-sharding would silently change it.
    """
    n = len(corpus["id"])
    perm = np.random.default_rng(0).permutation(n)
    shuffled = subset(corpus, perm)

    a = draw(corpus, 3000)
    b = draw(shuffled, 3000)
    assert {corpus["id"][i] for i in a.indices} == {shuffled["id"][i] for i in b.indices}


def test_order_key_depends_on_both_id_and_seed():
    assert stable_order_key("abc", 1) != stable_order_key("abc", 2)
    assert stable_order_key("abc", 1) != stable_order_key("abd", 1)
    assert stable_order_key("abc", 1) == stable_order_key("abc", 1)


# --------------------------------------------------------------------------- #
# Distribution preservation
# --------------------------------------------------------------------------- #

def test_sample_preserves_every_required_dimension(corpus):
    res = draw(corpus, 8000)
    dev = subset(corpus, res.indices)
    dims = ["endpoint_bool", "language", "synthetic", "dataset", "midfiller",
            "endfiller", "filler_annotated"]
    cmp_table = compare(distribution(corpus, dims), distribution(dev, dims), dims)

    checks = sanity_checks(cmp_table, CheckThresholds())
    assert checks["passed"], checks["failures"]

    # Tighter than the shipped thresholds: proportional allocation on a corpus
    # this size should land well inside them.
    for row in cmp_table["endpoint_bool"]:
        assert abs(row["abs_deviation_pp"]) < 0.5
    for row in cmp_table["language"]:
        if row["full_frac"] >= 0.01:
            assert abs(row["abs_deviation_pp"]) < 0.5


def test_protected_languages_are_present_and_proportional(corpus):
    res = draw(corpus, 8000, floors={l: 100 for l in PROTECTED_LANGUAGES})
    dev = subset(corpus, res.indices)
    full_d = distribution(corpus, ["language"])
    dev_d = distribution(dev, ["language"])
    for lang in PROTECTED_LANGUAGES:
        assert lang in dev_d["language"], f"{lang} missing from the sample"
        assert abs(dev_d["language"][lang]["frac"] - full_d["language"][lang]["frac"]) < 0.005


def test_low_power_indic_warns_but_does_not_fail(corpus):
    """
    At a smoke-sized target, Hindi's correct proportional share is a few dozen
    rows. That is low statistical power, not a sampling bug, and must not abort
    the run -- this test exists because the first version of the check did.
    """
    res = draw(corpus, 1500)
    dev = subset(corpus, res.indices)
    cmp_table = compare(distribution(corpus, ["language"]),
                        distribution(dev, ["language"]), ["language"])
    checks = sanity_checks(cmp_table, CheckThresholds())
    assert checks["passed"], checks["failures"]
    assert any(w["check"] == "protected_language_power" for w in checks["warnings"])


def test_protected_floor_binds_and_is_reported_when_target_is_small(corpus):
    """
    A floor that binds has distorted the distribution it was meant to preserve.
    That must be recorded, not silently absorbed.

    Floors sized at a sane fraction of the target: 3 x 60 = 180 of 1,000 (18%),
    well under the over-demand guard, so they bind without being clamped.
    """
    res = draw(corpus, 1000, floors={l: 60 for l in PROTECTED_LANGUAGES})
    assert res.floor_info["bound"], "floor should bind at this target"
    assert res.floor_info["clamped"] is None, "these floors are modest enough to apply as asked"
    dev = subset(corpus, res.indices)
    counts = distribution(dev, ["language"])["language"]
    for lang in res.floor_info["bound"]:
        assert counts.get(lang, {"n": 0})["n"] >= 50


def test_floors_totalling_the_whole_target_are_clamped(corpus):
    """
    3 x 200 from a 600-row sample is 100% of the target -- the exact pathology that
    produced hin/mar/ben=800 and eng=17 on the real smoke run.
    """
    res = draw(corpus, 600, floors={l: 200 for l in PROTECTED_LANGUAGES})
    assert res.floor_info["clamped"] is not None
    dev = subset(corpus, res.indices)
    counts = distribution(dev, ["language"])["language"]
    assert counts.get("eng", {"n": 0})["n"] > 50, "the majority language must survive"


def test_filler_annotation_availability_is_preserved(corpus):
    """
    ~20% of rows carry no filler labels, and that mask is a per-source property.
    Losing them would change what the multi-task experiment can test at all.
    """
    res = draw(corpus, 6000)
    dev = subset(corpus, res.indices)
    full_frac = distribution(corpus, ["filler_annotated"])["filler_annotated"]["unannotated"]["frac"]
    dev_frac = distribution(dev, ["filler_annotated"])["filler_annotated"]["unannotated"]["frac"]
    assert abs(dev_frac - full_frac) < 0.01


def test_rare_source_survives(corpus):
    """`human_convcollector_1` is the closest thing to real conversation and is tiny."""
    res = draw(corpus, 8000)
    dev = subset(corpus, res.indices)
    counts = distribution(dev, ["dataset"])["dataset"]
    assert counts.get("human_convcollector_1", {"n": 0})["n"] > 0


def test_target_is_hit_exactly(corpus):
    for target in (500, 4000, 12345):
        assert len(draw(corpus, target).indices) == target


# --------------------------------------------------------------------------- #
# Duration (stage B)
# --------------------------------------------------------------------------- #

def test_stage_b_preserves_duration_buckets(corpus):
    """
    Stage B adds duration_bucket to the stratum key once features are cached.
    Simulated here with durations drawn to match the corpus's reported shape
    (mean 7.6 s, median 7.1 s, long right tail).
    """
    rng = np.random.default_rng(3)
    n = len(corpus["id"])
    durations = np.clip(rng.gamma(5.3, 1.44, n), 0.36, 32.6)

    stage_a = dict(corpus)
    stage_a["duration"] = durations.tolist()
    stage_a["duration_bucket"] = [duration_bucket(d) for d in durations]

    keys_b = stratum_keys(stage_a, list(METADATA_DIMS) + ["duration_bucket"])
    res = stratified_sample(stage_a["id"], keys_b, 8000, SEED,
                            language_of_stratum=lambda k: k[1])
    dev = subset(stage_a, res.indices)

    dims = ["duration_bucket", "language", "endpoint_bool"]
    cmp_table = compare(distribution(stage_a, dims), distribution(dev, dims), dims)
    for row in cmp_table["duration_bucket"]:
        assert abs(row["abs_deviation_pp"]) < 1.0, row

    # The >8s bucket is the front-truncated regime and must not be lost.
    dev_buckets = distribution(dev, ["duration_bucket"])["duration_bucket"]
    assert dev_buckets.get(">8s", {"n": 0})["n"] > 0


def test_duration_bucket_edges():
    assert duration_bucket(0.5) == "0-2s"
    assert duration_bucket(7.99) == "6-8s"
    assert duration_bucket(8.0) == ">8s"      # the context-window boundary
    assert duration_bucket(30.0) == ">8s"
    assert duration_bucket(None) == "unknown"


def test_filler_annotated_helper():
    assert filler_annotated(None, None) == "unannotated"
    assert filler_annotated(True, None) == "annotated"
    assert filler_annotated(False, False) == "annotated"


# --------------------------------------------------------------------------- #
# The checks must actually fail
# --------------------------------------------------------------------------- #

def test_checks_fail_on_first_n_style_sample(corpus):
    """
    The bug this whole module exists to prevent. Taking the first N rows of a
    source-ordered corpus must be caught, not silently accepted.
    """
    order = np.argsort([str(d) for d in corpus["dataset"]], kind="stable")
    first_n = subset(corpus, order[:8000])

    dims = ["endpoint_bool", "language", "synthetic", "dataset", "filler_annotated"]
    cmp_table = compare(distribution(corpus, dims), distribution(first_n, dims), dims)
    checks = sanity_checks(cmp_table, CheckThresholds())

    assert not checks["passed"], "a source-ordered first-N slice must fail the checks"
    assert any("dataset" in f["check"] or "filler" in f["check"] for f in checks["failures"])


def test_checks_fail_on_dropped_indic_languages(corpus):
    keep = [i for i, l in enumerate(corpus["language"]) if l not in PROTECTED_LANGUAGES]
    dev = subset(corpus, np.asarray(keep[:8000]))
    cmp_table = compare(distribution(corpus, ["language"]), distribution(dev, ["language"]), ["language"])
    checks = sanity_checks(cmp_table, CheckThresholds())
    assert not checks["passed"]
    assert any(f["check"] == "protected_language" for f in checks["failures"])


def test_checks_fail_on_label_imbalance(corpus):
    complete = [i for i, v in enumerate(corpus["endpoint_bool"]) if v]
    dev = subset(corpus, np.asarray(complete[:5000]))  # 100% complete
    cmp_table = compare(distribution(corpus, ["endpoint_bool"]),
                        distribution(dev, ["endpoint_bool"]), ["endpoint_bool"])
    checks = sanity_checks(cmp_table, CheckThresholds())
    assert not checks["passed"]
    assert any(f["check"] == "endpoint_balance" for f in checks["failures"])


def test_checks_fail_when_synthetic_mix_shifts(corpus):
    human = [i for i, v in enumerate(corpus["synthetic"]) if not v]
    dev = subset(corpus, np.asarray(human))
    cmp_table = compare(distribution(corpus, ["synthetic"]),
                        distribution(dev, ["synthetic"]), ["synthetic"])
    checks = sanity_checks(cmp_table, CheckThresholds())
    assert not checks["passed"]
    assert any(f["check"] == "synthetic_distribution" for f in checks["failures"])


def test_checks_pass_on_a_proper_sample(corpus):
    res = draw(corpus, 8000)
    dev = subset(corpus, res.indices)
    dims = ["endpoint_bool", "language", "synthetic", "dataset", "filler_annotated"]
    cmp_table = compare(distribution(corpus, dims), distribution(dev, dims), dims)
    assert sanity_checks(cmp_table, CheckThresholds())["passed"]


# --------------------------------------------------------------------------- #
# Traceability
# --------------------------------------------------------------------------- #

def test_every_selected_row_keeps_its_original_id(corpus):
    res = draw(corpus, 3000)
    dev = subset(corpus, res.indices)
    assert len(set(dev["id"])) == len(dev["id"]), "ids must be unique"
    assert set(dev["id"]).issubset(set(corpus["id"])), "ids must exist in the corpus"
    for pos, i in enumerate(res.indices):
        assert dev["id"][pos] == corpus["id"][i]


# --------------------------------------------------------------------------- #
# Audio API compatibility
# --------------------------------------------------------------------------- #

class _FakeAudioSamples:
    """Mimics torchcodec._frame.AudioSamples: `.data` is (channels, samples)."""

    def __init__(self, data, sample_rate):
        self.data = data
        self.sample_rate = sample_rate


class _FakeAudioDecoder:
    """Mimics datasets.features._torchcodec.AudioDecoder -- no __getitem__, no keys()."""

    def __init__(self, data, sample_rate=16000):
        self._samples = _FakeAudioSamples(data, sample_rate)

    def get_all_samples(self):
        return self._samples


def test_decode_audio_handles_torchcodec_decoder():
    """
    The Colab environment returns AudioDecoder objects, not dicts. Code written
    against the dict API raises per row, deep inside a cache build, after the
    corpus has already been streamed.
    """
    from training.audio_compat import decode_audio

    data = np.random.randn(1, 98_560).astype(np.float32)  # the observed shape
    arr, sr = decode_audio(_FakeAudioDecoder(data, 16_000))
    assert sr == 16_000
    assert arr.ndim == 1 and arr.shape[0] == 98_560
    assert arr.dtype == np.float32
    assert abs(arr.size / sr - 6.16) < 0.01


def test_decode_audio_handles_legacy_dict():
    from training.audio_compat import decode_audio

    arr, sr = decode_audio({"array": np.random.randn(16_000), "sampling_rate": 16_000})
    assert sr == 16_000 and arr.shape == (16_000,) and arr.dtype == np.float32


def test_decode_audio_downmixes_stereo_rather_than_dropping_a_channel():
    from training.audio_compat import decode_audio

    left = np.ones((1, 100), dtype=np.float32)
    right = np.full((1, 100), 3.0, dtype=np.float32)
    arr, _ = decode_audio(_FakeAudioDecoder(np.concatenate([left, right], axis=0)))
    assert arr.shape == (100,)
    assert np.allclose(arr, 2.0), "stereo must be averaged, not truncated to channel 0"


def test_decode_audio_handles_torch_tensors():
    import torch as _t

    from training.audio_compat import decode_audio

    arr, sr = decode_audio(_FakeAudioDecoder(_t.randn(1, 4000), 16_000))
    assert isinstance(arr, np.ndarray) and arr.shape == (4000,)


def test_decode_audio_rejects_unknown_objects():
    from training.audio_compat import decode_audio

    with pytest.raises(TypeError):
        decode_audio(object())


def test_audio_info_reports_which_api_was_used():
    from training.audio_compat import audio_info

    info = audio_info(_FakeAudioDecoder(np.zeros((1, 32_000), dtype=np.float32)))
    assert info["api"] == "torchcodec.AudioDecoder"
    assert info["duration_s"] == 2.0
    assert audio_info({"array": np.zeros(16_000), "sampling_rate": 16_000})["api"] == "datasets dict"
