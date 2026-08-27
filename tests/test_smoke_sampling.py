"""
Tests for the pipeline-smoke sampling path.

The failure these exist to prevent
----------------------------------
A smoke run drew from a 2,460-row single-shard population with a 1,875-row target
and an 800-row protected-language floor on each of hin/mar/ben. The floors
demanded 2,400 rows -- more than the entire sample. The mechanism raised each
protected language to 800 and reclaimed the difference from everything else,
producing:

    hin 800, mar 800, ben 800, eng 17

out of a corpus where English is 24%. Stage B duration refinement then compounded
the endpoint/synthetic/filler distortion.

A smoke sample has no statistical job -- it verifies HF streaming -> AudioDecoder
-> preprocessing -> cache -> Whisper -> GPU training -> validation -> artifact
writing. So it needs neither floors nor stage B.
"""

from __future__ import annotations

import numpy as np
import pytest

from training.sampling import (
    PROTECTED_LANGUAGES,
    CheckThresholds,
    apply_protected_floors,
    compare,
    distribution,
    largest_remainder_allocation,
    sanity_checks,
    stratified_sample,
)

SEED = 42


def shard_population(n=2460, seed=0):
    """A single shard's worth of rows, English-dominant like the real corpus."""
    rng = np.random.default_rng(seed)
    langs = (["eng"] * 1400 + ["hin"] * 300 + ["mar"] * 260 + ["ben"] * 300 + ["spa"] * 200)
    rng.shuffle(langs)
    langs = langs[:n]
    ids = [f"id-{i}" for i in range(len(langs))]
    keys = [(str(bool(i % 2)), langs[i], "True", "chirp3_1", "annotated")
            for i in range(len(langs))]
    return ids, keys, langs


def lang_counts(keys, indices):
    return distribution({"language": [keys[i][1] for i in indices]}, ["language"])["language"]


# --------------------------------------------------------------------------- #
# The regression
# --------------------------------------------------------------------------- #

def test_smoke_without_floors_keeps_the_majority_language():
    """No floors -> proportional. English must keep roughly its population share."""
    ids, keys, langs = shard_population()
    res = stratified_sample(ids, keys, 1500, SEED, protected_floors=None,
                            language_of_stratum=lambda k: k[1])
    counts = lang_counts(keys, res.indices)

    eng_share = counts["eng"]["frac"]
    pop_share = langs.count("eng") / len(langs)
    assert abs(eng_share - pop_share) < 0.03, f"eng {eng_share:.1%} vs population {pop_share:.1%}"
    assert counts["eng"]["n"] > 700, "the observed failure left eng at 17 rows"
    assert not res.floor_info["bound"]


def test_over_demanding_floors_are_clamped_not_obeyed():
    """
    The guard. 3 x 800 = 2,400 rows of protection from a 1,875-row sample is not a
    floor, it is a takeover. It must be clamped and the clamp recorded.
    """
    ids, keys, _ = shard_population()
    floors = {l: 800 for l in PROTECTED_LANGUAGES}
    res = stratified_sample(ids, keys, 1875, SEED, floors, language_of_stratum=lambda k: k[1])

    assert res.floor_info["clamped"] is not None, "over-demanding floors must be clamped"
    assert "above the 50% limit" in res.floor_info["clamped"]["reason"]
    assert res.floor_info["clamped"]["requested"] == floors
    assert all(v < 800 for v in res.floor_info["clamped"]["applied"].values())

    counts = lang_counts(keys, res.indices)
    assert counts["eng"]["n"] > 500, "the majority language must survive the floors"
    for lang in PROTECTED_LANGUAGES:
        assert counts.get(lang, {"n": 0})["n"] < 800


def test_floor_clamp_is_inert_when_floors_do_not_bind():
    """At the 50,000-row target the floors never bind, so the dev path is untouched."""
    sizes = {("True", "hin", "a", "b", "c"): 12_000, ("True", "eng", "a", "b", "c"): 65_000}
    alloc = largest_remainder_allocation(sizes, 50_000)
    lang = {k: k[1] for k in sizes}
    out, info = apply_protected_floors(dict(alloc), sizes, lang, {"hin": 800}, target=50_000)
    assert info["clamped"] is None
    assert not info["bound"]
    assert out == alloc, "allocation must be byte-identical when no floor binds"


def test_floors_still_work_at_a_sane_ratio():
    """The guard must not disable floors that are doing their job."""
    ids, keys, _ = shard_population()
    floors = {l: 120 for l in PROTECTED_LANGUAGES}  # 360 of 1,500 = 24%, under the limit
    res = stratified_sample(ids, keys, 1500, SEED, floors, language_of_stratum=lambda k: k[1])
    assert res.floor_info["clamped"] is None
    counts = lang_counts(keys, res.indices)
    for lang in PROTECTED_LANGUAGES:
        assert counts.get(lang, {"n": 0})["n"] >= 100


# --------------------------------------------------------------------------- #
# Coverage checks: distortion fails, low power warns
# --------------------------------------------------------------------------- #

def _cmp_row(dim, value, full_frac, dev_n, sample_n):
    dev_frac = dev_n / sample_n
    return {dim: [{
        "value": value, "full_n": int(full_frac * 100_000), "full_frac": full_frac,
        "dev_n": dev_n, "dev_frac": dev_frac,
        "abs_deviation_pp": 100 * (dev_frac - full_frac),
        "rel_deviation": (dev_frac - full_frac) / full_frac,
    }]}


def test_small_but_proportional_source_warns_rather_than_fails():
    """
    A source at 1.5% of the population correctly gets 22 rows out of 1,500.
    Failing that would abort every small run for behaving correctly.
    """
    cmp_table = {**_cmp_row("dataset", "mundo_1", 0.015, 22, 1500),
                 **_cmp_row("language", "eng", 0.24, 360, 1500)}
    checks = sanity_checks(cmp_table, CheckThresholds())
    assert checks["passed"], checks["failures"]
    assert any(w["check"] == "dataset_power" for w in checks["warnings"])


def test_genuinely_under_represented_source_still_fails():
    """The distortion test is unchanged: a source at 1.5% getting 2 of 1,500 fails."""
    cmp_table = {**_cmp_row("dataset", "mundo_1", 0.015, 2, 1500),
                 **_cmp_row("language", "eng", 0.24, 360, 1500)}
    checks = sanity_checks(cmp_table, CheckThresholds())
    assert not checks["passed"]
    assert any(f["check"] == "dataset_coverage" for f in checks["failures"])
    assert "under-represented" in checks["failures"][0]["message"]


def test_the_observed_language_collapse_would_still_fail_the_checks():
    """
    hin/mar/ben at 800 each and eng at 17 must be caught if it ever recurs --
    the guard prevents it, and the checks are the second line of defence.
    """
    sample_n = 2417
    cmp_table = {"language": [
        {"value": "eng", "full_n": 1400, "full_frac": 0.569, "dev_n": 17,
         "dev_frac": 17 / sample_n, "abs_deviation_pp": 100 * (17 / sample_n - 0.569),
         "rel_deviation": (17 / sample_n - 0.569) / 0.569},
        {"value": "hin", "full_n": 300, "full_frac": 0.122, "dev_n": 800,
         "dev_frac": 800 / sample_n, "abs_deviation_pp": 100 * (800 / sample_n - 0.122),
         "rel_deviation": (800 / sample_n - 0.122) / 0.122},
    ]}
    checks = sanity_checks(cmp_table, CheckThresholds())
    assert not checks["passed"]
    assert any(f["check"] == "language_coverage" for f in checks["failures"])


# --------------------------------------------------------------------------- #
# Smoke mode wiring
# --------------------------------------------------------------------------- #

def run_sampler(tmp_path, metadata, extra_args):
    """Invoke build_dev_sample's main() with a local metadata file."""
    import json
    import subprocess
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    meta_file = tmp_path / "meta.json"
    meta_file.write_text(json.dumps(metadata))
    out = tmp_path / "out"
    cmd = [sys.executable, "-m", "scripts.build_dev_sample",
           "--metadata-json", str(meta_file), "--skip-cache",
           "--out", str(out.relative_to(repo)) if out.is_relative_to(repo) else str(out),
           *extra_args]
    import os

    proc = subprocess.run(cmd, cwd=repo, capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": "."})
    return proc, out


@pytest.fixture(scope="module")
def shard_metadata():
    from scripts.make_synthetic_metadata import build

    return build(3264, seed=11)


def test_smoke_report_carries_the_banner(tmp_path, shard_metadata):
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    out = repo / "results" / "_pytest_smoke"
    proc, _ = run_sampler(tmp_path, shard_metadata,
                          ["--target", "1500", "--seed", "42", "--smoke",
                           "--out", str(out.relative_to(repo))])
    try:
        assert proc.returncode == 0, proc.stdout + proc.stderr
        report = (out / "sampling_report.md").read_text()
        assert "PIPELINE SMOKE ONLY — NOT FOR BENCHMARKING" in report
        assert "no representativeness claim" in report
        assert "PIPELINE SMOKE ONLY" in proc.stdout
    finally:
        import shutil

        shutil.rmtree(out, ignore_errors=True)


def test_smoke_disables_floors_and_stage_b(tmp_path, shard_metadata):
    import json
    import shutil
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    out = repo / "results" / "_pytest_smoke2"
    proc, _ = run_sampler(tmp_path, shard_metadata,
                          ["--target", "1500", "--seed", "42", "--smoke",
                           "--out", str(out.relative_to(repo))])
    try:
        assert proc.returncode == 0, proc.stdout + proc.stderr
        meta = json.loads((out / "sampling_meta.json").read_text())
        assert meta["smoke"] is True
        assert meta["protected_floors"] is None, "smoke must not apply floors"
        assert meta["oversample_factor"] == 1.0, "smoke must not run stage B"
        assert not meta["floor_info"]["bound"]
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_smoke_keeps_language_proportions(tmp_path, shard_metadata):
    import shutil
    from collections import Counter
    from pathlib import Path

    import pandas as pd

    repo = Path(__file__).resolve().parents[1]
    out = repo / "results" / "_pytest_smoke3"
    proc, _ = run_sampler(tmp_path, shard_metadata,
                          ["--target", "1500", "--seed", "42", "--smoke",
                           "--out", str(out.relative_to(repo))])
    try:
        assert proc.returncode == 0, proc.stdout + proc.stderr
        df = pd.read_csv(out / "dev_manifest.csv")
        got = Counter(df["language"])
        pop = Counter(shard_metadata["language"])
        n_pop = len(shard_metadata["language"])
        # English dominates; it must not be decimated the way it was.
        assert got["eng"] / len(df) == pytest.approx(pop["eng"] / n_pop, abs=0.03)
        for lang in PROTECTED_LANGUAGES:
            assert got[lang] < 200, "no floor should inflate a protected language at smoke scale"
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_non_smoke_run_has_no_banner(tmp_path, shard_metadata):
    import shutil
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    out = repo / "results" / "_pytest_dev"
    proc, _ = run_sampler(tmp_path, shard_metadata,
                          ["--target", "1500", "--seed", "42",
                           "--out", str(out.relative_to(repo)), "--allow-failed-checks"])
    try:
        report = (out / "sampling_report.md").read_text()
        assert "NOT FOR BENCHMARKING" not in report
    finally:
        shutil.rmtree(out, ignore_errors=True)
