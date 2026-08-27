"""
Deterministic stratified sampling for the development subset.

Why not take the first N rows
-----------------------------
The corpus ships as 83 parquet shards written per source corpus. Taking the
first 32,000 rows would almost certainly return one TTS generator speaking one
language, and every metric computed on it would describe that shard rather than
the corpus. Worse, it would fail silently: the run would complete, produce
plausible numbers, and mislead every experiment compared against it.

Determinism without RNG order-dependence
----------------------------------------
Selection order inside a stratum comes from `sha1(seed | id)`, not from a random
number generator walking the rows. That means the sample depends only on the set
of ids and the seed -- not on shard order, not on how the metadata happened to be
concatenated, and not on the numpy/python version. Re-running on a re-ordered or
re-downloaded corpus returns the identical sample, which is what makes the
manifest a real record rather than a snapshot.

Allocation
----------
Proportional (largest-remainder) allocation across strata, so the sample
reproduces the corpus's joint distribution rather than each marginal separately.
Protected minimums for the Indic languages act as a floor that normally does not
bind -- at 32k, Hindi's proportional share is ~1,450 rows -- and the report says
explicitly whether it bound, because a floor that binds has distorted the
distribution it was meant to preserve.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

# Duration buckets. The 8 s edge is the context window: everything above it is
# front-truncated by the pipeline, so it is a genuinely different regime.
DURATION_EDGES = (0.0, 2.0, 4.0, 6.0, 8.0, float("inf"))

PROTECTED_LANGUAGES = ("hin", "mar", "ben")

# Dimensions used to build the stratum key, in order. Duration is absent because
# it is unknown before audio is decoded -- see the two-stage design in
# scripts/build_dev_sample.py.
METADATA_DIMS = ("endpoint_bool", "language", "synthetic", "dataset", "filler_annotated")


def duration_bucket(d: float | None) -> str:
    if d is None or (isinstance(d, float) and np.isnan(d)):
        return "unknown"
    for lo, hi in zip(DURATION_EDGES[:-1], DURATION_EDGES[1:]):
        if lo <= d < hi:
            return f"{lo:g}-{hi:g}s" if hi != float("inf") else f">{lo:g}s"
    return "unknown"


def filler_annotated(midfiller, endfiller) -> str:
    """
    Whether the filler labels exist at all.

    This is a stratification dimension in its own right because the Stage 1 audit
    found midfiller and endfiller are NaN on exactly the same ~21% of rows, i.e.
    annotation availability is a property of the source corpus. A dev sample that
    lost the unannotated rows would quietly change what the multi-task experiment
    is even able to test.
    """
    return "unannotated" if (midfiller is None and endfiller is None) else "annotated"


def stable_order_key(sample_id: str, seed: int) -> str:
    """Deterministic per-row sort key. Depends only on (id, seed)."""
    return hashlib.sha1(f"{seed}:{sample_id}".encode()).hexdigest()


# --------------------------------------------------------------------------- #
# Allocation
# --------------------------------------------------------------------------- #

def largest_remainder_allocation(sizes: dict, target: int) -> dict:
    """
    Allocate `target` slots across strata proportionally to `sizes`.

    Largest-remainder (Hamilton) rather than rounding each share independently:
    independent rounding does not sum to the target, and the drift lands
    disproportionately on the small strata -- which here are exactly the Indic
    languages and the human-recorded sources we most need to preserve.

    A stratum is never allocated more rows than it has.
    """
    total = sum(sizes.values())
    if total == 0 or target <= 0:
        return {k: 0 for k in sizes}
    if target >= total:
        return dict(sizes)

    exact = {k: target * v / total for k, v in sizes.items()}
    alloc = {k: min(int(np.floor(v)), sizes[k]) for k, v in exact.items()}
    remaining = target - sum(alloc.values())

    # Distribute leftovers by largest fractional remainder; ties broken by stratum
    # key so the result does not depend on dict iteration order.
    order = sorted(
        sizes,
        key=lambda k: (-(exact[k] - np.floor(exact[k])), str(k)),
    )
    i = 0
    while remaining > 0 and i < len(order) * 4:
        k = order[i % len(order)]
        if alloc[k] < sizes[k]:
            alloc[k] += 1
            remaining -= 1
        i += 1
    return alloc


def apply_protected_floors(
    alloc: dict,
    sizes: dict,
    strata_language: dict,
    floors: dict[str, int],
    target: int | None = None,
    max_floor_fraction: float = 0.5,
) -> tuple[dict, dict]:
    """
    Raise allocation for protected languages that fall below their floor.

    Extra rows are taken back from the largest non-protected strata, so the total
    is unchanged. Returns (allocation, info) where `info` records whether any
    floor actually bound -- reported prominently, because a binding floor means
    the language distribution is no longer proportional.

    Guard against over-demand
    -------------------------
    Floors are a safety net for small slices, not a quota. Observed failure: at a
    1,875-row draw with an 800-row floor on each of three protected languages, the
    floors demanded 2,400 rows -- more than the entire sample. The mechanism
    dutifully raised hin/mar/ben to 800 each and reclaimed the rest, leaving
    English with 17 rows out of a corpus where it is 24%.

    So when the floors together ask for more than `max_floor_fraction` of the
    target, they are scaled down proportionally and the clamp is recorded. This is
    inert whenever the floors do not bind -- at the 50,000-row development target
    Hindi's proportional share is ~2,200 against an 800 floor, so nothing here
    changes that path.
    """
    info = {"floors": dict(floors), "bound": {}, "rows_moved": 0, "clamped": None}

    if target and floors:
        demanded = sum(floors.values())
        allowed = max_floor_fraction * target
        if demanded > allowed:
            scale = allowed / demanded
            clamped = {k: max(1, int(v * scale)) for k, v in floors.items()}
            info["clamped"] = {
                "reason": (
                    f"floors demanded {demanded:,} rows of a {target:,}-row sample "
                    f"({demanded / target:.0%}), above the {max_floor_fraction:.0%} limit"
                ),
                "requested": dict(floors),
                "applied": clamped,
            }
            floors = clamped
            info["floors"] = dict(floors)
    by_lang = defaultdict(list)
    for key in alloc:
        by_lang[strata_language[key]].append(key)

    for lang, floor in floors.items():
        keys = by_lang.get(lang, [])
        available = sum(sizes[k] for k in keys)
        current = sum(alloc[k] for k in keys)
        want = min(floor, available)
        if current >= want:
            continue

        deficit = want - current
        info["bound"][lang] = {"proportional": current, "raised_to": want, "available": available}

        # Top up the protected strata, largest first.
        for k in sorted(keys, key=lambda k: -sizes[k]):
            if deficit <= 0:
                break
            room = sizes[k] - alloc[k]
            add = min(room, deficit)
            alloc[k] += add
            deficit -= add

        # Reclaim PROPORTIONALLY from the unprotected strata.
        #
        # The previous version walked donors largest-first and took
        # `min(alloc[k] - 1, to_reclaim)` from each, which strips the biggest
        # strata to a single row before touching the next. That is what turned a
        # binding floor into hin/mar/ben=800 with English at 17: English was the
        # largest donor, so it absorbed the entire reclaim.
        #
        # Taking each donor's share of the reclaim keeps the *relative* shape of
        # the unprotected part intact, so a floor redistributes rather than
        # obliterates.
        moved = want - current - deficit
        info["rows_moved"] += moved
        donors = sorted((k for k in alloc if strata_language[k] not in floors),
                        key=lambda k: (-alloc[k], str(k)))
        donor_total = sum(alloc[k] for k in donors)
        if donor_total > 0 and moved > 0:
            to_reclaim = moved
            # Largest-remainder again, so the reclaim sums exactly and small
            # donors are not rounded out of existence.
            shares = {k: moved * alloc[k] / donor_total for k in donors}
            take = {k: min(int(shares[k]), max(alloc[k] - 1, 0)) for k in donors}
            to_reclaim -= sum(take.values())
            for k in sorted(donors, key=lambda k: (-(shares[k] - int(shares[k])), str(k))):
                if to_reclaim <= 0:
                    break
                if take[k] < max(alloc[k] - 1, 0):
                    take[k] += 1
                    to_reclaim -= 1
            for k in donors:
                alloc[k] -= take[k]

    return alloc, info


# --------------------------------------------------------------------------- #
# Sampling
# --------------------------------------------------------------------------- #

@dataclass
class SampleResult:
    indices: np.ndarray
    strata: list
    allocation: dict
    floor_info: dict
    n_strata: int
    diagnostics: dict = field(default_factory=dict)


def stratified_sample(
    ids: list[str],
    stratum_keys: list[tuple],
    target: int,
    seed: int = 42,
    protected_floors: dict[str, int] | None = None,
    language_of_stratum=None,
) -> SampleResult:
    """
    Select `target` rows, preserving the joint distribution of `stratum_keys`.

    `language_of_stratum` maps a stratum key to its language, used only to apply
    protected floors. Defaults to element 1 of the key, matching METADATA_DIMS.
    """
    if len(ids) != len(stratum_keys):
        raise ValueError(f"ids ({len(ids)}) and stratum_keys ({len(stratum_keys)}) must match")

    members: dict = defaultdict(list)
    for i, key in enumerate(stratum_keys):
        members[key].append(i)

    sizes = {k: len(v) for k, v in members.items()}
    alloc = largest_remainder_allocation(sizes, target)

    if language_of_stratum is None:
        def language_of_stratum(k):
            return k[1] if isinstance(k, tuple) and len(k) > 1 else None

    strata_language = {k: language_of_stratum(k) for k in sizes}
    floor_info = {"floors": {}, "bound": {}, "rows_moved": 0}
    if protected_floors:
        alloc, floor_info = apply_protected_floors(
            alloc, sizes, strata_language, protected_floors, target=target
        )

    picked: list[int] = []
    for key, idx in members.items():
        n = alloc.get(key, 0)
        if n <= 0:
            continue
        # Deterministic: hash order, not RNG order.
        ordered = sorted(idx, key=lambda i: stable_order_key(ids[i], seed))
        picked.extend(ordered[:n])

    picked_arr = np.array(sorted(picked), dtype=np.int64)
    return SampleResult(
        indices=picked_arr,
        strata=[stratum_keys[i] for i in picked_arr],
        allocation=alloc,
        floor_info=floor_info,
        n_strata=len(sizes),
        diagnostics={
            "requested": target,
            "selected": int(len(picked_arr)),
            "population": len(ids),
            "strata_total": len(sizes),
            "strata_used": int(sum(1 for v in alloc.values() if v > 0)),
            "strata_exhausted": int(sum(1 for k, v in alloc.items() if v == sizes[k] and v > 0)),
        },
    )


# --------------------------------------------------------------------------- #
# Distributions and checks
# --------------------------------------------------------------------------- #

def distribution(columns: dict[str, list], dims: list[str]) -> dict:
    """Marginal distribution of each dimension: {dim: {value: {n, frac}}}."""
    out = {}
    for dim in dims:
        col = columns.get(dim)
        if col is None:
            continue
        c = Counter("null" if v is None else str(v) for v in col)
        total = sum(c.values()) or 1
        out[dim] = {
            k: {"n": v, "frac": v / total}
            for k, v in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))
        }
        out[dim]["_total"] = {"n": total, "frac": 1.0}
    return out


def compare(full: dict, dev: dict, dims: list[str]) -> dict:
    """Full-vs-dev table per dimension, with absolute and relative deviation."""
    out = {}
    for dim in dims:
        if dim not in full:
            continue
        rows = []
        for value, f in full[dim].items():
            if value == "_total":
                continue
            d = dev.get(dim, {}).get(value, {"n": 0, "frac": 0.0})
            abs_dev = d["frac"] - f["frac"]
            rel_dev = abs_dev / f["frac"] if f["frac"] > 0 else None
            rows.append(
                {
                    "value": value,
                    "full_n": f["n"],
                    "full_frac": f["frac"],
                    "dev_n": d["n"],
                    "dev_frac": d["frac"],
                    "abs_deviation_pp": 100 * abs_dev,
                    "rel_deviation": rel_dev,
                }
            )
        out[dim] = sorted(rows, key=lambda r: -r["full_frac"])
    return out


@dataclass
class CheckThresholds:
    """
    Failure thresholds. Deliberately strict: this sample is the foundation for
    every later comparison, and a quietly skewed dev set is the most expensive
    kind of mistake available here.
    """
    endpoint_balance_pp: float = 2.0        # complete/incomplete share
    synthetic_pp: float = 3.0
    filler_annotated_pp: float = 3.0
    duration_pp: float = 5.0
    language_rel: float = 0.30              # relative deviation for languages >= 1% of corpus
    dataset_rel: float = 0.40               # sources are lumpier; allow more slack
    min_rows_major_category: int = 30       # any value >= 1% of corpus

    # Protected languages get two separate tests, because "distorted" and
    # "underpowered" are different problems with different remedies.
    #
    #   * distortion -- the sample under-represents the language relative to the
    #     corpus. This is a sampling bug and FAILS. It is scale-free, so it works
    #     identically at smoke (1.5k) and dev (32k) targets.
    #
    #   * low power -- the language is proportionally represented but the absolute
    #     count is small, so its confidence intervals will be wide. This is a
    #     property of the target size, not a bug, and WARNS. Failing on it would
    #     abort every small run for no reason: at a 1,500-row smoke target Hindi's
    #     correct proportional share is ~68 rows.
    protected_language_min_rel: float = 0.60   # dev share vs corpus share
    protected_language_warn_rows: int = 500


def sanity_checks(cmp: dict, thresholds: CheckThresholds | None = None) -> dict:
    """
    Run the checks. Returns {"passed": bool, "failures": [...], "warnings": [...]}.

    Callers are expected to exit non-zero on failure -- a skewed dev sample must
    not silently proceed to training.
    """
    t = thresholds or CheckThresholds()
    failures, warnings = [], []

    def fail(check, msg):
        failures.append({"check": check, "message": msg})

    def warn(check, msg):
        warnings.append({"check": check, "message": msg})

    # --- label balance ---------------------------------------------------
    for row in cmp.get("endpoint_bool", []):
        if abs(row["abs_deviation_pp"]) > t.endpoint_balance_pp:
            fail(
                "endpoint_balance",
                f"endpoint_bool={row['value']} share moved {row['abs_deviation_pp']:+.2f} pp "
                f"({100 * row['full_frac']:.2f}% -> {100 * row['dev_frac']:.2f}%), "
                f"limit {t.endpoint_balance_pp} pp",
            )

    for dim, limit in (("synthetic", t.synthetic_pp), ("filler_annotated", t.filler_annotated_pp),
                       ("duration_bucket", t.duration_pp)):
        for row in cmp.get(dim, []):
            if abs(row["abs_deviation_pp"]) > limit:
                fail(
                    f"{dim}_distribution",
                    f"{dim}={row['value']} share moved {row['abs_deviation_pp']:+.2f} pp "
                    f"({100 * row['full_frac']:.2f}% -> {100 * row['dev_frac']:.2f}%), limit {limit} pp",
                )

    # --- categorical distributions ---------------------------------------
    #
    # Coverage is split into distortion and power, for the same reason the
    # protected-language check was: they are different problems with different
    # remedies, and conflating them fails correct samples.
    #
    #   distortion -- the value's SHARE is wrong. A sampling bug. FAILS.
    #   power      -- the share is right but the absolute count is small because
    #                 the target is small. A property of the target size, not a
    #                 bug. WARNS.
    #
    # A source at 1.5% of the population correctly receives 22 rows out of 1,500
    # and 750 out of 50,000. Failing the first would abort every small run for
    # doing exactly the right thing. The distortion test below is unchanged and
    # still catches genuine coverage loss at any scale.
    sample_n = sum(r["dev_n"] for r in cmp.get("language", [])) or None
    for dim, rel_limit in (("language", t.language_rel), ("dataset", t.dataset_rel)):
        for row in cmp.get(dim, []):
            major = row["full_frac"] >= 0.01
            if major and row["dev_n"] < t.min_rows_major_category:
                expected = row["full_frac"] * sample_n if sample_n else None
                proportional = (
                    expected is not None and row["dev_n"] >= 0.6 * expected
                )
                if proportional:
                    warn(
                        f"{dim}_power",
                        f"{dim}={row['value']} is proportionally represented "
                        f"({row['dev_n']} rows vs {expected:.0f} expected) but below "
                        f"{t.min_rows_major_category}; its slice metrics are not interpretable. "
                        f"Raise --target for usable bounds on this slice.",
                    )
                else:
                    fail(
                        f"{dim}_coverage",
                        f"{dim}={row['value']} is {100 * row['full_frac']:.2f}% of the corpus but "
                        f"only {row['dev_n']} rows in dev"
                        + (f" ({expected:.0f} expected)" if expected else "")
                        + f" -- under-represented, not merely small",
                    )
            if major and row["rel_deviation"] is not None and abs(row["rel_deviation"]) > rel_limit:
                fail(
                    f"{dim}_distribution",
                    f"{dim}={row['value']} relative deviation {row['rel_deviation']:+.1%} "
                    f"exceeds {rel_limit:.0%} ({100 * row['full_frac']:.2f}% -> {100 * row['dev_frac']:.2f}%)",
                )
            if not major and row["full_n"] > 0 and row["dev_n"] == 0:
                warn(f"{dim}_coverage", f"{dim}={row['value']} ({row['full_n']} rows) absent from dev")

    # --- protected languages ---------------------------------------------
    for row in cmp.get("language", []):
        if row["value"] not in PROTECTED_LANGUAGES:
            continue
        ratio = (row["dev_frac"] / row["full_frac"]) if row["full_frac"] > 0 else 0.0
        if ratio < t.protected_language_min_rel:
            fail(
                "protected_language",
                f"protected language {row['value']} holds {100 * row['dev_frac']:.2f}% of the sample "
                f"vs {100 * row['full_frac']:.2f}% of the corpus ({ratio:.0%} of its proportional "
                f"share, min {t.protected_language_min_rel:.0%}) -- the sample under-represents it",
            )
        elif row["dev_n"] < t.protected_language_warn_rows:
            warn(
                "protected_language_power",
                f"protected language {row['value']} is proportionally represented "
                f"({100 * row['dev_frac']:.2f}%) but has only {row['dev_n']} rows; its slice "
                f"confidence intervals will be wide. Raise --target for tighter Indic bounds.",
            )

    present = {r["value"] for r in cmp.get("language", [])}
    for lang in PROTECTED_LANGUAGES:
        if lang not in present:
            warn("protected_language", f"{lang} not present in the corpus metadata at all")

    return {
        "passed": not failures,
        "n_failures": len(failures),
        "n_warnings": len(warnings),
        "failures": failures,
        "warnings": warnings,
        "thresholds": t.__dict__,
    }
