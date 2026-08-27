"""
Split construction and leakage auditing.

The problem with the reference's split
--------------------------------------
`train.py` does `full_dataset.train_test_split(test_size=0.1, seed=42)` -- a
uniformly random 90/10 cut with no grouping. Roughly 79% of the corpus comes
from two Chirp3 TTS runs, so a random split can easily place the same synthesised
sentence, or the same synthetic voice saying near-identical text, on both sides
of the boundary. Whatever validation accuracy that split reports is then partly
a memorisation score, and every model-selection decision made against it is
suspect.

This module provides:
  * `grouped_split` -- hold out whole groups (source corpus / language / a
    supplied key) rather than random rows;
  * `near_duplicate_audit` -- find near-duplicates *within* a split and, more
    importantly, *across* the train and official-test boundary.

The second one is the interesting experiment. Train and test share all 12 source
corpora in near-identical proportions (Stage 1 audit), which is exactly the
setup where a shared generation pool leaks. If cross-split near-duplicates turn
up, that recontextualises the reference's published accuracy and is a headline
result in its own right. If they do not, that is a clean negative result and the
reference's numbers are vindicated -- worth reporting either way.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict

import numpy as np


class GroupSplitWarning(UserWarning):
    """Raised as a warning when a grouped split cannot approximate the target size."""


def grouped_split(
    groups: list,
    val_fraction: float = 0.1,
    seed: int = 42,
    stratify: list | None = None,
    tolerance: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Assign whole groups to train or validation.

    `groups` is the leakage-carrying key. `stratify` (typically language) keeps
    the composition of the two sides comparable -- a grouped split that
    accidentally put all Marathi in validation would be useless.

    **Granularity is the whole game here.** Whole groups move together, so the
    realised validation fraction can only be as precise as the group sizes allow.
    Splitting the real corpus by `dataset` cannot work: there are 12 groups and
    one of them (chirp3_1) is ~72% of the data, so any whole-group holdout is
    either far too large or excludes the dominant distribution entirely. That is
    why `cluster_groups` exists -- it produces many small content-based groups,
    which both hits the target fraction and blocks the leakage that actually
    matters.

    Within each stratum, groups are shuffled and then greedily accumulated,
    smallest-overshoot-first, until the target is reached. A warning is emitted
    if the realised fraction misses the target by more than `tolerance`
    (relative), because a silently-50% validation split would quietly invalidate
    every comparison made against it.
    """
    import warnings

    rng = np.random.default_rng(seed)
    groups = list(groups)
    n = len(groups)

    by_group: dict = defaultdict(list)
    for i, g in enumerate(groups):
        by_group[g].append(i)

    if stratify is None:
        strata = {"_all": list(by_group.items())}
    else:
        g_stratum = {}
        for g, idx in by_group.items():
            vals = [stratify[i] for i in idx]
            g_stratum[g] = max(set(vals), key=vals.count)  # majority stratify-value
        strata = defaultdict(list)
        for g, idx in by_group.items():
            strata[g_stratum[g]].append((g, idx))

    val_idx: list[int] = []
    for _, items in sorted(strata.items(), key=lambda kv: str(kv[0])):
        items = sorted(items, key=lambda kv: str(kv[0]))
        order = rng.permutation(len(items))
        stratum_n = sum(len(idx) for _, idx in items)
        target = val_fraction * stratum_n
        taken = 0
        for k in order:
            if taken >= target:
                break
            _, idx = items[k]
            # Do not accept a group that would overshoot the target by more than
            # it fills: with few large groups this is what stops a 10% request
            # from silently becoming a 50% holdout.
            if taken > 0 and (taken + len(idx)) - target > target - taken:
                continue
            val_idx.extend(idx)
            taken += len(idx)

    val = np.array(sorted(set(val_idx)), dtype=np.int64)
    train = np.array(sorted(set(range(n)) - set(val_idx)), dtype=np.int64)

    realised = len(val) / max(n, 1)
    if val_fraction > 0 and abs(realised - val_fraction) > tolerance * val_fraction:
        warnings.warn(
            f"grouped split realised val_fraction={realised:.3f}, requested {val_fraction:.3f}. "
            f"Groups are too coarse ({len(by_group)} groups for {n} rows). Use a finer group key "
            f"-- see cluster_groups() -- or accept and report the realised fraction.",
            GroupSplitWarning,
            stacklevel=2,
        )
    return train, val


def cluster_groups(features: np.ndarray, max_hamming: int = 16, n_bits: int = 256) -> np.ndarray:
    """
    Content-based group ids: connected components of the near-duplicate graph.

    This is the group key the real corpus needs. Two clips that are near-identical
    land in the same component and therefore always land on the same side of the
    split, which is exactly the leakage a random split fails to prevent. Clips
    with no near neighbour become singleton groups, so the split stays fine-grained
    enough to hit a 10% target.

    Connectivity is transitive, so a chain of similar clips collapses into one
    component. That is the conservative behaviour: over-grouping costs a little
    split flexibility, under-grouping costs correctness.

    Candidate pairs come from **banded LSH**, not an all-pairs scan. The exhaustive
    version is O(n^2) in fingerprint comparisons -- about 1.6e9 row-pairs at 40k
    samples and far worse on the full 271k corpus, which is hours of work for a
    step that should take seconds. Banding hashes each fingerprint into `n_bands`
    sub-keys; two clips are compared only if they collide in at least one band,
    which for near-duplicates is almost certain and for unrelated clips is rare.
    Exact Hamming distance is still computed on every surviving candidate, so the
    banding changes the cost, not the criterion.
    """
    bits = feature_fingerprint(features, n_bits)
    n = len(bits)
    parent = np.arange(n)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    # Band width is chosen so that a pair at the distance threshold still collides
    # with high probability: similarity s = 1 - max_hamming/n_bits, and a band of
    # r bits matches with probability s**r.
    similarity = 1.0 - max_hamming / n_bits
    rows_per_band = max(4, min(32, int(np.log(0.5) / np.log(max(similarity, 1e-6)))))
    n_bands = max(1, n_bits // rows_per_band)

    buckets: dict[tuple[int, bytes], list[int]] = defaultdict(list)
    packed = np.packbits(bits, axis=1)
    bytes_per_band = max(1, packed.shape[1] // n_bands)
    for b in range(n_bands):
        lo = b * bytes_per_band
        hi = lo + bytes_per_band if b < n_bands - 1 else packed.shape[1]
        if lo >= hi:
            continue
        for i, key in enumerate(packed[:, lo:hi]):
            buckets[(b, key.tobytes())].append(i)

    # Very large buckets mean the band is uninformative (e.g. near-silent clips
    # hashing identically). Capping keeps a pathological bucket from reintroducing
    # the quadratic blow-up; skipped buckets are counted so it is never silent.
    max_bucket = 512
    skipped = 0
    compared = 0
    for members in buckets.values():
        if len(members) < 2:
            continue
        if len(members) > max_bucket:
            skipped += 1
            continue
        idx = np.asarray(members)
        d = hamming_matrix(bits[idx], bits[idx])
        ii, jj = np.where(np.triu(d <= max_hamming, k=1))
        compared += len(idx) * (len(idx) - 1) // 2
        for a, b_ in zip(ii, jj):
            union(int(idx[a]), int(idx[b_]))

    if skipped:
        import warnings

        warnings.warn(
            f"cluster_groups: skipped {skipped} oversized LSH buckets (>{max_bucket} members). "
            "Some near-duplicates may not have been grouped; inspect with near_duplicate_audit.",
            stacklevel=2,
        )

    labels = np.array([find(i) for i in range(n)])
    return labels


def split_report(train_idx, val_idx, columns: dict[str, list]) -> dict:
    """Composition of each side, so a skewed grouped split is visible immediately."""
    def dist(idx, name):
        col = columns.get(name)
        if col is None:
            return {}
        c = defaultdict(int)
        for i in idx:
            c[str(col[i])] += 1
        total = sum(c.values()) or 1
        return {k: {"n": v, "frac": round(v / total, 4)} for k, v in sorted(c.items())}

    rep = {
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "val_fraction_realised": round(len(val_idx) / max(len(train_idx) + len(val_idx), 1), 4),
    }
    for name in ("language", "dataset", "endpoint", "synthetic"):
        rep[f"train_{name}"] = dist(train_idx, name)
        rep[f"val_{name}"] = dist(val_idx, name)
    return rep


# --------------------------------------------------------------------------- #
# Leakage
# --------------------------------------------------------------------------- #

def feature_fingerprint(features: np.ndarray, n_bits: int = 256) -> np.ndarray:
    """
    Cheap locality-sensitive fingerprint of a log-mel tensor.

    Random-projection sign hashing: project the flattened, mean-centred spectrogram
    onto `n_bits` fixed random directions and keep the signs. Near-identical audio
    produces near-identical bit patterns, so Hamming distance approximates cosine
    distance -- which lets a 300k x 300k comparison be done as packed-bit popcounts
    instead of 300k float dot products.

    This is a *screen*, not a verdict. Candidates it surfaces must be listened to
    (or compared exactly) before anything is called a duplicate.
    """
    rng = np.random.default_rng(0)  # fixed: fingerprints must be comparable across runs
    x = features.reshape(features.shape[0], -1).astype(np.float32)
    x = x - x.mean(axis=1, keepdims=True)
    proj = rng.standard_normal((x.shape[1], n_bits), dtype=np.float32)
    return (x @ proj > 0).astype(np.uint8)


def hamming_matrix(a_bits: np.ndarray, b_bits: np.ndarray) -> np.ndarray:
    """Pairwise Hamming distance between two boolean fingerprint matrices."""
    a = a_bits.astype(np.int16)
    b = b_bits.astype(np.int16)
    # |a - b| summed over bits == Hamming distance for 0/1 vectors
    return (a[:, None, :] != b[None, :, :]).sum(axis=2)


def near_duplicate_audit(
    features_a: np.ndarray,
    features_b: np.ndarray | None = None,
    n_bits: int = 256,
    max_hamming: int = 16,
    block: int = 512,
) -> dict:
    """
    Screen for near-duplicates within `features_a`, or across a/b if b is given.

    `max_hamming` of 16 out of 256 bits (~6%) is a deliberately tight threshold:
    the goal is to surface a small, hand-checkable candidate list, not to
    estimate a duplicate rate. Loosen it only after inspecting what the tight
    setting returns.
    """
    bits_a = feature_fingerprint(features_a, n_bits)
    cross = features_b is not None
    bits_b = feature_fingerprint(features_b, n_bits) if cross else bits_a

    pairs = []
    for start in range(0, len(bits_a), block):
        chunk = bits_a[start : start + block]
        d = hamming_matrix(chunk, bits_b)
        for local_i, row in enumerate(d):
            i = start + local_i
            for j in np.where(row <= max_hamming)[0]:
                if not cross and j <= i:
                    continue  # within-split: upper triangle only
                pairs.append({"a": int(i), "b": int(j), "hamming": int(row[j])})

    return {
        "mode": "cross-split" if cross else "within-split",
        "n_a": int(len(bits_a)),
        "n_b": int(len(bits_b)),
        "n_bits": n_bits,
        "max_hamming": max_hamming,
        "n_candidate_pairs": len(pairs),
        "candidate_rate_a": len({p["a"] for p in pairs}) / max(len(bits_a), 1),
        "pairs": pairs[:2000],
        "caveat": (
            "LSH screen only. Candidates require manual/exact verification before "
            "being reported as duplicates."
        ),
    }


def content_hash(audio: np.ndarray, decimals: int = 4) -> str:
    """Exact-duplicate hash, robust to trivial float noise. Complements the LSH screen."""
    return hashlib.sha1(np.round(audio, decimals).tobytes()).hexdigest()
