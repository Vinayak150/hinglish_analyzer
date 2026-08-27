"""
Metrics, with the two properties the reference benchmark lacks: confidence
intervals, and error rates that are conditional on the class they describe.

Two definitional points that matter for every number this project reports:

1. **False interruption rate is conditioned on incomplete turns**, i.e.
   FP / (number of samples where the speaker was going to continue). The
   reference computes FP / (all samples), which makes the number depend on the
   class balance of whatever slice you are looking at, and so makes slices
   incomparable. Both are reported here; the conditional one is the headline.

2. **Confidence intervals are mandatory.** The Indic slices are small -- roughly
   1,284 Hindi and 774 Marathi rows in the official test set -- and the human
   (non-TTS) slice is smaller still. A 1-point difference on 774 samples is
   noise, and without a CI the report would invite exactly the overclaim the
   brief warns against. Wilson intervals are used because they behave sensibly
   at the extreme rates that a good model produces.
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion. Returns (lo, hi)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _ci(successes: int, n: int) -> dict:
    lo, hi = wilson_interval(successes, n)
    return {
        "value": (successes / n) if n else float("nan"),
        "ci_lo": lo,
        "ci_hi": hi,
        "n": n,
        "half_width": (hi - lo) / 2 if n else float("nan"),
    }


def binary_metrics(probs, labels, threshold: float = 0.5) -> dict:
    """
    Full confusion-based metric set at one operating point.

    Naming follows the voice-agent failure modes rather than the ML convention,
    because that is what the decisions are actually about:
      - false_interruption : predicted END, speaker was continuing  (FP)
      - unnecessary_wait   : predicted CONTINUE, speaker had finished (FN)
    """
    p = np.asarray(probs, dtype=np.float64).ravel()
    y = np.asarray(labels).astype(int).ravel()
    if p.shape != y.shape:
        raise ValueError(f"probs {p.shape} and labels {y.shape} must match")
    if p.size == 0:
        return {"n": 0}

    preds = (p > threshold).astype(int)
    tp = int(((preds == 1) & (y == 1)).sum())
    tn = int(((preds == 0) & (y == 0)).sum())
    fp = int(((preds == 1) & (y == 0)).sum())
    fn = int(((preds == 0) & (y == 1)).sum())
    n = tp + tn + fp + fn
    n_complete, n_incomplete = tp + fn, tn + fp

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "n": n,
        "n_complete": n_complete,
        "n_incomplete": n_incomplete,
        "threshold": threshold,
        "accuracy": _ci(tp + tn, n),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        # conditional -- comparable across slices
        "false_interruption_rate": _ci(fp, n_incomplete),
        "unnecessary_wait_rate": _ci(fn, n_complete),
        # reference-compatible -- as a fraction of all samples
        "fp_rate_of_all": fp / n if n else float("nan"),
        "fn_rate_of_all": fn / n if n else float("nan"),
    }


def sliced_metrics(
    probs,
    labels,
    slices: dict[str, list],
    threshold: float = 0.5,
    min_n: int = 30,
) -> dict:
    """
    Metrics broken down by every provided categorical slice.

    `min_n` marks slices too small to interpret. They are still reported -- the
    counts themselves are informative -- but flagged, so no table in the final
    report can quietly present a 12-sample F1 as a finding.
    """
    p = np.asarray(probs, dtype=np.float64).ravel()
    y = np.asarray(labels).astype(int).ravel()
    out: dict = {"overall": binary_metrics(p, y, threshold)}

    for slice_name, values in slices.items():
        if values is None or len(values) != p.size:
            continue
        groups = defaultdict(list)
        for i, v in enumerate(values):
            groups["nan" if v is None else str(v)].append(i)
        block = {}
        for key, idx in sorted(groups.items()):
            idx = np.asarray(idx)
            m = binary_metrics(p[idx], y[idx], threshold)
            m["underpowered"] = m["n"] < min_n
            block[key] = m
        out[slice_name] = block
    return out


def duration_buckets(durations, edges=(0.0, 2.0, 4.0, 6.0, 8.0, float("inf"))) -> list[str]:
    """
    Duration slice labels. The 8 s edge is not arbitrary: it is the context
    window, so the last bucket is exactly the set of samples the pipeline
    front-truncates (~42% of the corpus per the Stage 1 audit).
    """
    labels = []
    for d in durations:
        for lo, hi in zip(edges[:-1], edges[1:]):
            if lo <= d < hi:
                labels.append(f"{lo:g}-{hi:g}s" if hi != float("inf") else f">{lo:g}s")
                break
        else:
            labels.append("unknown")
    return labels


def compare(a: dict, b: dict, metric: str = "f1") -> dict:
    """
    Compare two metric dicts and say whether the difference is interpretable.

    For CI-bearing metrics, non-overlapping intervals are reported as
    'separated'. This is a deliberately conservative screen -- non-overlap
    implies significance, overlap does not imply its absence -- and it exists to
    stop the ablation table claiming wins that a seed change would erase.
    """
    va = a[metric]["value"] if isinstance(a.get(metric), dict) else a.get(metric)
    vb = b[metric]["value"] if isinstance(b.get(metric), dict) else b.get(metric)
    res = {"metric": metric, "a": va, "b": vb, "delta": (vb - va) if None not in (va, vb) else None}
    if isinstance(a.get(metric), dict) and isinstance(b.get(metric), dict):
        res["separated"] = a[metric]["ci_hi"] < b[metric]["ci_lo"] or b[metric]["ci_hi"] < a[metric]["ci_lo"]
    return res
