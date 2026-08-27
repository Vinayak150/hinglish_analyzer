"""
Calibration: is the model's probability trustworthy enough to threshold on?

The decision layer in inference/decision.py picks an operating point by expected
cost. That is only meaningful if the probability means what it says -- if
p = 0.7 corresponds to being right about 70% of the time. The reference
implementation never checks this, and it quantizes to int8 afterwards, which is
precisely where calibration tends to break.

Nothing here fits on the test set. Temperature is fitted on validation and then
applied unchanged.
"""

from __future__ import annotations

import numpy as np


def _as_arrays(probs, labels) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(probs, dtype=np.float64).ravel()
    y = np.asarray(labels).astype(int).ravel()
    if p.shape != y.shape:
        raise ValueError(f"probs {p.shape} and labels {y.shape} must match")
    return np.clip(p, 1e-7, 1 - 1e-7), y


def expected_calibration_error(probs, labels, n_bins: int = 15) -> dict:
    """
    ECE with equal-width bins, plus the per-bin table needed for a reliability
    diagram. `max_ce` is the worst single bin -- an ECE can look small while one
    heavily-populated bin is badly wrong.
    """
    p, y = _as_arrays(probs, labels)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)

    rows, ece, max_ce = [], 0.0, 0.0
    for b in range(n_bins):
        mask = bins == b
        n = int(mask.sum())
        if n == 0:
            rows.append(
                {"bin": b, "lo": edges[b], "hi": edges[b + 1], "n": 0, "confidence": None, "accuracy": None, "gap": None}
            )
            continue
        conf = float(p[mask].mean())
        acc = float(y[mask].mean())
        gap = abs(conf - acc)
        ece += (n / len(p)) * gap
        max_ce = max(max_ce, gap)
        rows.append(
            {"bin": b, "lo": float(edges[b]), "hi": float(edges[b + 1]), "n": n,
             "confidence": conf, "accuracy": acc, "gap": gap}
        )
    return {"ece": float(ece), "max_calibration_error": float(max_ce), "n_bins": n_bins, "bins": rows}


def brier_score(probs, labels) -> float:
    p, y = _as_arrays(probs, labels)
    return float(np.mean((p - y) ** 2))


def negative_log_likelihood(probs, labels) -> float:
    p, y = _as_arrays(probs, labels)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_temperature(probs, labels, lo: float = 0.05, hi: float = 20.0, n_steps: int = 400) -> float:
    """
    Fit a single temperature on the *logits implied by* `probs`, minimising NLL.

    Golden-section-free grid + local refine: the objective is 1-D and convex
    enough that a 400-point log-spaced grid followed by a fine local sweep is
    both sufficient and fully deterministic -- which matters more here than
    elegance, because the fitted value goes into a reported result.
    """
    p, y = _as_arrays(probs, labels)
    logits = np.log(p / (1 - p))

    def nll(T: float) -> float:
        q = 1.0 / (1.0 + np.exp(-logits / T))
        q = np.clip(q, 1e-7, 1 - 1e-7)
        return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))

    grid = np.geomspace(lo, hi, n_steps)
    best = min(grid, key=nll)
    fine = np.linspace(max(lo, best * 0.8), min(hi, best * 1.25), 200)
    return float(min(fine, key=nll))


def apply_temperature(probs, T: float) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 1e-7, 1 - 1e-7)
    logits = np.log(p / (1 - p))
    return 1.0 / (1.0 + np.exp(-logits / T))


def calibration_report(probs, labels, n_bins: int = 15) -> dict:
    return {
        **expected_calibration_error(probs, labels, n_bins),
        "brier": brier_score(probs, labels),
        "nll": negative_log_likelihood(probs, labels),
    }
