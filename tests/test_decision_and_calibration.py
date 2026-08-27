"""
Tests for the data-independent parts of the system.

These run today, without the corpus. They are here to make sure the decision
layer and the calibration maths are correct *before* real probabilities exist --
a threshold sweep with an off-by-one in the confusion counts would silently
corrupt every downstream claim.
"""

from __future__ import annotations

import numpy as np
import pytest

from evaluation.calibration import (
    apply_temperature,
    brier_score,
    expected_calibration_error,
    fit_temperature,
)
from inference.decision import AdaptivePolicy, CascadeConfig, CostModel, Decision, sweep_threshold

SEED = 0


def synthetic_probs(n: int = 20_000, separation: float = 1.4, overconfidence: float = 1.0):
    """
    Two-class Gaussian logits with a known Bayes-optimal probability.

    With equal priors and score s ~ N(+/-separation, 1), the calibrated
    posterior is sigmoid(2 * separation * s). Emitting
    sigmoid(2 * separation * overconfidence * s) therefore gives probabilities
    that are exactly calibrated at overconfidence = 1 and progressively
    over-confident above it -- so the calibration tests have ground truth rather
    than a hand-tuned constant.
    """
    rng = np.random.default_rng(SEED)
    y = rng.integers(0, 2, size=n)
    s = rng.normal(loc=np.where(y == 1, separation, -separation), scale=1.0)
    p = 1.0 / (1.0 + np.exp(-(2.0 * separation * overconfidence) * s))
    return p, y


# --------------------------------------------------------------------------- #
# Threshold sweep
# --------------------------------------------------------------------------- #

def test_sweep_confusion_counts_are_consistent():
    p, y = synthetic_probs()
    res = sweep_threshold(p, y, CostModel(alpha=1.0, beta=1.0))
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    for pt in res["points"]:
        preds = (p > pt["threshold"]).astype(int)
        assert pt["false_interruptions"] == int(((preds == 1) & (y == 0)).sum())
        assert pt["unnecessary_waits"] == int(((preds == 0) & (y == 1)).sum())
        assert pt["false_interruptions"] <= n_neg
        assert pt["unnecessary_waits"] <= n_pos


def test_raising_threshold_monotonically_reduces_false_interruptions():
    """The core guarantee the cost model relies on."""
    p, y = synthetic_probs()
    res = sweep_threshold(p, y, CostModel())
    fi = [pt["false_interruptions"] for pt in res["points"]]
    assert all(a >= b for a, b in zip(fi, fi[1:])), "false interruptions must be non-increasing in threshold"


def test_higher_interruption_cost_pushes_threshold_up():
    """
    The whole argument for replacing `probs > 0.5`: if interrupting the user is
    expensive, the cost-optimal operating point must move above 0.5.
    """
    p, y = synthetic_probs()
    cheap = sweep_threshold(p, y, CostModel(alpha=1.0, beta=1.0))["best_by_cost"]["threshold"]
    costly = sweep_threshold(p, y, CostModel(alpha=20.0, beta=1.0))["best_by_cost"]["threshold"]
    assert costly > cheap
    assert costly > 0.5


def test_sweep_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        sweep_threshold(np.zeros(10), np.zeros(9), CostModel())


# --------------------------------------------------------------------------- #
# Adaptive policy
# --------------------------------------------------------------------------- #

def test_confident_end_fires_immediately_with_no_added_latency():
    pol = AdaptivePolicy(end_threshold=0.5, continue_threshold=0.15)
    assert pol.step(0.97) is Decision.END
    assert pol.added_latency_s == 0.0


def test_confident_continue_never_ends():
    pol = AdaptivePolicy()
    for _ in range(10):
        assert pol.step(0.02) is Decision.CONTINUE
    assert pol.waits_used == 0


def test_uncertain_band_waits_then_gives_up_and_fires():
    pol = AdaptivePolicy(max_waits=3, recheck_interval_s=0.15)
    for _ in range(3):
        assert pol.step(0.35) is Decision.WAIT
    assert pol.step(0.35) is Decision.END, "policy must not stall forever"
    assert pol.added_latency_s == pytest.approx(0.45)


def test_hysteresis_suppresses_a_single_noisy_crossing():
    """
    An oscillating trajectory around the threshold must not fire on the first
    spike once the policy has already hesitated -- each spurious END is an
    interruption in a live agent.
    """
    pol = AdaptivePolicy(end_threshold=0.5, continue_threshold=0.15, consecutive_end=2, max_waits=5)
    assert pol.step(0.30) is Decision.WAIT  # hesitate first
    assert pol.step(0.55) is Decision.WAIT  # single crossing: not enough
    assert pol.step(0.30) is Decision.WAIT  # streak broken
    assert pol.step(0.60) is Decision.WAIT
    assert pol.step(0.60) is Decision.END  # two in a row: fire


def test_reset_clears_state():
    pol = AdaptivePolicy()
    pol.step(0.35)
    assert pol.waits_used == 1
    pol.reset()
    assert pol.waits_used == 0 and pol.added_latency_s == 0.0


# --------------------------------------------------------------------------- #
# Cascade
# --------------------------------------------------------------------------- #

def test_cascade_escalates_only_in_the_uncertain_band():
    c = CascadeConfig(escalate_low=0.2, escalate_high=0.8)
    assert not c.should_escalate(0.03)
    assert not c.should_escalate(0.95)
    assert c.should_escalate(0.5)


def test_cascade_breakeven_matches_measured_cost_ratio():
    """
    Guards the arithmetic behind experiment A5c. Measured on this repo's
    benchmark (ONNX int8, 1 intra-op thread): 2 s = 14.16 ms, 8 s = 58.32 ms.
    If the escalation rate ever exceeds the break-even point, the cascade is
    slower than always running the full model and must be reported as a failure.
    """
    short_ms, full_ms = 14.16, 58.32
    ratio = short_ms / full_ms
    breakeven = 1.0 - ratio
    assert 0.74 < breakeven < 0.77
    # sanity: at a 30% escalation rate the cascade should be clearly cheaper
    mean_cost = ratio + 0.30
    assert mean_cost < 1.0


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #

def test_ece_is_near_zero_for_perfectly_calibrated_probabilities():
    rng = np.random.default_rng(SEED)
    p = rng.uniform(0.02, 0.98, size=200_000)
    y = (rng.uniform(size=p.size) < p).astype(int)  # labels drawn *from* p
    assert expected_calibration_error(p, y)["ece"] < 0.01


def test_ece_is_small_for_the_analytically_calibrated_generator():
    """Guards the test generator itself: overconfidence=1 must be calibrated."""
    p, y = synthetic_probs(overconfidence=1.0)
    assert expected_calibration_error(p, y)["ece"] < 0.02


def test_ece_detects_overconfidence():
    p, y = synthetic_probs(overconfidence=3.0)  # logits inflated 3x => over-confident
    assert expected_calibration_error(p, y)["ece"] > 0.05


def test_temperature_fit_recovers_and_improves_ece():
    p, y = synthetic_probs(overconfidence=3.0)
    before = expected_calibration_error(p, y)["ece"]
    T = fit_temperature(p, y)
    after = expected_calibration_error(apply_temperature(p, T), y)["ece"]
    assert after < before
    assert T > 1.0, "an over-confident model needs T > 1 to be softened"
    assert T == pytest.approx(3.0, rel=0.2), "temperature should recover the inflation factor"


def test_temperature_one_is_identity():
    """
    T = 1 must be a no-op up to the eps-clipping applied inside apply_temperature.
    Probabilities within 1e-7 of 0 or 1 are clipped before the logit round-trip,
    so the tolerance is bounded by that eps, not by float precision.
    """
    p, _ = synthetic_probs()
    assert np.allclose(apply_temperature(p, 1.0), p, atol=2e-7)


def test_brier_bounds():
    p, y = synthetic_probs()
    assert 0.0 <= brier_score(p, y) <= 1.0
    assert brier_score(y.astype(float) * 0.999 + 0.0005, y) < 0.01


def test_ece_bin_counts_sum_to_n():
    p, y = synthetic_probs()
    rep = expected_calibration_error(p, y, n_bins=15)
    assert sum(b["n"] for b in rep["bins"]) == p.size


# --------------------------------------------------------------------------- #
# Split construction
# --------------------------------------------------------------------------- #

def test_cluster_groups_merges_near_duplicates_and_nothing_else():
    """
    The leakage guard. Planted near-duplicates must land in the same group, and
    unrelated clips must not be merged -- over-merging would silently shrink the
    usable training set.
    """
    from training.splits import cluster_groups

    rng = np.random.default_rng(SEED)
    base = rng.standard_normal((300, 80, 100)).astype(np.float32)
    dups = base[:40] + rng.standard_normal((40, 80, 100)).astype(np.float32) * 0.01
    X = np.concatenate([base, dups])

    g = cluster_groups(X)
    assert all(g[i] == g[300 + i] for i in range(40)), "planted duplicates must merge"
    assert len(set(g.tolist())) == 300, "unrelated clips must not merge"


def test_grouped_split_hits_target_with_fine_groups():
    from training.splits import grouped_split

    groups = list(range(1000))  # all singletons: fully flexible
    train, val = grouped_split(groups, val_fraction=0.1, seed=SEED)
    assert len(train) + len(val) == 1000
    assert 0.05 <= len(val) / 1000 <= 0.15


def test_grouped_split_warns_when_groups_are_too_coarse():
    """
    Guards the bug found during the synthetic smoke test: grouping by source
    corpus produced a 48% validation split for a 10% request, silently.
    """
    from training.splits import GroupSplitWarning, grouped_split

    groups = [i % 3 for i in range(300)]  # 3 huge groups; 10% is unreachable
    with pytest.warns(GroupSplitWarning):
        grouped_split(groups, val_fraction=0.1, seed=SEED)


def test_grouped_split_never_splits_a_group():
    from training.splits import grouped_split

    groups = [i // 5 for i in range(500)]  # 100 groups of 5
    train, val = grouped_split(groups, val_fraction=0.2, seed=SEED)
    train_groups = {groups[i] for i in train}
    val_groups = {groups[i] for i in val}
    assert not (train_groups & val_groups), "a group must not appear on both sides"
