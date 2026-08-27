"""
The decision layer: turning a calibrated probability into CONTINUE / WAIT / END.

This is where the Stage 1 audit said the largest honest win lives. The reference
implementation stops at `probability > 0.5`. That single line embeds two claims
that are both wrong for a voice agent:

  1. that a false interruption (cutting the user off) costs the same as a
     delayed response, and
  2. that the model's raw sigmoid output is a calibrated probability.

Nothing here is learned. It is a policy over model outputs, and it is described
as a policy throughout -- see `docs/` and the technical report. The only inputs
are the model's probability and measurable acoustic state (silence duration).

Honesty note on latency
-----------------------
This module reports *policy-induced response latency*: VAD hangover + the time
spent in re-evaluation waits + measured inference cost. It is NOT "endpoint
delay" against a ground-truth moment of speech completion -- the Smart Turn
corpus has segment-level labels only and contains no such timestamp, so that
metric is not computable from this data and is never reported.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np


class Decision(str, Enum):
    CONTINUE = "CONTINUE"  # user is still speaking / clearly not done
    WAIT = "WAIT"  # uncertain: hold, gather more audio, re-evaluate
    END = "END"  # release the turn to the agent


@dataclass
class CostModel:
    """
    Asymmetric cost of the two error types.

    `alpha` -- cost of a false interruption: the model said END while the speaker
    was going to continue. In a voice agent this is the loud failure; the user is
    talked over and has to repeat themselves.

    `beta` -- cost per second of unnecessary waiting: the model said CONTINUE (or
    WAIT) when the user had in fact finished. This is the quiet failure; the
    agent feels sluggish.

    The default alpha/beta ratio is a *placeholder*, not a finding. It must be
    fitted to a real product preference (or swept, and the whole curve reported)
    before any operating point is called optimal.
    """

    alpha: float = 1.0
    beta: float = 1.0

    def expected_cost(
        self,
        false_interruptions: int,
        n_incomplete: int,
        wait_seconds_total: float,
        n_complete: int,
    ) -> float:
        """Mean per-utterance cost. Both terms are per-utterance so they compose."""
        fi_rate = false_interruptions / max(n_incomplete, 1)
        mean_wait = wait_seconds_total / max(n_complete, 1)
        return self.alpha * fi_rate + self.beta * mean_wait


def sweep_threshold(
    probs: np.ndarray,
    labels: np.ndarray,
    cost: CostModel,
    wait_penalty_seconds: float = 0.5,
    n_points: int = 199,
) -> dict:
    """
    Sweep the END threshold and return the full trade-off curve.

    `wait_penalty_seconds` is how long the agent waits before re-checking when it
    does not fire. It converts a false negative into a latency cost, which is what
    makes the two error types commensurable at all.

    Returns every operating point, so the report can show the curve rather than
    only the argmin -- a single "optimal threshold" hides how flat or sharp the
    optimum is, and flatness is itself a result.
    """
    probs = np.asarray(probs, dtype=np.float64).ravel()
    labels = np.asarray(labels).astype(int).ravel()
    if probs.shape != labels.shape:
        raise ValueError(f"probs {probs.shape} and labels {labels.shape} must match")

    n_complete = int((labels == 1).sum())
    n_incomplete = int((labels == 0).sum())

    thresholds = np.linspace(0.005, 0.995, n_points)
    points = []
    for t in thresholds:
        preds = (probs > t).astype(int)
        fp = int(((preds == 1) & (labels == 0)).sum())  # false interruption
        fn = int(((preds == 0) & (labels == 1)).sum())  # unnecessary wait
        tp = int(((preds == 1) & (labels == 1)).sum())
        tn = int(((preds == 0) & (labels == 0)).sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        points.append(
            {
                "threshold": float(t),
                "accuracy": (tp + tn) / len(labels),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "false_interruptions": fp,
                "false_interruption_rate": fp / max(n_incomplete, 1),
                "unnecessary_waits": fn,
                "unnecessary_wait_rate": fn / max(n_complete, 1),
                "cost": cost.expected_cost(
                    false_interruptions=fp,
                    n_incomplete=n_incomplete,
                    wait_seconds_total=fn * wait_penalty_seconds,
                    n_complete=n_complete,
                ),
            }
        )

    best_cost = min(points, key=lambda p: p["cost"])
    best_f1 = max(points, key=lambda p: p["f1"])
    at_half = min(points, key=lambda p: abs(p["threshold"] - 0.5))
    return {
        "points": points,
        "best_by_cost": best_cost,
        "best_by_f1": best_f1,
        "reference_at_0.5": at_half,
        "cost_model": {"alpha": cost.alpha, "beta": cost.beta},
        "wait_penalty_seconds": wait_penalty_seconds,
        "n_complete": n_complete,
        "n_incomplete": n_incomplete,
    }


@dataclass
class AdaptivePolicy:
    """
    Uncertainty-aware three-way decision with hysteresis.

    Bands:
        p >= end_threshold          -> END
        p <= continue_threshold     -> CONTINUE
        otherwise                   -> WAIT (gather more audio, re-evaluate)

    Hysteresis: once WAIT has been entered, END requires `consecutive_end` checks
    above threshold. This exists because a probability trajectory that wanders
    across a single threshold produces END/CONTINUE oscillation, and in a live
    agent each spurious END is an interruption. `max_waits` bounds the worst-case
    added latency so the policy cannot stall forever.
    """

    end_threshold: float = 0.5
    continue_threshold: float = 0.15
    consecutive_end: int = 2
    max_waits: int = 3
    recheck_interval_s: float = 0.15

    _end_streak: int = field(default=0, init=False)
    _waits: int = field(default=0, init=False)

    def reset(self) -> None:
        self._end_streak = 0
        self._waits = 0

    @property
    def waits_used(self) -> int:
        return self._waits

    @property
    def added_latency_s(self) -> float:
        """Latency this policy has added so far, excluding inference cost."""
        return self._waits * self.recheck_interval_s

    def step(self, p: float) -> Decision:
        if p >= self.end_threshold:
            self._end_streak += 1
            # Fast path: a confident END on the very first check fires immediately,
            # matching reference latency for the easy majority of turns. Hysteresis
            # only applies once we have already hesitated, which is exactly the
            # regime where the trajectory is noisy.
            if self._waits == 0 or self._end_streak >= self.consecutive_end:
                return Decision.END
            self._waits += 1
            return Decision.WAIT

        self._end_streak = 0
        if p <= self.continue_threshold:
            return Decision.CONTINUE
        if self._waits >= self.max_waits:
            # Out of patience. Firing is the lesser evil: the alternative is an
            # agent that never responds.
            return Decision.END
        self._waits += 1
        return Decision.WAIT


@dataclass
class CascadeConfig:
    """
    Two-context adaptive compute (experiment A5c).

    Measured on this repo's benchmark (Intel Xeon 2.80GHz, 1 intra-op thread,
    ONNX Runtime, int8 dynamic): 2 s context p50 = 14.16 ms, 8 s context
    p50 = 58.32 ms -- the short pass costs 24.3% of the full pass. See
    reports/latency_context.md.

    Mean cost relative to always-8s is therefore approximately
        0.243 + escalation_rate
    so the cascade is only cheaper while escalation_rate < ~0.757. That number is
    the falsification criterion for A5c: measure the escalation rate on real data,
    and if it exceeds it, the cascade is dead and gets reported as a negative
    result.
    """

    short_context_s: float = 2.0
    full_context_s: float = 8.0
    escalate_low: float = 0.20
    escalate_high: float = 0.80

    def should_escalate(self, p_short: float) -> bool:
        return self.escalate_low < p_short < self.escalate_high
