"""
The multi-context adaptive cascade, as validated -- and the reason it cannot be
run from a single checkpoint.

What the cascade actually is
----------------------------
`models/backbone.py` sets `max_source_positions` from `context_seconds`, so the
learned positional embedding of an 8 s model has exactly 400 rows and its
encoder accepts exactly 800 mel frames. A 2 s input is 200 mel frames. Feeding
one to the other is not a padding problem, it is a different model:

    ValueError: Whisper expects the mel input features to be of length 800,
                but found 200.

That error, seen during testing, was the encoder correctly refusing an input it
has no positional embedding for.

So "2s -> 4s -> 6s -> 8s" is **four separate trained models**, one per context,
which is what the validation run used:

    results/a1_ctx2_62500  results/a1_ctx4_62500
    results/a1_ctx6_62500  results/a1_ctx8_62500_final

The cheap stages are cheap because the encoder is smaller (100 positions vs
400), which is the only lever that moves cost for a fixed-shape dense network --
`reports/latency_context.md` measures it, and `models/backbone.py` explains why
early exit over a fixed input would save nothing.

Front-padding a 2 s clip to 800 frames and calling it "the 2 s stage" does not
reproduce this. It runs the *full* 8 s encoder, so it costs full price, and it
feeds the 8 s model six seconds of digital silence that its training
distribution never contained. It is strictly worse than simply running the 8 s
model on the audio you have -- which is what `run_single` does.

Hence: `Cascade` takes a mapping of context -> LoadedModel and refuses to
construct itself from fewer than two contexts. If you have one checkpoint you
get single-context inference and the UI says so.

The validated policy
--------------------
From the validation sweep recorded in `reports/decision_layer/`:

    band b   ->   lo = 0.5 - b,  hi = 0.5 + b
    at each stage, accept p if p <= lo or p >= hi, else escalate
    the final (longest) stage always accepts
    decision: p > 0.5 -> END, else CONTINUE

`PRIMARY_BAND = 0.07` is the frozen operating point from
`reports/final_validation_freeze.json`. Note that the band is symmetric about
0.5 and the decision threshold is 0.5 -- there is no separate "continue
threshold" in this policy. `inference.decision.AdaptivePolicy` is a *different*
mechanism (streaming hysteresis over repeated evaluations of a growing buffer)
and its thresholds are not interchangeable with these.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from inference.decision import Decision
from inference.runtime import LoadedModel, Prediction

__all__ = ["CASCADE_CONTEXTS", "PRIMARY_BAND", "BEST_F1_BAND", "Cascade", "CascadeResult"]

# Contexts used in the validation sweep, cheapest first.
CASCADE_CONTEXTS = (2.0, 4.0, 6.0, 8.0)

# Frozen on validation; see reports/final_validation_freeze.json.
PRIMARY_BAND = 0.07
BEST_F1_BAND = 0.08

# The cascade decides at 0.5 in both directions. This is the reference operating
# point, NOT a cost-optimised one -- inference/decision.py:sweep_threshold is
# what selects an asymmetric operating point, and doing so changes the numbers
# in the freeze file.
DECISION_THRESHOLD = 0.5


@dataclass
class CascadeResult:
    """Outcome of one cascade run, including every stage actually evaluated."""

    decision: Decision
    probability: float
    context_used: float
    stages: list[Prediction] = field(default_factory=list)
    escalated: bool = False
    single_context: bool = False

    @property
    def n_model_evaluations(self) -> int:
        return len(self.stages)

    @property
    def total_inference_ms(self) -> float:
        """Summed model-forward time across every stage that ran.

        Escalation is not free: a turn that reaches the 8 s stage has paid for
        every shorter stage as well.
        """
        return sum(s.inference_ms for s in self.stages)

    @property
    def total_feature_ms(self) -> float:
        return sum(s.feature_ms for s in self.stages)


def _decide(probability: float) -> Decision:
    return Decision.END if probability > DECISION_THRESHOLD else Decision.CONTINUE


def run_single(model: LoadedModel, waveform: np.ndarray) -> CascadeResult:
    """Single-context inference: one model, one pass, at its own context length."""
    pred = model.predict(waveform)
    return CascadeResult(
        decision=_decide(pred.probability),
        probability=pred.probability,
        context_used=pred.context_seconds,
        stages=[pred],
        escalated=False,
        single_context=True,
    )


@dataclass
class Cascade:
    """
    A cascade over two or more context-specific checkpoints.

    `models` maps context seconds -> LoadedModel. Each model must have been
    trained at the context it is registered under; the constructor checks this
    rather than trusting the key, because a mismatch here would silently produce
    a cascade whose "cheap" stage costs full price.
    """

    models: dict[float, LoadedModel]
    band: float = PRIMARY_BAND

    def __post_init__(self) -> None:
        if len(self.models) < 2:
            raise ValueError(
                f"A cascade needs at least two context-specific checkpoints; got "
                f"{len(self.models)} ({sorted(self.models)}). One checkpoint cannot "
                f"serve multiple contexts -- its positional embedding is sized for "
                f"exactly one. Use inference.cascade.run_single instead."
            )
        if not 0.0 < self.band < 0.5:
            raise ValueError(f"band must be in (0, 0.5), got {self.band}")
        for context, model in self.models.items():
            if abs(model.context_seconds - context) > 1e-6:
                raise ValueError(
                    f"checkpoint registered under context {context}s was trained at "
                    f"{model.context_seconds}s ({model.checkpoint_path})"
                )

    @property
    def contexts(self) -> list[float]:
        """Registered contexts, cheapest first."""
        return sorted(self.models)

    @property
    def low(self) -> float:
        return DECISION_THRESHOLD - self.band

    @property
    def high(self) -> float:
        return DECISION_THRESHOLD + self.band

    def should_escalate(self, probability: float) -> bool:
        """True while the probability sits inside the uncertain band."""
        return self.low < probability < self.high

    def run(self, waveform: np.ndarray) -> CascadeResult:
        """
        Evaluate contexts cheapest-first, stopping at the first confident stage.

        The longest context always accepts, so the cascade terminates.
        """
        contexts = self.contexts
        stages: list[Prediction] = []
        pred: Prediction | None = None

        for i, context in enumerate(contexts):
            pred = self.models[context].predict(waveform)
            stages.append(pred)
            is_last = i == len(contexts) - 1
            if is_last or not self.should_escalate(pred.probability):
                break

        assert pred is not None  # contexts is non-empty: __post_init__ enforces >= 2
        return CascadeResult(
            decision=_decide(pred.probability),
            probability=pred.probability,
            context_used=pred.context_seconds,
            stages=stages,
            escalated=len(stages) > 1,
            single_context=False,
        )
