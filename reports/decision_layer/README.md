# Decision-layer artifacts — RECOVERED, not recomputed

**Status: recovered from Colab notebook cell outputs.** The runtime that produced
these numbers expired; the prediction parquets, feature caches and checkpoints
they were computed from no longer exist. Nothing in this repository recomputes
them, and no test asserts them. They are a record of past runs.

## `adaptive_cascade_2_4_6_8.csv`

Validation sweep of the cascade's escalation band. Partial: the original sweep
ran `band` from 0.02 to 0.30 in 0.01 steps; the notebook printed only the ten
lowest-mean-context rows and the Pareto frontier, so **14 of ~29 rows survived**.
The missing rows are the higher bands, which are strictly worse on mean context.

Columns:

| column | meaning |
|---|---|
| `band` | escalation half-width; escalate while `0.5 - band < p < 0.5 + band` |
| `low`, `high` | the band edges |
| `f1`, `accuracy` | at decision threshold 0.5 |
| `false_interruption_rate` | FP / (turns where the speaker continued) — the metric that matters most |
| `unnecessary_wait_rate` | FN / (turns where the speaker finished) |
| `escalate_N_to_M` | fraction of turns reaching each stage |
| `mean_context_seconds` | mean context actually evaluated |

## How to read the result

Against always-8s (F1 0.75330, FI 0.28957, mean context 8.0s), the band-0.07
operating point gives F1 0.755411 and FI 0.292753 at mean context 2.588s.

So the cascade holds F1 roughly level while cutting mean *context* by ~68%. Two
honest caveats:

1. **Mean context is not mean latency.** An escalated turn pays for every stage
   it ran through. `scripts/measure_demo_latency.py` measures the real
   arithmetic on your hardware; on the CPU used here a fully-escalated 4-stage
   turn costs ~2.3x a single 8s pass.
2. **The differences are small relative to the evidence.** F1 0.7554 vs 0.7533
   is 0.2 points on one validation split with one seed per context. The
   three-seed spread of the 8s model alone was 0.7425–0.7593 — wider than the
   cascade's apparent gain. The defensible claim is "no worse, much less
   context", not "better".

## What is missing

- The per-context checkpoints (`a1_ctx2/4/6_62500`) and their prediction
  parquets. The cascade cannot be re-run without retraining all four.
- Confidence intervals on the sweep rows. `evaluation/metrics.py` computes
  Wilson intervals; the sweep as run did not record them.
- Any test-set number. Everything here is validation.
