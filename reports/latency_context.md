# Measured: inference cost vs. context length

**What this settles:** whether the adaptive-compute idea (experiment A5c) is worth building at all, and what its failure threshold is. It is measurable today because latency of a fixed-shape dense network is weight-independent — so random weights give the same timings as trained ones. **No accuracy number appears in this document**; none can be produced without the corpus.

Reproduce:

```bash
python -m benchmarks.latency --heads reference --contexts 8 4 2 1 --runs 60  --warmup 10
python -m benchmarks.latency --heads reference --contexts 8 2     --runs 100 --warmup 20 --onnx
```

Raw output: `reports/latency_context.json`, `reports/latency_onnx.json`.

## Hardware and settings

| | |
|---|---|
| CPU | Intel Xeon @ 2.80 GHz (shared cloud vCPU) |
| cores | 2 |
| threads used | 1 (`torch.set_num_threads(1)`; ORT `intra_op = inter_op = 1`) |
| torch / ORT | 2.13.0 / 1.25.0 |
| batch size | 1 |
| protocol | 20–30 warmup + 60–100 timed runs, `time.perf_counter` |

Single-threaded, on a shared 2-vCPU cloud instance. These are **not** comparable to the reference project's published CPU figures — different hardware, different thread budget. They are only compared *to each other*, which is all the design question needs.

## Architecture reproduction check

Building the reference head from `train.py` gives **8,000,386 parameters**, and ONNX export gives **30.5 MB fp32 / 8.2 MB int8**. The published model card states ~8 M parameters and 32 MB / 8 MB. The re-implementation matches on both counts — evidence that the reproduction in `models/` is faithful before anything is trained.

## Result 1 — cost scales with context length, roughly linearly

PyTorch fp32, 1 thread:

| context | encoder positions | p50 ms | p90 ms | p95 ms | vs 8 s |
|---|---:|---:|---:|---:|---:|
| 8 s | 400 | 91.60 | 95.83 | 96.84 | 1.00× |
| 4 s | 200 | 41.24 | 44.56 | 45.42 | 0.45× |
| 2 s | 100 | 21.86 | 23.29 | 23.80 | **0.24×** |
| 1 s | 50 | 14.86 | 17.92 | 18.99 | 0.16× |

Halving the context roughly halves the cost from 400→200→100 positions, then flattens (100→50 gives only 1.47×) as fixed overhead starts to dominate. At these sequence lengths the feed-forward and convolution stacks dominate over quadratic attention, so there is no super-linear win to be had — but the linear one is large and real.

Log-mel extraction scales the same way and is small either way: 4.09 ms at 8 s, 1.22 ms at 2 s (p50).

## Result 2 — ONNX and int8

| context | precision | size MB | p50 ms | p90 ms | p95 ms |
|---|---|---:|---:|---:|---:|
| 8 s | fp32 | 30.52 | 73.93 | 79.24 | 81.08 |
| 8 s | int8 dynamic | 8.21 | 58.32 | 60.16 | 61.57 |
| 2 s | fp32 | 30.08 | 17.52 | 18.17 | 18.27 |
| 2 s | int8 dynamic | 7.76 | 14.16 | 14.66 | 15.33 |

Two observations:

1. **ONNX Runtime beats PyTorch by ~1.24× at 8 s** (73.93 vs 91.60 ms p50) on identical weights. Worth having in the report as a free win that costs no accuracy.
2. **int8 buys size, not much speed:** 3.7× smaller but only 1.27× faster. That is characteristic of *dynamic* quantization, which leaves activations in fp32 and re-quantizes per call. The reference uses **static QDQ with 1024 calibration samples**, which should do better — but that needs real audio, so it cannot be measured here. Every int8 number above is labelled dynamic for that reason, and must be re-measured under the static recipe before it enters the final table.

Shortening the context also shrinks the file slightly (30.52 → 30.08 MB): the only context-dependent parameter is the positional embedding, 400×384 vs 100×384 floats.

## Result 3 — the cascade's break-even point

This is the number that decides experiment A5c. Using the int8 figures:

```
short (2 s) = 14.16 ms      full (8 s) = 58.32 ms      ratio = 0.243
mean relative cost of the cascade ≈ 0.243 + escalation_rate
```

So the two-stage cascade is cheaper than always running the 8 s model **only while fewer than ~75.7% of turns escalate**. (It costs the short pass on every turn, plus the full pass on escalations.)

**Falsification criterion for A5c, fixed now, before any data:** measure the escalation rate on the validation split. If it exceeds 0.757, the cascade is slower than the baseline and gets written up as a negative result. If it lands where uncertainty bands usually do — 15–30% — expected latency falls to roughly **0.39–0.54× of always-8s**, i.e. p50 in the region of 23–31 ms rather than 58 ms, at the cost of whatever accuracy the 2 s context loses on the non-escalated majority.

That second cost is the real risk and is not yet measured: a 2 s window may be enough for a short "yes", and clearly insufficient for a long sentence whose completion cue depends on earlier context. The A5c experiment must report accuracy on the non-escalated subset separately, or the latency win is meaningless.

This break-even arithmetic is pinned in `tests/test_decision_and_calibration.py::test_cascade_breakeven_matches_measured_cost_ratio` so it cannot silently drift.

## What this changes in the plan

- **W8 confirmed.** The reference's fixed (80, 800) input does make cost content-independent, and shorter context is the only lever that actually moves it. Early exit over a fixed input would have saved nothing.
- **A5c is worth building** — the cheap path is 4.1× cheaper, and the break-even escalation rate is high enough that a normal uncertainty band clears it comfortably.
- **Report p95, not p90.** Costs nothing; the reference benchmark omits it.
- **Use ORT for all reported latency**, and state thread count and CPU model next to every figure.
