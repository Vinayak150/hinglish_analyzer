# HinglishTurn

Audio-native turn detection for voice agents, built on the Smart Turn v3.2 corpus, with a focus on **the decision, not just the label**: when should the agent actually start speaking, given that cutting a user off costs far more than answering half a second late?

> **Status: infrastructure complete; models trained, but the weights and their prediction artifacts did not survive.** The experiment ladder was run on a 62,500-sample development split — those results are recovered from notebook outputs into [`reports/validation_freeze.json`](reports/validation_freeze.json) and are labelled **RECOVERED**, meaning transcribed from a past run and *not* reproducible from this repository without retraining. No checkpoint is committed. See [Current state](#current-state).
>
> The demo's inference path was rebuilt after an audit found it was not feeding the model the features it was trained on. Details and measurements: [`docs/AUDIT.md`](docs/AUDIT.md).

---

## What this is about

Turn detection decides whether a speaker has finished or is mid-thought. VAD can't do it — it only knows speech from silence, and in this corpus *every* clip ends in ~200 ms of silence by construction, whether the speaker was done or not. The cue is prosodic and linguistic: a falling contour and a completed clause versus a drawn-out syllable and a dangling connective.

The reference implementation ([pipecat-ai/smart-turn](https://github.com/pipecat-ai/smart-turn)) solves this well: a Whisper-tiny encoder, attention pooling, an MLP head, ~8 M parameters, 8 MB quantized. This project reproduces it faithfully and then goes after the parts it leaves on the table.

## The three things this adds

**1. The operating point is a decision, not a default.**
The reference thresholds at `probability > 0.5` everywhere. That embeds a claim that a false interruption costs the same as a delayed response — which is false for every voice agent ever shipped. `inference/decision.py` replaces it with an explicit asymmetric cost model and reports the whole trade-off curve. Threshold selection happens on validation and is applied unchanged to test; `evaluation/evaluate.py` refuses to do it the other way round.

**2. The development sample is stratified, not sliced.**
The corpus ships as 83 parquet shards written per source, so taking the first N
rows returns one TTS generator's output. `training/sampling.py` builds a
deterministic stratified sample instead — proportional (largest-remainder)
allocation across the joint distribution of `endpoint_bool` x `language` x
`synthetic` x `dataset` x filler-annotation-availability, refined with duration
bucket once features are cached, with Indic protection. Selection order comes from
`sha1(seed:id)`, so the sample depends only on the set of ids and the seed — not
on shard order. Sanity checks **exit non-zero** if any dimension drifts, so a
skewed sample aborts the run rather than quietly training.

**3. The split is audited for leakage.**
The reference splits with `train_test_split(test_size=0.1, seed=42)` — uniformly at random, no grouping. About 79% of the corpus is two Chirp3 TTS runs, and train and test share all twelve source corpora in near-identical proportions. `training/splits.py` builds content-clustered groups (connected components of a near-duplicate graph) so that near-identical clips can't straddle the boundary, and screens for cross-split duplicates. `configs/a1_reference.yaml` and `configs/a1_reference_grouped.yaml` differ *only* in the split, so the gap between them is the measurement.

**4. Adaptive compute that actually saves compute.**
The reference always feeds a fixed (80, 800) tensor, so inference cost is content-independent and early exit would save nothing. The only real lever is **shorter context**. Measured on this repo's benchmark:

| context | encoder positions | ONNX int8 p50 | vs 8 s |
|---|---:|---:|---:|
| 8 s | 400 | 58.32 ms | 1.00× |
| 2 s | 100 | 14.16 ms | **0.24×** |

So a cascade — cheap 2 s pass, escalate to 8 s only when uncertain — is cheaper than always-8 s **while fewer than 75.7% of turns escalate**. That number is the pre-registered falsification criterion for the experiment, pinned in a unit test. Full write-up: [`reports/latency_context.md`](reports/latency_context.md).

## What the data can't support

Stated up front, because the honest version of this project is more useful than the impressive one. Full detail in [`reports/stage1_findings.md`](reports/stage1_findings.md).

- **No Hinglish label, no code-switch annotation, no transcripts** (`spoken_text` is null). The Hindi/Marathi/Bengali slices are ~9.7% of the corpus and are *Indic-language* slices, not Hinglish slices. A separate `HinglishTurnBench` with its own provenance is the honest way to make a code-switching claim, and it is never averaged into the headline table.
- **Endpoint delay is not measurable.** Every sample is a pre-segmented clip with a segment-level label; there is no ground-truth "moment the speaker finished". What this project reports instead is *policy-induced response latency* — VAD hangover plus re-evaluation waits plus measured inference cost — under that name.
- **False interruption rate is measurable**, and cleanly: the false-positive rate conditioned on clips where the speaker was going to continue. This is the metric that matters most and it survives intact.
- **82% of the corpus is TTS.** The human, conversational slice is ~492 rows in the entire test set. Any claim about real Indian conversational speech rests on that, and confidence intervals are reported everywhere for exactly this reason.

## Repository map

```
models/          backbone (variable-context Whisper-tiny encoder) + heads (A1–A3 candidates)
training/        data cache, stratified sampling, grouped splits + leakage audit, losses, train loop
evaluation/      metrics with Wilson CIs, calibration, full evaluation harness
inference/       cost model, threshold sweep, adaptive decision policy, cascade config
benchmarks/      A0 VAD baseline, CPU latency benchmark
scripts/         data prep, dataset audit, ONNX export + int8, synthetic smoke corpus,
                 feature-parity check, end-to-end latency
configs/         one YAML per experiment; a diff between two is that experiment's variable
reports/         findings and measurements
docs/            AUDIT.md — the demo inference-path forensic audit
tests/           227 tests; everything that does not require the corpus
demo.py          Gradio microphone/upload demo
```

`inference/` in detail — this is where the audit landed:

```
inference/features.py    THE feature path. Imports training/data.py rather than
                         reimplementing it, so train/inference parity is structural.
inference/audio_io.py    Decode + resample + validate, with a named failure taxonomy.
inference/runtime.py     Checkpoint loading, CPU/CUDA selection, timed prediction.
inference/cascade.py     Multi-context cascade — requires one checkpoint per context.
inference/decision.py    Cost model, threshold sweep, streaming hysteresis policy.
```

## The demo

```bash
pip install -r requirements-demo.txt     # ~4 packages, not the full training stack
export PYTHONPATH=.
python demo.py                           # auto-discovers a checkpoint under output/
```

Then open the printed URL and record or upload audio. Explicit forms:

```bash
python demo.py --checkpoint output/a1_ctx8_seed43_62500/best.pt
python demo.py --device cpu --no-share --port 7860
python demo.py --checkpoint ctx2.pt --checkpoint ctx4.pt \
               --checkpoint ctx6.pt --checkpoint ctx8.pt    # cascade
```

**Device selection is automatic** — CUDA when `torch.cuda.is_available()`, CPU
otherwise. No code edit, no environment variable. Checkpoints are always read
with `map_location="cpu"` and moved afterwards, so a GPU-trained checkpoint
loads on a CPU-only machine.

### Getting a checkpoint

Trained weights are **not committed**. Each is ~30.5 MB — small enough for git,
but they are build artifacts, not source, and `output/` is gitignored for the
same reason `data/cache/` is. Options:

1. Train one: `python -m training.train --config configs/a1_reference.yaml`
   (requires the corpus and a feature cache — see [Running it](#running-it)).
2. Drop an existing `best.pt` at `output/<run-name>/best.pt`; the demo finds it.
3. Point at one directly with `--checkpoint`.

If none is found the demo exits with instructions rather than a traceback.

### What the demo claims, and what it does not

- It runs a checkpoint **at that checkpoint's own trained context length**. It
  never front-pads a clip to fake a shorter context — see below.
- Features come from `inference/features.py`, which calls the training code, so
  what the model sees at inference is what it saw during training.
- The probability shown is the **raw sigmoid**. It is not temperature-scaled;
  the fitted temperature (0.927) applies to the validation split it was fitted
  on.
- Latency shown is measured on your machine for your audio. It is not a
  published benchmark number.

### The 2s → 4s → 6s → 8s cascade

Real, and validated — but it needs **four separately trained checkpoints**, one
per context. It is not a policy you can layer over one model.

`models/backbone.py` sizes the encoder's positional embedding from
`context_seconds`: an 8s model has 400 positions and accepts exactly 800 mel
frames. Handing it 200 frames raises

```
ValueError: Whisper expects the mel input features to be of length 800, but found 200.
```

Padding to 800 does not fix this — it runs the full 8s encoder (so the "cheap"
stage costs full price) on six seconds of synthetic silence the model never saw
in training. With one checkpoint the demo runs single-context and says so.

Escalation is not free. On the CPU measured here a fully-escalated four-stage
turn costs ~2.3x a single 8s pass; the diagnostics panel reports the evaluation
count and per-stage cost so this is visible rather than assumed.

```bash
python -m scripts.measure_demo_latency        # end-to-end, your hardware
python -m scripts.check_feature_parity        # reproduces the audit's headline measurement
```

## Reading corpus metadata

The seven non-audio columns are read with parquet column projection — a few MB
instead of 41 GB — in parallel across shards, with per-shard progress and a disk
cache. The naive `pyarrow.dataset(...).to_table(columns=...)` issues one range
request per column chunk per row group (~10,000 for this corpus) inside a single
blocking C++ call: ~25 minutes with no output. `scripts/diagnose_parquet_reads.py`
measures the difference; `--benchmark-shards 1 5 10` predicts runtime before
committing to a full read.

## Running it

Requires network access to `huggingface.co` for the data steps.

```bash
pip install -r requirements.txt
export PYTHONPATH=.

# 1. audit before modelling
python -m scripts.audit_data --dataset pipecat-ai/smart-turn-data-v3.2-train

# 2. build feature caches (see prepare_data docstring for disk footprint)
python -m scripts.prepare_data --dataset pipecat-ai/smart-turn-data-v3.2-train --out data/cache/train
python -m scripts.prepare_data --dataset pipecat-ai/smart-turn-data-v3.2-test  --out data/cache/test

# 3. baseline, then the ladder
python -m benchmarks.vad_baseline --train-cache data/cache/train --eval-cache data/cache/test
python -m training.train --config configs/a1_reference.yaml

# 4. evaluate (tunes on val; test needs an explicit --threshold from a val run)
python -m evaluation.evaluate --checkpoint output/a1_reference/best.pt \
    --cache data/cache/train --split val

# 5. export, quantize, and re-check accuracy AFTER quantization
python -m scripts.export_onnx --checkpoint output/a1_reference/best.pt \
    --mode static --calibration-cache data/cache/train --verify-cache data/cache/test
```

`scripts/run_ladder.sh` runs the whole sequence. `make test` runs the unit tests; `make bench` runs the latency benchmark (no data needed).

### Without the corpus

The pipeline can be exercised end to end on a synthetic caricature corpus, to shake out plumbing bugs before spending GPU time:

```bash
python -m scripts.make_synthetic_corpus --n 400 --context-seconds 2
python -m training.train --run-name smoke --head reference --context-seconds 2 \
    --train-cache data/cache/synthetic_train --batch-size 16 --num-epochs 8 \
    --group-key cluster --num-workers 0
```

**No number from the synthetic corpus may appear in any report.** Its labels are encoded directly in the energy contour; a model fitting it has learned nothing about turn-taking. It exists to prove the code runs.

## Current state

**Verified in this repository, today:**

- Reference architecture reproduced — **8,000,386 parameters, 30.5 MB fp32 / 8.2 MB int8**, matching the published ~8 M / 32 MB / 8 MB.
- Latency measured across context lengths and precisions ([`reports/latency_context.md`](reports/latency_context.md)).
- **227 tests pass** (226 passed, 1 skipped for want of a CUDA device) covering the decision layer, cost model, calibration maths, stratified sampler, shard streaming, feature parity, audio intake, checkpoint loading and cascade control flow.
- Demo verified end to end on CPU: launches, binds, serves HTTP 200, and returns decisions for 1s / 3s / 8s / stereo-48kHz / mono-44.1kHz / 8kHz-FLAC audio, with silence and malformed input correctly rejected by name.
- End-to-end latency measured on this machine ([`reports/demo_latency_cpu.json`](reports/demo_latency_cpu.json)), 4 torch threads, CPU, 3s clip:

  | context | mel frames | features p50 | forward p50 | total p50 | total p95 |
  |---|---:|---:|---:|---:|---:|
  | 2s | 200 | 1.91 ms | 13.49 ms | 15.45 ms | 18.54 ms |
  | 4s | 400 | 2.84 ms | 18.92 ms | 22.48 ms | 32.97 ms |
  | 6s | 600 | 3.82 ms | 25.89 ms | 29.66 ms | 37.55 ms |
  | 8s | 800 | 4.45 ms | 44.89 ms | 49.02 ms | 60.12 ms |

  These are this machine's numbers, not a claim about production hardware. The repository does not describe itself as real-time or production-ready; no measurement here supports that.

**Recovered, not reproducible here** — see [`reports/validation_freeze.json`](reports/validation_freeze.json):

- The A0–A4 ladder was run on a 62,500-sample development split. Best model: A1 reference at 8s, three-seed mean F1 **0.7517** (seeds 42/43/44: 0.7533 / 0.7593 / 0.7425), against a VAD baseline of 0.5255.
- Cascade at band 0.07: F1 0.7554, false-interruption rate 0.2928, mean context 2.59s vs always-8s F1 0.7533 / FI 0.2896. The defensible reading is *no worse, much less context* — the cascade's 0.2-point F1 gain is smaller than the 8s model's own three-seed spread.
- Natural-speech accuracy is **17.5 points below** synthetic (0.601 vs 0.776) on a corpus that is ~82% TTS.

**Not done:**

- No checkpoint is committed, and the four per-context cascade checkpoints no longer exist — the cascade cannot be re-run without retraining all four.
- The rebuilt inference path has not been run against real trained weights. Feature parity with training is proven; that predictions are *good* is not.
- No CUDA execution in this audit. The device path is written and tested, but the CUDA/CPU parity test skipped for want of a GPU.
- `HinglishTurnBench` and the technical report are not built. No test-set number exists anywhere.

## Reference

Built against [pipecat-ai/smart-turn](https://github.com/pipecat-ai/smart-turn) (BSD-2-Clause) and the `pipecat-ai/smart-turn-data-v3.2-{train,test}` datasets. The reference architecture, training recipe, and evaluation methodology were read from source, not assumed — see [`reports/stage1_findings.md`](reports/stage1_findings.md) §4 for the verified details.
