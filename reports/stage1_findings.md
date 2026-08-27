# HinglishTurn — Stage 1: Dataset & Reference Audit

**Status:** inspection only. No model trained, no metric claimed.
**Date:** 2026-08-24
**Scope of this document:** verified dataset schema and statistics, verified reference architecture and evaluation methodology, identified weaknesses, falsifiable hypotheses, and a staged experiment plan.

Every number below is tagged with how it was obtained:

- `[VERIFIED-CODE]` — read directly from the cloned reference source.
- `[VERIFIED-API]` — read from the Hugging Face datasets-server API (`/size`, `/statistics`).
- `[PARTIAL-API]` — from a *partial* server-side scan; representativeness not guaranteed.
- `[DERIVED]` — arithmetic on the above; method stated inline.
- `[UNVERIFIED]` — could not be checked in this environment; flagged for Stage 2.

---

## 0. Two blockers found before any modelling

### Blocker 1 — Hugging Face is not reachable from this sandbox

`huggingface.co`, `hf.co`, `cdn-lfs.huggingface.co`, `datasets-server.huggingface.co`, `hf-mirror.com`, S3, GCS, Kaggle and Zenodo are all refused at the egress proxy (`CONNECT tunnel failed, response 403` / connection refused). `git clone https://huggingface.co/...` fails the same way. PyPI and GitHub *are* reachable. `[VERIFIED-CODE: measured with curl]`

Consequence: **the 41.4 GB audio corpus cannot be downloaded into this session.** Dataset *metadata* was obtained through the browsing tool (which uses a different egress path), which is why the statistics below exist — but audio bytes cannot come through that path.

Nothing past Stage 1 (feature extraction, training, evaluation, quantization, demo-on-real-audio) can run here until a data path exists. Options are listed in §9.

### Blocker 2 — compute

This container has 2 vCPU, 7 GB RAM, no GPU. `[VERIFIED-CODE: nproc, free, nvidia-smi]`

Order-of-magnitude estimate for the reference recipe (4 epochs × 270,946 samples, Whisper-tiny encoder over 400 positions): ≈18 GFLOP per training sample (fwd+bwd), ≈1.08 M sample-steps → **hundreds of CPU-hours**. `[DERIVED — arithmetic estimate; a wall-clock measurement was started but the environment interrupted it, so treat as an order of magnitude, not a measurement]`

Conclusion: training must happen on a GPU elsewhere (Colab / Modal / the reference's own `train_modal.py`), or be scoped down to a deliberately reduced subset. This is a scoping decision, not a detail — see §9.

---

## 1. Dataset: verified schema

`pipecat-ai/smart-turn-data-v3.2-train`

| Column | Type | Notes |
|---|---|---|
| `audio` | Audio | 16 kHz mono expected by the pipeline |
| `id` | string | 36 chars, UUID |
| `language` | string label | 23 classes, ISO-639-3 (`eng`, `hin`, `mar`, `ben`, …) |
| `endpoint_bool` | bool | **the training target**: True = complete turn |
| `midfiller` | bool | nullable |
| `endfiller` | bool | nullable |
| `synthetic` | bool | TTS-generated vs human |
| `dataset` | string label | 12 source corpora |
| `spoken_text` | null | **no transcripts present** in the viewer sample `[PARTIAL-API]` |

Single config `default`, single split `train`. The held-out set is a *separate repo*, `pipecat-ai/smart-turn-data-v3.2-test`. `[VERIFIED-API]`

### Size

| | rows | bytes (parquet) | stats coverage |
|---|---:|---:|---|
| v3.2-train | **270,946** | 41,400,926,042 | partial scan of 35,915 rows (13.3%) |
| v3.2-test | **31,527** | — | full (`partial: false`) |

`[VERIFIED-API]`

> **Caveat carried forward:** all v3.2-*train* distributions below come from a 13.3% partial server-side scan. They track the *test* set's full distributions closely (see §2), which is weak evidence of representativeness — but it is not proof, and the full distributions must be recomputed locally in Stage 2 before any claim rests on them.

---

## 2. Dataset: verified statistics

### Label balance — `endpoint_bool`

| split | False (incomplete) | True (complete) | % complete |
|---|---:|---:|---:|
| train `[PARTIAL-API]` | 18,008 | 17,907 | 49.9% |
| test `[VERIFIED-API]` | 15,829 | 15,698 | 49.8% |

Deliberately balanced — the contribution guide asks for a 50:50 split. `[VERIFIED-CODE: docs/data_generation_contribution_guide.md]`
**Implication:** raw accuracy is a meaningful headline metric here, unlike most detection problems. It is also why the reference's per-batch `pos_weight` (§4) is doing almost nothing.

### Auxiliary labels — `midfiller` / `endfiller`

| | NaN | False | True |
|---|---:|---:|---:|
| train midfiller `[PARTIAL-API]` | 7,310 (20.4%) | 13,723 | 14,882 |
| train endfiller `[PARTIAL-API]` | 7,310 (20.4%) | 19,117 | 9,488 |
| test midfiller `[VERIFIED-API]` | 6,741 (21.4%) | 12,112 | 12,674 |
| test endfiller `[VERIFIED-API]` | 6,741 (21.4%) | 16,527 | 8,259 |

**Both auxiliary labels are missing on exactly the same ~21% of rows** (identical NaN counts), i.e. filler annotation is a per-source property, not per-sample. Any multi-task loss must mask these rows, and the ablation must check whether the auxiliary heads are learning *filler* or merely learning *which source corpus a sample came from*. This is the single most likely way for the multi-task result (Model D) to be a false positive.

### Synthetic vs human

| split | human | synthetic | % synthetic |
|---|---:|---:|---:|
| train `[PARTIAL-API]` | 6,257 | 29,658 | **82.6%** |
| test `[VERIFIED-API]` | 5,863 | 25,664 | **81.4%** |

### Source corpora (12, identical set in train and test)

| source | train `[PARTIAL-API]` | test `[VERIFIED-API]` |
|---|---:|---:|
| chirp3_1 | 19,535 | 16,254 |
| chirp3_2 | 8,979 | 8,428 |
| liva_1 | 4,114 | 3,831 |
| midcentury_1 | 1,085 | 1,044 |
| mundo_1 | 493 | 496 |
| human_5 | 469 | 402 |
| rime_2 | 467 | 394 |
| orpheus_endfiller_1 | 214 | 181 |
| orpheus_grammar_1 | 192 | 163 |
| orpheus_midfiller_1 | 180 | 140 |
| chirp3_3_short | 91 | 104 |
| human_convcollector_1 | 96 | 90 |

(Both columns sum exactly to their scan totals — 35,915 and 31,527. `[DERIVED]`)

**~79% of both splits is Chirp3 TTS.** `human_convcollector_1` — the closest thing to real conversational speech — is 90 rows in the entire test set.

### Language distribution

23 languages. Head of the distribution and the Indic tail:

| language | train `[PARTIAL-API]` | train % | test `[VERIFIED-API]` | test % |
|---|---:|---:|---:|---:|
| eng | 8,668 | 24.1% | 7,820 | 24.8% |
| spa | 2,223 | 6.2% | 1,783 | 5.7% |
| rus | 1,702 | 4.7% | 1,468 | 4.7% |
| por | 1,665 | 4.6% | 1,398 | 4.4% |
| nld | 1,650 | 4.6% | 1,398 | 4.4% |
| **hin** | **1,633** | **4.5%** | **1,284** | **4.1%** |
| deu | 1,575 | 4.4% | 1,322 | 4.2% |
| fra | 1,565 | 4.4% | 1,252 | 4.0% |
| **ben** | **1,045** | **2.9%** | **1,000** | **3.2%** |
| **mar** | **885** | **2.5%** | **774** | **2.5%** |

Indic total (hin+mar+ben): **9.9%** of the train scan, **9.7%** of the test set. `[DERIVED]`
Extrapolated to the full train set: ≈12,300 Hindi / ≈7,900 Bengali / ≈6,700 Marathi rows. `[DERIVED — extrapolation from the partial scan; must be recomputed]`

### Duration

| split | min | max | mean | median | std |
|---|---:|---:|---:|---:|---:|
| train `[PARTIAL-API]` | 0.36 s | 32.60 s | 7.62 s | 7.08 s | 3.31 s |
| test `[VERIFIED-API]` | 0.24 s | 30.58 s | 7.68 s | 7.16 s | 3.37 s |

**≈42% of samples in both splits exceed 8 seconds** and are therefore front-truncated by the reference pipeline. `[DERIVED — linear interpolation within the reported 10-bin histograms; train ≈42.1%, test ≈42.8%. Exact counts to be recomputed in Stage 2.]`

Note also that the contribution guide asks for samples "no longer than 16 seconds", yet both splits contain samples above 30 s. `[VERIFIED-CODE + VERIFIED-API]` — a data-hygiene item, not necessarily a bug.

### What the labels actually mean

From the contribution guide `[VERIFIED-CODE]`:

- One speaker, one turn per file.
- *Complete* = finished thought, natural to respond immediately.
- *Incomplete* = speaker likely to continue; must end in a filler, a connective, or "thinking" prosody — and **must not be cut mid-word**.
- Samples should end with **~200 ms of silence**, because Smart Turn only runs *after* a VAD has observed 200 ms of silence.
- Explicit instruction that prosody outranks grammar: a grammatically complete sentence spoken as if still thinking should be labelled incomplete.

This last point is the justification for the whole audio-native approach, and it is also the reason a text-only baseline is not worth building.

---

## 3. What this dataset **cannot** support (and the plan must not pretend otherwise)

These are the honest consequences of §1–§2. Each one kills or reshapes part of the original brief.

1. **There is no Hinglish label, no code-switching label, and no transcript.** `spoken_text` is null. The 1,633/1,284 `hin` rows are Hindi-labelled; whether any of them contain English code-switching is *unknown* and cannot be determined from metadata. Any "Hinglish F1" computed from the `hin` slice would be a mislabelled Indic-language F1. → See §6 for what to do instead.

2. **Endpoint delay is not measurable from this dataset.** Every sample is a pre-segmented clip with a segment-level binary label. There is no ground-truth timestamp for "the moment the speaker finished", so a true endpoint-delay metric cannot be computed. What *is* honestly computable is **policy-induced response latency** — VAD hangover + (re-evaluations × recheck interval) + inference time — which is a property of the decision policy plus measured inference cost, not a fabricated dataset metric. It must be reported under that name.

3. **False interruption rate *is* directly measurable**, and cleanly: it is the false-positive rate on `endpoint_bool = False` samples (model says END, speaker was going to continue). This is the metric the brief cares most about, and it survives intact.

4. **"Modelling the transition, not the label" cannot be trained on this data.** There is no per-frame or per-state annotation and no continuation audio. A temporal state machine can still be *built and evaluated* at the decision layer (hysteresis over a probability trajectory produced by sliding the model over an utterance) — but it is a policy, not a learned transition model, and must be described as such.

5. **82% of the data is TTS.** Prosodic hesitation cues in synthetic speech are generated, not natural. Any robustness claim about real Indian conversational speech rests on `human_5` + `human_convcollector_1` ≈ 492 test rows across *all* languages. This is the largest external-validity threat in the project.

---

## 4. Reference implementation: verified architecture

Cloned from `github.com/pipecat-ai/smart-turn` @ `4786657`. `[VERIFIED-CODE]`

### Model (`train.py: SmartTurnV3Model`)

```
input_features (B, 80, 800)          # 8 s @ 16 kHz, WhisperFeatureExtractor(chunk_length=8)
  → WhisperEncoder (openai/whisper-tiny, config.max_source_positions overridden to 400)
  → last_hidden_state (B, 400, 384)
  → attention pooling: Linear(384→256) → Tanh → Linear(256→1) → softmax over time → weighted sum
  → classifier: Linear(384→256) → LayerNorm → GELU → Dropout(0.1) → Linear(256→64) → GELU → Linear(64→1)
  → sigmoid
```

Loss: `BCEWithLogitsLoss` with `pos_weight = (#neg / #pos)` **computed per batch** and clamped to [0.1, 10].

> **Doc/code discrepancy worth noting in the report:** the README and model card both describe the head as "a linear classifier layer" / "shallow linear classifier". The actual head is attention pooling plus a 3-layer MLP. Not a functional problem, but it means the published description understates the head.

### Input handling (`audio_utils.py`) `[VERIFIED-CODE]`

`truncate_audio_to_last_n_seconds(audio, 8)`: keep the **last** 8 s; if shorter, **zero-pad at the beginning**. Features are then extracted with `padding="max_length", max_length=128000, do_normalize=True`.

Two consequences: (a) the model always sees a fixed 400-position sequence regardless of real speech length, so **inference cost is content-independent**; (b) the ~42% of samples over 8 s lose their beginning.

### Training config `[VERIFIED-CODE]`

`lr 5e-5`, `4 epochs`, `train_batch_size 384`, `warmup_ratio 0.2`, `weight_decay 0.01`, cosine schedule, `eval_steps/save_steps 500`, `load_best_model_at_end=False`.

### Splits `[VERIFIED-CODE: prepare_datasets_ondemand]`

```python
dataset_dict = full_dataset.train_test_split(test_size=0.1, seed=42)
```

A **naive random 90/10 split** of the train repo — no grouping by speaker, TTS voice, source corpus, or text prompt. The v3.2-*test* repo is loaded separately as the external test set.

### Evaluation `[VERIFIED-CODE: benchmark.py, train.py]`

- Fixed **0.5 threshold** everywhere (`preds = (probs > 0.5)`).
- Metrics: accuracy, precision, recall, F1, FP-rate and FN-rate **as a percentage of all samples**, plus per-language and per-dataset breakdowns.
- No calibration, no threshold sweep, no cost-weighted objective, no ROC/PR curve.
- `load_best_model_at_end=False` → the final checkpoint is used, not the best one.

### Latency methodology `[VERIFIED-CODE: benchmark.py]`

- Measured on **`_zero_audio`** — a buffer of zeros, not real speech. Valid here only because the input shape is fixed.
- Reports **p50 / p90 / mean** — note the brief asks for p95; the reference does not measure it.
- Three separate measurements: ONNX inference alone, feature extraction alone, and end-to-end. 100 warmup + 100 runs.
- `ort.SessionOptions` with `inter_op_num_threads = 1`, sequential execution `[VERIFIED-CODE: inference.py]`.

### Quantization `[VERIFIED-CODE]`

`quantize_static`, QDQ format, `QUInt8` activations / `QInt8` weights, per-channel, **Entropy** calibration, `op_types_to_quantize=["Conv","MatMul","Gemm"]`, 1024 stratified calibration samples. ONNX opset 18, dynamic batch dim.

Published artefact sizes: 8 MB int8 / 32 MB fp32, ~8 M parameters. `[UNVERIFIED — from the model card via browsing; not independently measured]`

Published headline "CPU inference in 12 ms" appears in the Daily blog announcement. `[UNVERIFIED — not fetched; two candidate sources listed in §10 for Stage 2]`

---

## 5. Weaknesses of the reference — each stated as a testable claim

| # | Weakness | Evidence | Test that would confirm it |
|---|---|---|---|
| W1 | Model-selection split leaks | `train_test_split(0.1, seed=42)` with no grouping `[VERIFIED-CODE]` | Compare eval-split metrics against grouped-split metrics; measure near-duplicate rate across the boundary |
| W2 | Possible **train↔official-test** contamination | train and test share all 12 source corpora in near-identical proportions; ~79% is one TTS system `[VERIFIED-API]` | Embed all clips, search for cross-split near-duplicates by audio embedding + (if any text is recoverable) prompt overlap |
| W3 | 0.5 threshold is arbitrary | `preds = probs > 0.5` `[VERIFIED-CODE]` | Threshold sweep vs. asymmetric cost; the optimum will almost certainly not be 0.5 given false interruptions cost more |
| W4 | FP and FN treated as equally costly | metric definitions `[VERIFIED-CODE]` | Report cost curve; show the operating point moves |
| W5 | No calibration | absent from repo `[VERIFIED-CODE]` | ECE + reliability diagram on the fp32 model; then again post-int8 |
| W6 | Per-batch `pos_weight` on a 50:50 dataset injects noise | code + label balance `[VERIFIED-CODE + API]` | Ablate: fixed weight vs per-batch weight, same seed |
| W7 | Latency measured on silence | `_zero_audio` `[VERIFIED-CODE]` | Re-measure on real audio; expected to match (fixed shape) — a *negative* result worth publishing |
| W8 | Fixed 8 s context wastes compute on short turns | fixed (80,800) input `[VERIFIED-CODE]`; ~47% of samples are under 6.8 s `[DERIVED]` | Measure encoder latency at 2 s / 4 s / 8 s context — this is the only honest route to "adaptive compute" (§7) |
| W9 | 42% of samples front-truncated | duration histograms `[DERIVED]` | Stratify accuracy by >8 s vs ≤8 s; if no gap, truncation is benign and should be reported as such |
| W10 | Indic + human data is thin | 9.7% Indic, 492 human test rows `[VERIFIED-API]` | Report confidence intervals on every Indic slice; small-n slices will have wide bars |

---

## 6. The Hinglish problem — the honest position

The brief's centre of gravity is Hinglish. The dataset does not contain a Hinglish label, code-switch annotation, or transcripts. Three options, in order of preference:

**Option A (recommended) — split the claim in two, and never merge the numbers.**

1. **Indic slice benchmark** — `hin` / `mar` / `ben` subsets of the *official* v3.2-test, further stratified by filler condition, duration bucket, synthetic/human, and hard-negative membership. This is fully label-backed, directly comparable to the reference, and needs no new data. Call it what it is: an *Indic-language* slice, not Hinglish.
2. **HinglishTurnBench** — a genuinely code-switched evaluation set, built and released *separately*, with its own provenance statement, never averaged into the main table. Construction paths, best first:
   - real recordings contributed by consenting speakers (highest value, slowest);
   - an openly-licensed Hinglish/code-switched speech corpus, if one is reachable and its license permits redistribution;
   - TTS-synthesised code-switched utterances — cheap, but then it is a *synthetic* benchmark and every reported number carries that label, and it can only ever support relative comparisons between our own models, never a claim about real speakers.

**Option B** — treat "Indian conversational speech" as the target and drop the Hinglish framing. Defensible, weaker story, but zero risk of overclaiming.

**Option C** — claim Hinglish from the `hin` slice. **Rejected.** It would be an unverified claim, and it is exactly the kind of thing a reviewer at Shiprocket will probe.

A concrete first step that costs nothing: run a Whisper-tiny/base *transcription* pass over the `hin`/`mar` slices and measure how often Latin-script English tokens appear. That turns "is there code-switching in here?" from a guess into a measurement, and it is the first Stage-2 task I would run once data access exists.

---

## 7. Where the genuine innovations survive contact with the data

Filtering the original 42-section brief against §3 and §5. Kept, reshaped, or cut:

**Kept, and well-supported:**

- **Asymmetric-cost operating point selection (W3, W4).** Directly measurable, unambiguously correct, and the reference does none of it. Highest value per unit of effort.
- **Grouped / leakage-audited splits (W1, W2).** If cross-split near-duplicates exist, that finding alone is a strong submission result — and it would recontextualise the reference's published accuracy.
- **Calibration (W5).** ECE before/after temperature scaling, and critically **after int8 quantization** — quantization is where calibration usually breaks, and the reference never checks.
- **Hard-negative mining.** Constructible without new labels: mine incomplete/complete pairs that are nearest neighbours in encoder embedding space but have opposite labels. Fully automatic, and gives a slice where the reference model should visibly struggle.
- **Adaptive compute — reshaped (W8).** The reference's input is a fixed 400-position tensor, so early-exit on a fixed input saves *nothing*. The only real saving is **variable context length**: run a 2 s-context pass first (≈100 encoder positions), escalate to the 8 s pass only when the short-context probability is in the uncertain band. Encoder self-attention is quadratic in positions and the feed-forward stack linear, so the cheap path should be several times cheaper — *should*, and it must be measured before it is claimed.
- **Decision hysteresis.** A policy layer, honestly labelled as a policy layer, evaluated by sliding the model over an utterance.

**Kept but at risk of a false-positive result:**

- **Multi-task filler heads.** The identical NaN pattern (§2) means the auxiliary labels partly encode source identity. Must be ablated with a source-held-out split, or the "auxiliary supervision helps" conclusion is unsafe.
- **Acoustic-feature fusion.** F0, energy slope, ZCR are all recoverable from the same log-mel the encoder already sees; the prior that a 4-layer transformer cannot extract them is weak. Worth one clean experiment, and I expect a negative result — which is worth reporting.

**Cut or downgraded:**

- **Learned transition/state model** — no temporal labels (§3.4). Downgraded to a decision policy.
- **Ground-truth endpoint delay** — not measurable (§3.2). Replaced by policy-induced response latency, explicitly named.
- **Three separate submission variants** — premature. One codebase, three *configs*, and only if the Pareto measurements justify all three points.

---

## 8. Experiment plan

Each experiment states the hypothesis and **what result would falsify it**. Nothing enters the final report as a win without passing its own falsification test.

### Stage 2 — infrastructure + data audit (no modelling)
- **S2.1** Full local recompute of every §2 statistic (the partial-scan caveat disappears here). Output: `reports/dataset_audit.md`, `reports/dataset_stats.json`, plots.
- **S2.2** Leakage audit (W1, W2): audio-embedding near-duplicate search within train, and **across train ↔ official test**. Output: duplicate-rate table.
- **S2.3** Grouped split construction. Group key candidates: source corpus, TTS voice (if recoverable), duration/text cluster. Keep official test untouched.
- **S2.4** Code-switch measurement on `hin`/`mar` (§6) — turns the Hinglish question into a number.
- **S2.5** Feature cache: precompute log-mel once. This is the single biggest determinant of iteration speed for every later stage.

### Stage 3 — baselines
- **A0 VAD heuristic.** Silence-duration + energy rule, threshold tuned on validation. *Hypothesis: silence alone lands near chance on a 50:50 set, because both classes end in ~200 ms of silence by construction. Falsified if A0 exceeds ~60% accuracy* — which would itself be an important finding about the data.
- **A1 Reference reproduction.** Exact reference recipe. *Hypothesis: reproduces published accuracy within a small margin. Falsified if it does not — in which case the gap is investigated before anything is built on top.* This experiment is non-negotiable; everything downstream is measured against it.

### Stage 4 — decision-layer work (highest value, no retraining)
Run entirely on A1's outputs:
- **A5a** threshold sweep + asymmetric cost curve (W3, W4)
- **A6** calibration: temperature scaling, ECE, reliability diagrams, and the fp32→int8 comparison (W5)
- **A5b** hysteresis policy over sliding-window probability trajectories

*These produce publishable results without a single additional training run — which matters given §0 Blocker 2.*

### Stage 5 — architecture ladder
- **A2 temporal module** — candidates compared head-to-head under identical budget: depthwise-separable temporal conv, GRU, gated pooling. *Falsified if none beats A1's hard-negative F1 by more than seed noise (≥3 seeds).*
- **A3 multi-task** — with masked auxiliary loss and a source-held-out check (§7). *Falsified if the gain disappears under source-held-out evaluation.*
- **A4 acoustic fusion** — *expected to fail; reported either way.*

### Stage 6 — adaptive compute
- **A5c** two-context cascade (2 s → 8 s). Measured against always-8 s on: accuracy, false-interruption rate, mean/p50/p95 latency, and escalation rate. *Falsified if the cheap path's escalation rate is so high that mean latency does not drop, or if false interruptions rise.*

### Stage 7 — compression + Pareto
- **A8** int8 static quantization mirroring the reference recipe, plus the calibration re-check. Accuracy/size/latency Pareto front across all surviving variants.

### Stage 8 — benchmarks, demo, report
HinglishTurnBench (§6), error-analysis pipeline, Gradio demo, README, technical report, model card.

### Measurement protocol (fixed now, before any result exists)
- Every metric with n and a 95% CI (Wilson for proportions); Indic slices are small and the bars will be wide.
- Every architecture claim over ≥3 seeds; single-seed differences are not results.
- Latency: p50/p90/**p95**, on real audio *and* on zeros, with the CPU named, 100 warmup + ≥500 runs, `inter_op_num_threads=1` to match the reference.
- Official v3.2-test is touched **once per final model**. All tuning happens on the grouped validation split.
- `reports/experiment_matrix.csv` is append-only, one row per run, keyed to a config hash and a git SHA.

---

## 9. Decisions required before Stage 2

**D1 — data path** (hard blocker). Choose one:
- (a) I produce the complete, runnable repo here; you execute the data-touching stages on Colab/Modal/your own box and return logs + metrics for me to analyse.
- (b) You stage a subset locally — e.g. the Indic slices plus a sample of `eng` — into this session, and I run a genuinely scoped end-to-end pipeline on it.
- (c) Retry in an environment whose egress allows `huggingface.co`.

**D2 — training compute.** GPU (Colab/Modal, ~hours) or CPU-only scoped subset (deliberately reduced, honestly reported)?

**D3 — Hinglish position.** §6 Option A (Indic slice + separate, separately-reported HinglishTurnBench) or Option B (drop the Hinglish framing)?

---

## 10. Items still unverified — carried into Stage 2

- Published Smart Turn v3 accuracy / per-language table. The model card carries no benchmark table; two candidate sources not yet fetched: `daily.co/blog/announcing-smart-turn-v3-with-cpu-inference-in-just-12ms/` and `daily.co/blog/improved-accuracy-in-smart-turn-v3-1/`. **No reference number is quoted anywhere in this document, and none will be until it is fetched and attributed.**
- Full (non-partial) v3.2-train distributions.
- Exact count of samples over 8 s (currently interpolated from histograms).
- Whether `spoken_text` is null for *all* 270,946 rows or only the viewer sample.
- Audio feature `sampling_rate` / `decode` fields (the browsing quota was exhausted before this call).
- Whether any speaker/voice identifier is recoverable, which determines how good the grouped split in S2.3 can be.
- Wall-clock CPU training throughput (§0 Blocker 2 estimate is arithmetic, not measured).
