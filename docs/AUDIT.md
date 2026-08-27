# Forensic audit — demo inference path

Scope: why the interactive demo produced errors and, worse, why the runs that
*didn't* error were also wrong. Every claim below is traceable to a file in this
repository or to a reproducible measurement; the reproduction command is given
next to each.

---

## Summary

Five defects, four of them independent. Only one of the five ever produced a
visible error message — which is why patching the visible errors one at a time
never converged.

| # | Defect | Class | Visible? |
|---|---|---|---|
| 1 | Inference features were not the training features | training/inference mismatch | **No** — produced a plausible number |
| 2 | One 8s checkpoint used for a 4-context cascade | model architecture mismatch | Yes — `ValueError` on frame count |
| 3 | Undeclared `resampy` dependency | environment | Yes — `ModuleNotFoundError` |
| 4 | Thresholds presented as validated were dataclass defaults | documentation / integrity | **No** |
| 5 | Incomplete call graph (`predict_context` undefined) | software bug | Yes — `NameError` |

Defect 1 is the important one. The others stop the program; defect 1 lets it run
and return a confident-looking probability that means nothing.

---

## 1. The features the model received were not the features it was trained on

**Class:** training/inference mismatch. **Confirmed by measurement.**

### What training does

`training/data.py::extract_features` is the only place features are ever built
for training:

```python
fe = WhisperFeatureExtractor(chunk_length=int(context_seconds))
out = fe(truncate_or_pad(audio, context_seconds),
         sampling_rate=16000, padding="max_length",
         max_length=int(context_seconds * 16000),
         truncation=True, do_normalize=True)
```

That transform is: waveform normalised to zero mean / unit variance, STFT
(n_fft 400, hop 160), 80 slaney mel bins, **log10**, dynamic range clamped to 8
decades below the clip maximum, then rescaled `(x + 4) / 4`.

### What the demo did

```python
mel = librosa.feature.melspectrogram(y=waveform, sr=16000, n_fft=400,
                                     hop_length=160, n_mels=80, power=2.0)
logmel = np.log(np.maximum(mel, 1e-10))          # natural log, no clamp, no rescale
```

with an explicit comment declining to normalise amplitude, "because the trained
model may depend on the original energy distribution" — the exact opposite of
what `do_normalize=True` does.

### The measurement

```bash
python -m scripts.check_feature_parity
```

On an identical 3s waveform:

| | range | mean | std | frames |
|---|---|---|---|---|
| training | `[-0.18, 1.82]` | 0.12 | 0.42 | 800 |
| demo | `[-23.03, 3.60]` | **-17.16** | 7.69 | 801 |

- **mean absolute difference: 17.31 feature units**, on inputs whose entire
  training range spans about 2 units.
- **correlation 0.98** — which is exactly why this was invisible. The features
  had the right *shape*; they were on a completely different *scale*. A high
  correlation with a 17-unit offset is still garbage input to a network with
  learned biases and LayerNorms.

Gain invariance, same script:

| path | same clip at 8x vs 0.05x gain |
|---|---|
| training | max difference **0.000245** |
| demo | max difference **10.15** |

So under the demo, microphone level alone changed the prediction. Under
training, it cannot.

### Fix

`inference/features.py` *imports* `training.data.extract_features` rather than
reimplementing it. Parity is a property of the import graph. Pinned by
`tests/test_feature_parity.py::test_inference_features_are_identical_to_training_features`,
which asserts bit-equality, not closeness.

---

## 2. A single 8-second checkpoint cannot run a 2/4/6/8-second cascade

**Class:** model architecture mismatch. **Confirmed.**

`models/backbone.py` sets `max_source_positions` from `context_seconds`:

```
n_mel_frames    = seconds * 100
encoder_positions = n_mel_frames / 2      # conv2 has stride 2
```

An 8s model has a learned positional embedding with exactly 400 rows and
accepts exactly 800 mel frames. 200 frames have nowhere to sit:

```
ValueError: Whisper expects the mel input features to be of length 800,
            but found 200.
```

This is the encoder correctly refusing an input it has no embedding for. It is
**not** a padding bug, and padding to 800 does not fix it — it changes the
question. Padding a 2s clip to 800 frames:

- runs the **full** 8s encoder, so the "cheap stage" costs full price, defeating
  the entire purpose;
- feeds the model six seconds of digital silence, which its training
  distribution never contained.

That is strictly worse than just running the 8s model on the audio you have.

### What the cascade actually is

Four **separately trained** checkpoints, which is what the validation run used:

```
results/a1_ctx2_62500  results/a1_ctx4_62500
results/a1_ctx6_62500  results/a1_ctx8_62500_final
```

`models/backbone.py` states the design rationale directly: a fixed-shape input
makes cost content-independent, so "any 'adaptive compute' story built on early
exit over a fixed-size input is therefore fake"; shorter *context* is the only
real lever.

### Verdict on the 2→4→6→8 claim

**Case B, with a hard precondition.** The cascade is a genuine, validated
experiment — but it requires one checkpoint per context. With a single
checkpoint it is Case C: unsupported by the model that exists.

### Fix

`inference/cascade.py` takes a mapping of context → model and raises if given
fewer than two contexts. `demo.py` runs single-context inference and says so in
the UI. Pinned by
`tests/test_runtime_and_cascade.py::test_single_checkpoint_cannot_build_a_cascade`
and `::test_an_eight_second_encoder_rejects_a_two_second_input`.

---

## 3. Undeclared dependency

**Class:** environment. **Confirmed.**

```
ModuleNotFoundError: No module named 'resampy'
```

The demo asked for `librosa.resample(..., res_type="kaiser_best")`. That routes
through `resampy`, an **optional** librosa dependency absent from Colab.

Fix: `inference/audio_io.py` uses librosa's default `soxr_hq`, which is a hard
dependency of librosa ≥ 0.10 and a better resampler. `soxr` is declared
explicitly with a comment warning against reintroducing `kaiser_best`.

An audit of every import in the tree found six further undeclared packages:
`pyarrow`, `duckdb`, `psutil`, `requests`, `huggingface_hub`, `fsspec`, plus
`pyyaml` (imported as `yaml`). All are now declared, and
`tests/test_repository_health.py::test_requirements_cover_every_third_party_import`
fails the build if a new one appears.

---

## 4. The thresholds were presented as validated; they were dataclass defaults

**Class:** documentation / scientific integrity. **Confirmed.**

The demo declared:

```python
# Frozen validation-side operating policy.
END_THRESHOLD = 0.50
CONTINUE_THRESHOLD = 0.15
ESCALATE_LOW = 0.20
ESCALATE_HIGH = 0.80
```

and the UI labelled this "Frozen validation policy".

All four are the **field defaults** of `AdaptivePolicy` and `CascadeConfig` in
`inference/decision.py`. No validation sweep in this repository selects them.
`inference/decision.py` says so itself about the cost model: "The default
alpha/beta ratio is a *placeholder*, not a finding."

Worse, the two mechanisms were conflated. `AdaptivePolicy` (`end=0.5`,
`continue=0.15`) is **streaming hysteresis** over repeated evaluations of a
growing buffer. `CascadeConfig` (`0.20`/`0.80`) is **multi-context escalation**.
They are different algorithms and their thresholds are not interchangeable.

### What the actual validation sweep chose

The cascade band is symmetric about 0.5 (`lo = 0.5 - b`, `hi = 0.5 + b`) with
the decision at 0.5. The frozen operating point is **band 0.07** → escalate
while `0.43 < p < 0.57`. The demo's `0.20/0.80` corresponds to band 0.30 — not
the selected point, and outside the surviving sweep range. `0.15` plays no part
in the cascade at all.

Recovered to `reports/validation_freeze.json` and
`reports/decision_layer/adaptive_cascade_2_4_6_8.csv`, both labelled RECOVERED.

### Fix

`inference/cascade.py` carries `PRIMARY_BAND = 0.07` with its provenance, uses
the symmetric-band policy, and documents that `AdaptivePolicy` is a separate
mechanism. The demo UI no longer claims a frozen policy it is not running.

---

## 5. Incomplete call graph

**Class:** software bug. **Confirmed.**

```
NameError: name 'predict_context' is not defined
```

The demo was assembled by successive in-notebook string patches
(`s.index(...)`, `p.write_text(...)`), so a function could be referenced by code
that was pasted while its definition was not. Nothing compiled or imported the
file before it was launched.

Fix: `tests/test_repository_health.py` byte-compiles every file, imports every
runtime module, and AST-checks for names used but never defined or imported.
`test_demo_exposes_the_entry_points_it_advertises` asserts the demo's call graph
is complete.

---

## Non-defect: the microphone

The evidence said the browser recorded successfully and Gradio wrote a `.wav`.
The microphone was never the problem — but the demo reported "No microphone
found" for failures that occurred well downstream, which sent debugging in the
wrong direction repeatedly.

`inference/audio_io.py` replaces that with a taxonomy that names the stage:
`NO_INPUT`, `UNREADABLE_FILE`, `UNSUPPORTED_AUDIO`, `EMPTY_AUDIO`,
`INVALID_AUDIO`, `TOO_SHORT`, `TOO_LONG`, `SILENT_AUDIO`, `OK`. The
`SILENT_AUDIO` message states explicitly that the file *was* received, so a
muted input device is never mistaken for a permissions failure.

One real threshold bug surfaced while testing this: the silence cutoff was
`1e-5`, below one 16-bit LSB (`3.05e-5`). A muted microphone recorded to 16-bit
PCM emits a bit or two of dither, not exact zeros, so the check could only ever
catch a synthetically all-zero file. Raised to `1e-4` — still ~20 dB below the
quietest usable speech.

---

## What remains unverified

- **No trained checkpoint was available during this audit.** Every test builds
  checkpoints from freshly initialised models. That fully exercises loading,
  shapes, devices and the cascade's control flow; it says nothing about
  accuracy, and no test pretends otherwise.
- **The fix has not been run against the real `a1_ctx8_seed43_62500` weights.**
  The feature path is now provably identical to training, so predictions should
  be meaningful — but "should" is not "measured".
- **No CUDA execution.** This audit ran CPU-only. The CUDA path is written and
  its parity test exists (`test_cuda_and_cpu_agree`), but it skipped here.
- **The cascade cannot be re-run.** Three of its four checkpoints no longer
  exist.
