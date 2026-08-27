"""
The single feature path shared by training, evaluation and inference.

Why this module exists
----------------------
The demo that shipped before this module built its own log-mel with
`librosa.feature.melspectrogram` + `np.log`. That is not the representation the
checkpoint was trained on, and the gap is not subtle. Measured on an identical
3 s waveform (scripts/check_feature_parity.py reproduces it):

    training  (WhisperFeatureExtractor) : range [-0.18, 1.82], mean 0.12, std 0.42
    old demo  (librosa + natural log)   : range [-23.0,  3.6], mean -17.2, std 7.69
    mean |difference|                   : 17.31 feature units

The encoder was fitted on inputs occupying a ~2-unit range and was being handed
inputs occupying a ~27-unit range centred 17 units away. Whatever the sigmoid
returned under those conditions was not a turn-detection probability.

Three specific things the old path got wrong:

1. **Wrong log.** Whisper uses log10, clamps the dynamic range to 8 decades
   below the per-clip maximum, then rescales with `(x + 4) / 4`. The old demo
   used natural log with no clamp and no rescale.
2. **Wrong amplitude handling.** `WhisperFeatureExtractor(do_normalize=True)`
   normalises the *waveform* to zero mean and unit variance, which makes the
   features gain-invariant: the same clip at 8x and at 0.05x gain differs by
   2.4e-4. The old demo deliberately skipped normalisation, on the stated
   grounds that "the trained model may depend on the original energy
   distribution" -- the opposite of what training does. Under the old path the
   same two clips differed by 10.15, so microphone gain alone changed the
   answer.
3. **Wrong frame count.** librosa centre-pads and returns 801 frames for 8 s;
   Whisper returns exactly 800.

Rather than re-derive the correct transform here and risk drifting from it, this
module *calls the training code*. `training.data.extract_features` and
`training.data.truncate_or_pad` are imported, not copied, so train/inference
parity is a property of the import graph rather than of anyone's diligence.
tests/test_feature_parity.py pins that.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

from training.data import N_MELS, SAMPLE_RATE, extract_features, truncate_or_pad

__all__ = [
    "N_MELS",
    "SAMPLE_RATE",
    "context_to_frames",
    "logmel_features",
    "model_input_tensor",
    "truncate_or_pad",
]


def context_to_frames(context_seconds: float) -> int:
    """Mel frames the model expects for `context_seconds` of 16 kHz audio.

    Mirrors `models.backbone.seconds_to_frames` and the cache builder in
    `training.data`: 16000 samples/s / 160 samples/hop = 100 frames/s.
    """
    return int(round(context_seconds * 100))


@lru_cache(maxsize=8)
def _feature_extractor(context_seconds: float):
    """One WhisperFeatureExtractor per context length.

    Cached because constructing one builds the mel filterbank, which is pure
    overhead to repeat on every request.
    """
    from training.data import make_feature_extractor

    return make_feature_extractor(context_seconds)


def logmel_features(waveform: np.ndarray, context_seconds: float) -> np.ndarray:
    """
    Mono 16 kHz waveform -> (80, context_seconds * 100) log-mel, exactly as trained.

    The waveform must already be mono and at SAMPLE_RATE; `inference.audio_io`
    is what guarantees that. Truncation to the last `context_seconds` and
    front-padding are handled inside `training.data.extract_features`, so a
    short clip lands with its ending at the same tensor position it occupied
    during training.
    """
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim != 1:
        raise ValueError(f"expected a 1-D mono waveform, got shape {waveform.shape}")
    if waveform.size == 0:
        raise ValueError("cannot extract features from an empty waveform")
    if not np.isfinite(waveform).all():
        raise ValueError("waveform contains NaN or Inf")

    feats = extract_features(_feature_extractor(context_seconds), waveform, context_seconds)

    expected = (N_MELS, context_to_frames(context_seconds))
    if feats.shape != expected:
        raise RuntimeError(
            f"feature extractor produced {feats.shape}, expected {expected}. "
            f"This means the installed transformers version changed the Whisper "
            f"feature contract; training and inference would silently disagree."
        )
    return feats


def model_input_tensor(
    waveform: np.ndarray,
    context_seconds: float,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Log-mel features as a (1, 80, frames) float32 tensor on `device`."""
    feats = logmel_features(waveform, context_seconds)
    return torch.from_numpy(feats).unsqueeze(0).to(device)
