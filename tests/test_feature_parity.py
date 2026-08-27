"""
Train/inference feature parity.

These tests exist because the shipped demo diverged from training here, and the
divergence was invisible: the demo ran, produced a probability, and that
probability was meaningless. Nothing about the failure looked like a failure.

The guarantee is structural -- `inference.features` imports the training code
rather than reimplementing it -- and these tests pin the properties that would
break if someone "optimised" that import away.
"""

from __future__ import annotations

import numpy as np
import pytest

from inference.features import (
    N_MELS,
    SAMPLE_RATE,
    context_to_frames,
    logmel_features,
    model_input_tensor,
)
from training.data import extract_features, make_feature_extractor

CONTEXTS = [2.0, 4.0, 6.0, 8.0]


def speech_like(seconds: float = 3.0, seed: int = 0, gain: float = 1.0) -> np.ndarray:
    """A non-degenerate test waveform: amplitude-modulated tone plus noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    x = 0.3 * np.sin(2 * np.pi * 220 * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))
    x = x + 0.01 * rng.standard_normal(x.shape)
    return (x * gain).astype(np.float32)


# --------------------------------------------------------------------------- #
# The contract
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("context", CONTEXTS)
def test_feature_shape_matches_the_encoder_contract(context):
    """80 mel bins x context*100 frames, for every context the ladder uses."""
    feats = logmel_features(speech_like(), context)
    assert feats.shape == (N_MELS, context_to_frames(context))
    assert feats.dtype == np.float32


@pytest.mark.parametrize("context", CONTEXTS)
def test_inference_features_are_identical_to_training_features(context):
    """
    The whole point of inference/features.py.

    Bit-identical, not merely close: both paths must be the same call.
    """
    wav = speech_like()
    from_inference = logmel_features(wav, context)
    from_training = extract_features(make_feature_extractor(context), wav, context)
    np.testing.assert_array_equal(from_inference, from_training)


def test_features_stay_in_the_trained_numeric_range():
    """
    Whisper's log-mel is log10, clamped 8 decades below the per-clip max, then
    rescaled by (x + 4) / 4. That lands roughly in [-1, 2].

    The old demo's natural-log features spanned about [-23, 3.6] with mean
    -17.2. This test would have caught that instantly.
    """
    feats = logmel_features(speech_like(), 8.0)
    assert -1.5 < feats.min() < 1.0
    assert 0.0 < feats.max() < 3.0
    assert abs(float(feats.mean())) < 2.0


def test_features_are_gain_invariant():
    """
    `do_normalize=True` normalises the waveform to zero mean / unit variance, so
    microphone gain must not change the answer.

    Under the old librosa path the same clip at 8x and 0.05x gain produced
    features differing by 10.15 -- i.e. the recording level alone changed the
    prediction.
    """
    loud = logmel_features(speech_like(gain=8.0), 8.0)
    quiet = logmel_features(speech_like(gain=0.05), 8.0)
    assert np.abs(loud - quiet).max() < 1e-2


def test_short_audio_is_front_padded_so_the_ending_stays_aligned():
    """
    `truncate_or_pad` keeps the LAST context_seconds and pads at the FRONT.
    The endpoint cue lives at the end of the turn, so it must land at the same
    tensor position regardless of clip length.
    """
    short = speech_like(seconds=1.0)
    feats = logmel_features(short, 8.0)
    assert feats.shape == (N_MELS, 800)

    # The first ~7 s are padding: near-constant columns. The last second is not.
    padded_region = feats[:, :600]
    signal_region = feats[:, 720:]
    assert padded_region.std() < signal_region.std()


def test_long_audio_is_truncated_to_the_last_context_seconds():
    """A 20 s clip and its own final 8 s must give identical features."""
    long_clip = speech_like(seconds=20.0)
    tail = long_clip[-int(8.0 * SAMPLE_RATE):]
    np.testing.assert_allclose(
        logmel_features(long_clip, 8.0), logmel_features(tail, 8.0), rtol=1e-5, atol=1e-5
    )


def test_model_input_tensor_has_batch_dimension():
    x = model_input_tensor(speech_like(), 8.0, device="cpu")
    assert tuple(x.shape) == (1, N_MELS, 800)
    assert x.dtype.is_floating_point


# --------------------------------------------------------------------------- #
# Rejections
# --------------------------------------------------------------------------- #

def test_rejects_non_mono_input():
    with pytest.raises(ValueError, match="mono"):
        logmel_features(np.zeros((2, 16000), dtype=np.float32), 8.0)


def test_rejects_empty_waveform():
    with pytest.raises(ValueError, match="empty"):
        logmel_features(np.zeros(0, dtype=np.float32), 8.0)


def test_rejects_non_finite_waveform():
    wav = speech_like()
    wav[100] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        logmel_features(wav, 8.0)


def test_silence_does_not_crash_feature_extraction():
    """Digital silence is a valid (if useless) input; it must not raise."""
    feats = logmel_features(np.zeros(SAMPLE_RATE, dtype=np.float32), 8.0)
    assert feats.shape == (N_MELS, 800)
    assert np.isfinite(feats).all()
