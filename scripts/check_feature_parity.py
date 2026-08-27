"""
Reproduce the train/inference feature mismatch that broke the original demo.

This script is the evidence behind `inference/features.py`. It builds one
waveform and pushes it through both paths:

  A. the training path  -- WhisperFeatureExtractor, as training/data.py uses it
  B. the old demo path  -- librosa.feature.melspectrogram + np.log

and reports how far apart they are, in the units the encoder actually sees.

Usage:
    python -m scripts.check_feature_parity
    python -m scripts.check_feature_parity --context 2 --seconds 1.5
"""

from __future__ import annotations

import argparse

import numpy as np

from inference.features import SAMPLE_RATE, logmel_features
from training.data import truncate_or_pad


def speech_like(seconds: float, gain: float = 1.0, seed: int = 0) -> np.ndarray:
    """Amplitude-modulated tone plus noise: not degenerate, fully deterministic."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    x = 0.3 * np.sin(2 * np.pi * 220 * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))
    x = x + 0.01 * rng.standard_normal(x.shape)
    return (x * gain).astype(np.float32)


def legacy_demo_features(waveform: np.ndarray, context_seconds: float) -> np.ndarray:
    """The pre-fix demo's feature path, kept here purely as the counter-example."""
    import librosa

    w = truncate_or_pad(np.asarray(waveform, dtype=np.float32), context_seconds)
    mel = librosa.feature.melspectrogram(
        y=w,
        sr=SAMPLE_RATE,
        n_fft=400,
        hop_length=160,
        win_length=400,
        n_mels=80,
        fmin=0,
        fmax=SAMPLE_RATE // 2,
        power=2.0,
    )
    return np.log(np.maximum(mel, 1e-10)).astype(np.float32)


def describe(name: str, feats: np.ndarray) -> None:
    print(
        f"{name:<28} shape={str(feats.shape):<12} "
        f"range=[{feats.min():7.2f}, {feats.max():6.2f}]  "
        f"mean={feats.mean():7.2f}  std={feats.std():6.2f}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--context", type=float, default=8.0)
    parser.add_argument("--seconds", type=float, default=3.0)
    args = parser.parse_args()

    wav = speech_like(args.seconds)

    trained = logmel_features(wav, args.context)
    legacy = legacy_demo_features(wav, args.context)

    print(f"waveform: {args.seconds:g}s at {SAMPLE_RATE} Hz, context {args.context:g}s\n")
    describe("training (correct)", trained)
    describe("old demo (librosa+log)", legacy)

    n = min(trained.shape[1], legacy.shape[1])
    a, b = trained[:, :n], legacy[:, :n]
    print()
    print(f"frame count            : training={trained.shape[1]}  old demo={legacy.shape[1]}")
    print(f"mean |difference|      : {np.abs(a - b).mean():.3f} feature units")
    print(f"max  |difference|      : {np.abs(a - b).max():.3f} feature units")
    print(f"correlation            : {np.corrcoef(a.ravel(), b.ravel())[0, 1]:.4f}")

    print("\n--- gain invariance (do_normalize=True normalises the waveform) ---")
    loud, quiet = speech_like(args.seconds, gain=8.0), speech_like(args.seconds, gain=0.05)
    trained_gap = np.abs(
        logmel_features(loud, args.context) - logmel_features(quiet, args.context)
    ).max()
    legacy_gap = np.abs(
        legacy_demo_features(loud, args.context) - legacy_demo_features(quiet, args.context)
    ).max()
    print(f"training path, 8x vs 0.05x gain : max diff {trained_gap:.6f}")
    print(f"old demo path, 8x vs 0.05x gain : max diff {legacy_gap:.6f}")

    print(
        "\nConclusion: the old demo fed the encoder features on a completely "
        "different scale from the ones it was trained on, and made the answer "
        "depend on microphone gain."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
