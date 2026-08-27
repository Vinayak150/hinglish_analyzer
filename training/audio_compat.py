"""
Audio decoding across `datasets` API versions.

Why this file exists
--------------------
`datasets` changed how the Audio feature is materialised. Older releases hand back
a plain dict:

    {"array": np.ndarray, "sampling_rate": 16000, "path": "..."}

Newer releases (the ones that pull in `torchcodec`) hand back a decoder object
instead -- `datasets.features._torchcodec.AudioDecoder` -- which has no `.keys()`
and no `["array"]`. Code written against the dict API raises `TypeError` on the
new one, and it raises it *per row*, deep inside a cache build, after the corpus
has already been downloaded.

This adapter normalises both to `(np.float32 mono array, sampling_rate)` so the
rest of the pipeline never has to care which version is installed. It also
handles the shapes torchcodec returns: `AudioSamples.data` is `(channels,
samples)`, so a mono clip arrives as `(1, N)` and must be squeezed, and a stereo
clip must be averaged down rather than silently keeping only the left channel.

Verified against the Colab environment: torchcodec 0.15.0+cpu, 16 kHz, `(1, N)`.
"""

from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16_000


def _to_mono_float32(x) -> np.ndarray:
    """Any array-like -> 1-D float32 mono."""
    if hasattr(x, "detach"):  # torch tensor
        x = x.detach().cpu().numpy()
    a = np.asarray(x)
    if a.ndim > 1:
        # torchcodec gives (channels, samples). Average rather than take [0]:
        # dropping a channel is a silent quality change, not a shape fix.
        axis = int(np.argmin(a.shape))
        a = a.mean(axis=axis) if a.shape[axis] > 1 else np.squeeze(a, axis=axis)
    return np.ascontiguousarray(a, dtype=np.float32)


def decode_audio(audio) -> tuple[np.ndarray, int]:
    """
    Return (mono float32 samples, sampling_rate) from whatever `datasets` produced.

    Handles, in order:
      1. torchcodec AudioDecoder     -- `.get_all_samples()` -> AudioSamples
      2. legacy dict                 -- {"array": ..., "sampling_rate": ...}
      3. an already-decoded array    -- assumes SAMPLE_RATE

    Raises TypeError with the observed type if none apply, rather than failing
    later with something unrelated.
    """
    # 1. torchcodec decoder object
    if hasattr(audio, "get_all_samples"):
        samples = audio.get_all_samples()
        data = getattr(samples, "data", samples)
        sr = int(getattr(samples, "sample_rate", SAMPLE_RATE))
        return _to_mono_float32(data), sr

    # 2. dict -- decoded array, or the on-disk Audio storage layout
    if isinstance(audio, dict):
        if audio.get("array") is not None:
            return _to_mono_float32(audio["array"]), int(audio.get("sampling_rate") or SAMPLE_RATE)

        # `bytes` before `path`, deliberately. An Audio column in parquet stores
        # struct<bytes, path> and usually carries BOTH: the payload, and a name
        # like "0.wav" that refers to a position inside the original archive and
        # does not exist on this filesystem. Trying the path first turns a
        # perfectly decodable row into `LibsndfileError: System error`. `datasets`
        # prefers bytes for the same reason.
        if audio.get("bytes"):
            import io

            import soundfile as sf

            data, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=False)
            return _to_mono_float32(data), int(sr)

        if audio.get("path"):
            import soundfile as sf

            data, sr = sf.read(audio["path"], dtype="float32", always_2d=False)
            return _to_mono_float32(data), int(sr)

    # 3. raw array
    if hasattr(audio, "__len__") or hasattr(audio, "shape"):
        return _to_mono_float32(audio), SAMPLE_RATE

    raise TypeError(
        f"unrecognised audio object {type(audio)!r}; expected a torchcodec AudioDecoder, "
        f"a datasets Audio dict, or an array"
    )


def audio_info(audio) -> dict:
    """Metadata about one audio object, for schema verification."""
    arr, sr = decode_audio(audio)
    return {
        "type": type(audio).__name__,
        "sampling_rate": sr,
        "n_samples": int(arr.size),
        "duration_s": round(arr.size / sr, 4) if sr else None,
        "dtype": str(arr.dtype),
        "api": (
            "torchcodec.AudioDecoder" if hasattr(audio, "get_all_samples")
            else "datasets dict" if isinstance(audio, dict)
            else "raw array"
        ),
    }
