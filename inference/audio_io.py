"""
Audio intake for the demo: decode anything a browser or a user hands over, and
say precisely what went wrong when it cannot be used.

Why the taxonomy exists
-----------------------
The previous demo reported "No microphone found" for every failure downstream of
the microphone, including cases where the browser had in fact recorded audio and
Gradio had already written a .wav file. That sent debugging in the wrong
direction for a long time. The distinction that actually matters to a user is
*where* in the chain it broke, so `AudioProblem` names the stage and every
message says what to do next.

`NO_INPUT` genuinely means nothing arrived. `SILENT_AUDIO` means a file arrived
and decoded and contained only near-zero samples -- which is what a muted or
wrong input device produces, and is a different fix from a permission denial.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000

# Below the shortest clip that can carry an endpoint cue at all. The corpus
# appends ~200 ms of trailing silence to every sample by construction, so
# anything under ~0.1 s is silence plus rounding.
MIN_AUDIO_SECONDS = 0.10
# Guardrail only. The model reads the last `context_seconds` regardless, so a
# longer file is not wrong, just wasteful to decode.
MAX_AUDIO_SECONDS = 300.0
# Peak below this is indistinguishable from a muted input device.
#
# Set above one 16-bit LSB (3.05e-5) on purpose. A muted microphone recorded to
# 16-bit PCM does not produce exact zeros -- it produces a bit or two of dither,
# so a threshold below one LSB would only ever catch a synthetically all-zero
# file and would pass a genuinely muted device through to the model. 1e-4 is
# still ~20 dB below the quietest usable speech (a whisper sits near 1e-3), so
# real audio is not at risk.
SILENCE_PEAK_THRESHOLD = 1e-4


class AudioStatus(str, Enum):
    """Where in the intake chain a request ended up."""

    NO_INPUT = "NO_INPUT"
    UNREADABLE_FILE = "UNREADABLE_FILE"
    UNSUPPORTED_AUDIO = "UNSUPPORTED_AUDIO"
    EMPTY_AUDIO = "EMPTY_AUDIO"
    INVALID_AUDIO = "INVALID_AUDIO"
    TOO_SHORT = "TOO_SHORT"
    TOO_LONG = "TOO_LONG"
    SILENT_AUDIO = "SILENT_AUDIO"
    OK = "OK"


class AudioProblem(Exception):
    """Intake failure carrying a machine-readable status and a user-facing fix."""

    def __init__(self, status: AudioStatus, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass
class DecodedAudio:
    """A waveform that has passed every intake check."""

    waveform: np.ndarray  # 1-D float32, mono, at SAMPLE_RATE
    source_sample_rate: int
    source_channels: int
    duration_s: float
    peak: float
    rms: float
    resampled: bool

    def summary(self) -> str:
        channels = "mono" if self.source_channels == 1 else f"{self.source_channels}ch"
        rate = f"{self.source_sample_rate} Hz {channels}"
        if self.resampled:
            rate += f" -> {SAMPLE_RATE} Hz mono"
        return f"{self.duration_s:.2f}s | {rate} | peak={self.peak:.4f} rms={self.rms:.4f}"


def _read_file(path: str) -> tuple[np.ndarray, int]:
    """Decode to (samples, sample_rate), preferring soundfile and falling back to librosa.

    soundfile handles WAV/FLAC/OGG natively and is what the browser's recording
    needs. librosa (via audioread/ffmpeg) covers the formats it does not, e.g. a
    user uploading mp3 or m4a.
    """
    import soundfile as sf

    try:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        return data, int(sr)
    except Exception as sf_error:
        try:
            import librosa

            # mono=False keeps multichannel so the caller can report the true
            # channel count; sr=None avoids a resample we do ourselves later.
            data, sr = librosa.load(path, sr=None, mono=False)
        except Exception as librosa_error:
            raise AudioProblem(
                AudioStatus.UNSUPPORTED_AUDIO,
                f"Could not decode this audio file. soundfile said: {sf_error}. "
                f"librosa said: {librosa_error}. Try a WAV, FLAC or OGG file.",
            ) from librosa_error

        data = np.atleast_2d(data)
        # librosa returns (channels, samples); normalise to (samples, channels).
        if data.shape[0] < data.shape[1]:
            data = data.T
        return data.astype(np.float32, copy=False), int(sr)


def _resample(waveform: np.ndarray, orig_sr: int) -> np.ndarray:
    """Resample to SAMPLE_RATE.

    Uses librosa's default resampler (soxr_hq), which ships as a hard dependency
    of librosa >= 0.10. The previous demo asked for `res_type="kaiser_best"`,
    which routes through `resampy` -- an *optional* dependency that Colab did not
    have, producing the ModuleNotFoundError seen in testing. soxr_hq is both the
    better resampler and the one that is actually installed.
    """
    import librosa

    return librosa.resample(waveform, orig_sr=orig_sr, target_sr=SAMPLE_RATE).astype(
        np.float32, copy=False
    )


def load_audio(audio_path: str | Path | None) -> DecodedAudio:
    """
    Decode a Gradio filepath (microphone recording or upload) into a checked
    mono 16 kHz waveform.

    Raises `AudioProblem` with a specific `AudioStatus` for every rejection, so
    the caller can distinguish "no audio arrived" from "audio arrived and was
    silent" without parsing message text.
    """
    if audio_path is None or str(audio_path).strip() == "":
        raise AudioProblem(
            AudioStatus.NO_INPUT,
            "No audio reached the server. Record with the microphone or upload a file, "
            "then click Analyze. If you pressed record and nothing arrived, the browser "
            "may have denied microphone permission -- check the address-bar permission icon.",
        )

    path = Path(audio_path)
    if not path.exists():
        raise AudioProblem(
            AudioStatus.UNREADABLE_FILE,
            f"The audio file no longer exists on the server: {path}. "
            f"Record or upload again.",
        )
    if path.stat().st_size == 0:
        raise AudioProblem(
            AudioStatus.EMPTY_AUDIO,
            "The received audio file is 0 bytes. The recording did not capture anything -- "
            "check that the correct input device is selected.",
        )

    data, source_sr = _read_file(str(path))

    if data.size == 0:
        raise AudioProblem(
            AudioStatus.EMPTY_AUDIO,
            "The audio file decoded to zero samples. The recording did not capture anything.",
        )
    if source_sr <= 0:
        raise AudioProblem(
            AudioStatus.INVALID_AUDIO,
            f"The audio file declares an invalid sample rate ({source_sr} Hz).",
        )

    source_channels = int(data.shape[1])
    # Average channels rather than taking the first: dropping a channel is a
    # silent quality change, and training/audio_compat.py averages for the same
    # reason.
    waveform = data.mean(axis=1).astype(np.float32, copy=False)

    if not np.isfinite(waveform).all():
        raise AudioProblem(
            AudioStatus.INVALID_AUDIO,
            "The decoded audio contains NaN or Inf samples and cannot be analysed.",
        )

    duration = waveform.size / float(source_sr)
    if duration < MIN_AUDIO_SECONDS:
        raise AudioProblem(
            AudioStatus.TOO_SHORT,
            f"The recording is {duration:.3f}s long; at least {MIN_AUDIO_SECONDS:.2f}s "
            f"is needed. Hold the record button a little longer.",
        )
    if duration > MAX_AUDIO_SECONDS:
        raise AudioProblem(
            AudioStatus.TOO_LONG,
            f"The recording is {duration:.1f}s long; the maximum is "
            f"{MAX_AUDIO_SECONDS:.0f}s. Trim it and try again.",
        )

    resampled = source_sr != SAMPLE_RATE
    if resampled:
        waveform = _resample(waveform, source_sr)
        if not np.isfinite(waveform).all():
            raise AudioProblem(
                AudioStatus.INVALID_AUDIO,
                "Resampling produced non-finite samples; the source file is likely corrupt.",
            )

    peak = float(np.max(np.abs(waveform))) if waveform.size else 0.0
    rms = float(np.sqrt(np.mean(np.square(waveform, dtype=np.float64)))) if waveform.size else 0.0

    if peak < SILENCE_PEAK_THRESHOLD:
        raise AudioProblem(
            AudioStatus.SILENT_AUDIO,
            f"Audio arrived and decoded correctly, but it is silent (peak amplitude "
            f"{peak:.2e}). The microphone is muted, or the browser is recording from the "
            f"wrong input device. This is not a model error -- the file was received.",
        )

    return DecodedAudio(
        waveform=waveform,
        source_sample_rate=source_sr,
        source_channels=source_channels,
        duration_s=float(waveform.size / SAMPLE_RATE),
        peak=peak,
        rms=rms,
        resampled=resampled,
    )
