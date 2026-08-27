"""
Audio intake: every branch of the failure taxonomy, on real files written to disk.

The previous demo collapsed all of these into "No microphone found", including
the cases where a recording had demonstrably arrived. Each test here pins one
status to one physical cause.
"""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from inference.audio_io import (
    MIN_AUDIO_SECONDS,
    SAMPLE_RATE,
    AudioProblem,
    AudioStatus,
    load_audio,
)


def tone(seconds: float, sample_rate: int, channels: int = 1, amplitude: float = 0.3):
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    x = (amplitude * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    if channels == 1:
        return x
    return np.stack([x, x * 0.5], axis=1)


def write(tmp_path, name, data, sample_rate):
    path = tmp_path / name
    sf.write(path, data, sample_rate)
    return path


def expect(status, tmp_path, name, data, sample_rate):
    with pytest.raises(AudioProblem) as excinfo:
        load_audio(write(tmp_path, name, data, sample_rate))
    assert excinfo.value.status is status
    return excinfo.value


# --------------------------------------------------------------------------- #
# Accepted input
# --------------------------------------------------------------------------- #

def test_mono_16k_wav_passes_through_unresampled(tmp_path):
    audio = load_audio(write(tmp_path, "a.wav", tone(3.0, 16000), 16000))
    assert audio.source_sample_rate == 16000
    assert audio.source_channels == 1
    assert audio.resampled is False
    assert audio.waveform.ndim == 1
    assert audio.waveform.dtype == np.float32
    assert audio.duration_s == pytest.approx(3.0, abs=0.01)


def test_stereo_44k_is_downmixed_and_resampled(tmp_path):
    """The browser commonly records 44.1/48 kHz stereo. Both must be handled."""
    audio = load_audio(write(tmp_path, "b.wav", tone(2.0, 44100, channels=2), 44100))
    assert audio.source_sample_rate == 44100
    assert audio.source_channels == 2
    assert audio.resampled is True
    assert audio.waveform.ndim == 1
    assert audio.duration_s == pytest.approx(2.0, abs=0.02)
    assert len(audio.waveform) == pytest.approx(2.0 * SAMPLE_RATE, rel=0.01)


def test_8k_flac_is_upsampled(tmp_path):
    audio = load_audio(write(tmp_path, "c.flac", tone(1.5, 8000), 8000))
    assert audio.resampled is True
    assert len(audio.waveform) == pytest.approx(1.5 * SAMPLE_RATE, rel=0.01)


def test_48k_matches_typical_browser_capture(tmp_path):
    audio = load_audio(write(tmp_path, "d.wav", tone(1.0, 48000), 48000))
    assert audio.source_sample_rate == 48000
    assert len(audio.waveform) == pytest.approx(SAMPLE_RATE, rel=0.01)


def test_downmix_averages_channels_rather_than_dropping_one(tmp_path):
    """Right channel is half the left; the mean must reflect both."""
    audio = load_audio(write(tmp_path, "e.wav", tone(1.0, 16000, channels=2), 16000))
    assert audio.peak == pytest.approx(0.3 * 0.75, abs=0.01)


def test_summary_is_human_readable(tmp_path):
    audio = load_audio(write(tmp_path, "f.wav", tone(1.0, 44100, channels=2), 44100))
    summary = audio.summary()
    assert "44100 Hz" in summary and "2ch" in summary and "16000 Hz" in summary


# --------------------------------------------------------------------------- #
# The failure taxonomy
# --------------------------------------------------------------------------- #

def test_none_is_no_input():
    with pytest.raises(AudioProblem) as excinfo:
        load_audio(None)
    assert excinfo.value.status is AudioStatus.NO_INPUT


def test_empty_string_is_no_input():
    with pytest.raises(AudioProblem) as excinfo:
        load_audio("")
    assert excinfo.value.status is AudioStatus.NO_INPUT


def test_missing_file_is_unreadable(tmp_path):
    with pytest.raises(AudioProblem) as excinfo:
        load_audio(tmp_path / "nope.wav")
    assert excinfo.value.status is AudioStatus.UNREADABLE_FILE


def test_zero_byte_file_is_empty_audio(tmp_path):
    path = tmp_path / "empty.wav"
    path.write_bytes(b"")
    with pytest.raises(AudioProblem) as excinfo:
        load_audio(path)
    assert excinfo.value.status is AudioStatus.EMPTY_AUDIO


def test_garbage_bytes_are_unsupported_audio(tmp_path):
    path = tmp_path / "junk.wav"
    path.write_bytes(b"this is definitely not a wav file" * 20)
    with pytest.raises(AudioProblem) as excinfo:
        load_audio(path)
    assert excinfo.value.status is AudioStatus.UNSUPPORTED_AUDIO


def test_too_short_audio_is_rejected_with_its_duration(tmp_path):
    problem = expect(AudioStatus.TOO_SHORT, tmp_path, "s.wav", tone(0.05, 16000), 16000)
    assert "0.050s" in problem.message


def test_digital_silence_is_reported_as_silent_not_as_missing_microphone(tmp_path):
    """
    The distinction the old demo could not make. A silent recording *arrived*;
    the message must say so, or the user goes looking for a permissions bug that
    is not there.
    """
    problem = expect(
        AudioStatus.SILENT_AUDIO, tmp_path, "q.wav", np.zeros(16000, dtype=np.float32), 16000
    )
    assert "silent" in problem.message.lower()
    assert "not a model error" in problem.message.lower()


def test_muted_microphone_dither_is_silent(tmp_path):
    """
    A muted mic recorded to 16-bit PCM yields a bit or two of dither, not exact
    zeros. `sf.write` to the default PCM_16 subtype reproduces that: an input of
    1e-7 comes back as one LSB, 3.05e-5. That must still read as silence.
    """
    path = write(tmp_path, "n.wav", tone(1.0, 16000, amplitude=1e-7), 16000)
    with pytest.raises(AudioProblem) as excinfo:
        load_audio(path)
    assert excinfo.value.status is AudioStatus.SILENT_AUDIO


def test_quiet_but_real_audio_is_accepted(tmp_path):
    """A quiet speaker is not a silent microphone. Gain-invariant features
    handle the level, so intake must not reject it."""
    audio = load_audio(write(tmp_path, "quiet.wav", tone(1.0, 16000, amplitude=1e-3), 16000))
    assert audio.peak == pytest.approx(1e-3, rel=0.1)


def test_nan_samples_are_invalid_audio(tmp_path):
    """
    Written as a float WAV: 16-bit PCM cannot represent NaN, so the default
    subtype would silently clamp it away and the test would prove nothing.
    """
    data = tone(1.0, 16000)
    data[500] = np.nan
    path = tmp_path / "nan.wav"
    sf.write(path, data, 16000, subtype="FLOAT")
    with pytest.raises(AudioProblem) as excinfo:
        load_audio(path)
    assert excinfo.value.status is AudioStatus.INVALID_AUDIO


def test_minimum_duration_boundary_is_accepted(tmp_path):
    audio = load_audio(
        write(tmp_path, "edge.wav", tone(MIN_AUDIO_SECONDS + 0.01, 16000), 16000)
    )
    assert audio.duration_s > MIN_AUDIO_SECONDS
