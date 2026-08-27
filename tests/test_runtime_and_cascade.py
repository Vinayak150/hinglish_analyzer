"""
Checkpoint loading, device handling, and the cascade's structural constraint.

No trained checkpoint is committed to this repository, so these tests build
checkpoints from freshly initialised models in the exact format
`training/train.py` writes. That exercises every code path that matters here --
config round-trip, architecture reconstruction, state-dict match, device
placement, tensor shapes -- none of which depend on the weights being any good.

There are deliberately no accuracy assertions. An untrained model has no
accuracy, and inventing a threshold it happens to clear would be a fake test.
"""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pytest
import torch

from inference.cascade import (
    CASCADE_CONTEXTS,
    DECISION_THRESHOLD,
    PRIMARY_BAND,
    Cascade,
    run_single,
)
from inference.decision import Decision
from inference.runtime import load_turn_detector, pick_device
from models.turn_model import TurnDetector
from training.train import TrainConfig

SAMPLE_RATE = 16_000


def speech_like(seconds: float = 3.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    x = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.01 * rng.standard_normal(len(t))
    return x.astype(np.float32)


def make_checkpoint(tmp_path, context_seconds: float = 8.0, head: str = "reference", name=None):
    """Write a checkpoint in training/train.py's format."""
    model = TurnDetector(head=head, context_seconds=context_seconds, dropout=0.1)
    config = asdict(TrainConfig(head=head, context_seconds=context_seconds))
    path = tmp_path / (name or f"ctx{context_seconds:g}_best.pt")
    torch.save({"model": model.state_dict(), "config": config, "step": 500}, path)
    return path


# --------------------------------------------------------------------------- #
# Device
# --------------------------------------------------------------------------- #

def test_auto_device_resolves_without_configuration():
    device = pick_device("auto")
    assert device.type in {"cuda", "cpu"}
    assert (device.type == "cuda") == torch.cuda.is_available()


def test_explicit_cpu_is_honoured():
    assert pick_device("cpu").type == "cpu"


# --------------------------------------------------------------------------- #
# Checkpoint loading
# --------------------------------------------------------------------------- #

def test_loads_checkpoint_and_rebuilds_architecture_from_stored_config(tmp_path):
    loaded = load_turn_detector(make_checkpoint(tmp_path), device="cpu")
    assert loaded.head == "reference"
    assert loaded.context_seconds == 8.0
    assert loaded.n_mel_frames == 800
    assert loaded.device.type == "cpu"
    assert loaded.step == 500
    assert not loaded.model.training


@pytest.mark.parametrize("context", CASCADE_CONTEXTS)
def test_each_context_loads_with_its_own_frame_count(tmp_path, context):
    loaded = load_turn_detector(make_checkpoint(tmp_path, context), device="cpu")
    assert loaded.context_seconds == context
    assert loaded.n_mel_frames == int(context * 100)
    assert loaded.model.backbone.n_positions == int(context * 100) // 2


def test_missing_checkpoint_names_the_path_and_the_remedy(tmp_path):
    with pytest.raises(FileNotFoundError) as excinfo:
        load_turn_detector(tmp_path / "absent.pt", device="cpu")
    message = str(excinfo.value)
    assert "absent.pt" in message
    assert "training.train" in message


def test_unrelated_torch_file_is_rejected_clearly(tmp_path):
    path = tmp_path / "wrong.pt"
    torch.save({"something": "else"}, path)
    with pytest.raises(ValueError, match="not a HinglishTurn training checkpoint"):
        load_turn_detector(path, device="cpu")


def test_corrupt_checkpoint_is_rejected_clearly(tmp_path):
    path = tmp_path / "corrupt.pt"
    path.write_bytes(b"\x00\x01\x02 not a torch file")
    with pytest.raises(RuntimeError, match="Could not read checkpoint"):
        load_turn_detector(path, device="cpu")


def test_state_dict_from_a_different_architecture_is_rejected(tmp_path):
    """A gru-head state dict under a reference-head config must not load."""
    other = TurnDetector(head="gru", context_seconds=8.0)
    config = asdict(TrainConfig(head="reference", context_seconds=8.0))
    path = tmp_path / "mismatch.pt"
    torch.save({"model": other.state_dict(), "config": config, "step": 1}, path)
    with pytest.raises(ValueError, match="does not match the model definition"):
        load_turn_detector(path, device="cpu")


# --------------------------------------------------------------------------- #
# Prediction
# --------------------------------------------------------------------------- #

def test_prediction_is_a_probability_with_measured_latency(tmp_path):
    loaded = load_turn_detector(make_checkpoint(tmp_path), device="cpu")
    pred = loaded.predict(speech_like())
    assert 0.0 <= pred.probability <= 1.0
    assert pred.context_seconds == 8.0
    assert pred.feature_ms > 0 and pred.inference_ms > 0
    assert pred.total_ms == pytest.approx(pred.feature_ms + pred.inference_ms)


@pytest.mark.parametrize("seconds", [0.3, 1.0, 3.0, 8.0, 20.0])
def test_any_clip_length_predicts_without_error(tmp_path, seconds):
    """Short clips front-pad, long clips truncate. Neither may raise."""
    loaded = load_turn_detector(make_checkpoint(tmp_path), device="cpu")
    assert 0.0 <= loaded.predict(speech_like(seconds)).probability <= 1.0


def test_prediction_is_deterministic(tmp_path):
    """Dropout is disabled at load; the same audio must give the same number."""
    loaded = load_turn_detector(make_checkpoint(tmp_path), device="cpu")
    wav = speech_like()
    assert loaded.predict(wav).probability == loaded.predict(wav).probability


def test_silence_predicts_without_error(tmp_path):
    loaded = load_turn_detector(make_checkpoint(tmp_path), device="cpu")
    p = loaded.predict(np.zeros(SAMPLE_RATE, dtype=np.float32)).probability
    assert 0.0 <= p <= 1.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device available")
def test_cuda_and_cpu_agree(tmp_path):
    """Same weights, same features: the device must not change the answer."""
    path = make_checkpoint(tmp_path)
    wav = speech_like()
    on_cpu = load_turn_detector(path, device="cpu").predict(wav).probability
    on_gpu = load_turn_detector(path, device="cuda").predict(wav).probability
    assert on_cpu == pytest.approx(on_gpu, abs=1e-4)


# --------------------------------------------------------------------------- #
# The cascade's structural constraint
# --------------------------------------------------------------------------- #

def test_an_eight_second_encoder_rejects_a_two_second_input():
    """
    The failure that broke the original demo, pinned.

    This is not a padding bug. The encoder's learned positional embedding has
    exactly 400 rows for an 8 s context, so 200 mel frames have nowhere to sit.
    """
    model = TurnDetector(head="reference", context_seconds=8.0, dropout=0.0).eval()
    with pytest.raises(ValueError, match="expects the mel input features to be of length 800"):
        model.endpoint_logit(torch.randn(1, 80, 200))


def test_single_checkpoint_cannot_build_a_cascade(tmp_path):
    """
    The core correction. One checkpoint is one context, and asking for a
    multi-context cascade from it must fail loudly rather than fake it by
    padding.
    """
    loaded = load_turn_detector(make_checkpoint(tmp_path, 8.0), device="cpu")
    with pytest.raises(ValueError, match="at least two context-specific checkpoints"):
        Cascade(models={8.0: loaded})


def test_cascade_rejects_a_checkpoint_registered_under_the_wrong_context(tmp_path):
    eight = load_turn_detector(make_checkpoint(tmp_path, 8.0), device="cpu")
    two = load_turn_detector(make_checkpoint(tmp_path, 2.0), device="cpu")
    with pytest.raises(ValueError, match="was trained at"):
        Cascade(models={2.0: eight, 8.0: two})


def test_cascade_rejects_an_out_of_range_band(tmp_path):
    models = {
        c: load_turn_detector(make_checkpoint(tmp_path, c), device="cpu") for c in (2.0, 8.0)
    }
    with pytest.raises(ValueError, match="band must be in"):
        Cascade(models=models, band=0.7)


def test_single_context_run_reports_itself_as_single_context(tmp_path):
    loaded = load_turn_detector(make_checkpoint(tmp_path), device="cpu")
    result = run_single(loaded, speech_like())
    assert result.single_context is True
    assert result.n_model_evaluations == 1
    assert result.context_used == 8.0
    assert result.decision in {Decision.END, Decision.CONTINUE}


# --------------------------------------------------------------------------- #
# Cascade policy
# --------------------------------------------------------------------------- #

@pytest.fixture
def two_stage_cascade(tmp_path):
    models = {
        c: load_turn_detector(make_checkpoint(tmp_path, c), device="cpu") for c in (2.0, 8.0)
    }
    return Cascade(models=models, band=PRIMARY_BAND)


def test_band_is_symmetric_about_the_decision_threshold(two_stage_cascade):
    """
    The validated policy uses lo = 0.5 - band and hi = 0.5 + band, with the
    decision itself at 0.5. The old demo used 0.20/0.80 with a separate
    'continue threshold' of 0.15 -- neither of which appears in the validation
    sweep.
    """
    assert two_stage_cascade.low == pytest.approx(DECISION_THRESHOLD - PRIMARY_BAND)
    assert two_stage_cascade.high == pytest.approx(DECISION_THRESHOLD + PRIMARY_BAND)


def test_escalates_only_inside_the_uncertain_band(two_stage_cascade):
    assert two_stage_cascade.should_escalate(0.50)
    assert two_stage_cascade.should_escalate(0.45)
    assert not two_stage_cascade.should_escalate(0.10)
    assert not two_stage_cascade.should_escalate(0.90)
    assert not two_stage_cascade.should_escalate(two_stage_cascade.low)
    assert not two_stage_cascade.should_escalate(two_stage_cascade.high)


def test_cascade_runs_and_accounts_for_every_stage(two_stage_cascade):
    result = two_stage_cascade.run(speech_like())
    assert result.single_context is False
    assert 1 <= result.n_model_evaluations <= 2
    assert result.escalated == (result.n_model_evaluations > 1)
    assert result.context_used == result.stages[-1].context_seconds
    assert result.probability == result.stages[-1].probability
    # Escalation is not free: the total must include every stage that ran.
    assert result.total_inference_ms == pytest.approx(
        sum(s.inference_ms for s in result.stages)
    )


def test_cascade_terminates_at_the_longest_context(tmp_path):
    """With band 0.49 almost everything escalates; the last stage must still accept."""
    models = {
        c: load_turn_detector(make_checkpoint(tmp_path, c), device="cpu") for c in (2.0, 4.0)
    }
    result = Cascade(models=models, band=0.49).run(speech_like())
    assert result.context_used == 4.0
    assert result.n_model_evaluations == 2


def test_decision_follows_the_probability(two_stage_cascade):
    result = two_stage_cascade.run(speech_like())
    expected = Decision.END if result.probability > DECISION_THRESHOLD else Decision.CONTINUE
    assert result.decision is expected
