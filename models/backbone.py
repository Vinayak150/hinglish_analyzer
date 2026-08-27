"""
Whisper-tiny encoder backbone, configured for a *variable* context window.

Why this file exists
--------------------
The Smart Turn reference always feeds a fixed (80, 800) log-mel tensor -- 8 s of
audio, zero-padded at the front for shorter turns. That makes inference cost
completely content-independent: a 1.2 s "yes" costs exactly as much as a 8 s
sentence. Any "adaptive compute" story built on early exit over a fixed-size
input is therefore fake -- the encoder has already done all the work by the time
you could exit.

The only honest route to adaptive compute with this backbone is a *shorter
context*: fewer mel frames -> fewer encoder positions -> less attention and less
feed-forward work. This module makes context length a first-class parameter so
that claim can be measured rather than asserted.

Mel-frame -> encoder-position arithmetic (Whisper):
    n_samples = seconds * 16000
    n_mel_frames = n_samples / hop_length(160) = seconds * 100
    encoder_positions = n_mel_frames / 2     (conv2 has stride 2)
So 8 s -> 800 frames -> 400 positions; 2 s -> 200 frames -> 100 positions.
`max_source_positions` must equal encoder_positions or the learned positional
embedding will not line up.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from transformers import WhisperConfig
from transformers.models.whisper.modeling_whisper import WhisperEncoder

SAMPLE_RATE = 16_000
HOP_LENGTH = 160
N_MELS = 80

# openai/whisper-tiny hyperparameters. Hard-coded so the model can be built
# without network access to the Hub; verified against the published config.
WHISPER_TINY = dict(
    d_model=384,
    encoder_layers=4,
    encoder_attention_heads=6,
    encoder_ffn_dim=1536,
    decoder_layers=4,
    decoder_attention_heads=6,
    decoder_ffn_dim=1536,
    num_mel_bins=N_MELS,
    activation_function="gelu",
    dropout=0.0,
    vocab_size=51865,
)


def seconds_to_frames(seconds: float) -> int:
    """Mel frames for `seconds` of 16 kHz audio."""
    return int(round(seconds * SAMPLE_RATE / HOP_LENGTH))


def seconds_to_positions(seconds: float) -> int:
    """Encoder positions after Whisper's two conv layers (second has stride 2)."""
    return seconds_to_frames(seconds) // 2


def build_encoder_config(context_seconds: float = 8.0) -> WhisperConfig:
    cfg = WhisperConfig(**WHISPER_TINY)
    cfg.max_source_positions = seconds_to_positions(context_seconds)
    return cfg


@dataclass
class BackboneOutput:
    hidden_states: torch.Tensor  # (B, T, d_model)


class WhisperTinyEncoder(nn.Module):
    """Thin wrapper so downstream heads never touch transformers' output objects."""

    def __init__(self, context_seconds: float = 8.0, config: WhisperConfig | None = None):
        super().__init__()
        self.context_seconds = context_seconds
        self.config = config if config is not None else build_encoder_config(context_seconds)
        self.encoder = WhisperEncoder(self.config)
        self.d_model = self.config.d_model
        self.n_positions = self.config.max_source_positions
        self.n_frames = self.n_positions * 2

    def forward(self, input_features: torch.Tensor) -> BackboneOutput:
        out = self.encoder(input_features=input_features)
        return BackboneOutput(hidden_states=out.last_hidden_state)

    def expected_input_shape(self, batch_size: int = 1) -> tuple[int, int, int]:
        return (batch_size, N_MELS, self.n_frames)

    def load_pretrained_encoder(self, state_dict: dict, strict: bool = False):
        """
        Load openai/whisper-tiny encoder weights.

        Positional embeddings are trained for 1500 positions; we use fewer, so the
        embedding is truncated from the front -- consistent with the reference,
        which also overrides max_source_positions and lets from_pretrained resize.
        """
        own = self.encoder.state_dict()
        loaded, skipped = [], []
        for k, v in state_dict.items():
            key = k.replace("model.encoder.", "").replace("encoder.", "")
            if key not in own:
                skipped.append(k)
                continue
            if own[key].shape == v.shape:
                own[key] = v
                loaded.append(key)
            elif key == "embed_positions.weight" and v.shape[0] >= own[key].shape[0]:
                own[key] = v[: own[key].shape[0]].clone()
                loaded.append(f"{key} (truncated {tuple(v.shape)} -> {tuple(own[key].shape)})")
            else:
                skipped.append(f"{k} shape {tuple(v.shape)} != {tuple(own[key].shape)}")
        self.encoder.load_state_dict(own, strict=strict)
        return {"loaded": loaded, "skipped": skipped}


def count_parameters(module: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)
