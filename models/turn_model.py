"""Backbone + head assembly, plus a torch.nn.Module suitable for ONNX export."""

from __future__ import annotations

import torch
from torch import nn

from models.backbone import WhisperTinyEncoder, count_parameters
from models.heads import HEADS, MultiTaskHead


class TurnDetector(nn.Module):
    def __init__(self, head: str = "reference", context_seconds: float = 8.0, dropout: float = 0.1):
        super().__init__()
        if head not in HEADS:
            raise ValueError(f"unknown head {head!r}; available: {sorted(HEADS)}")
        self.head_name = head
        self.context_seconds = context_seconds
        self.backbone = WhisperTinyEncoder(context_seconds=context_seconds)
        self.head = HEADS[head](self.backbone.d_model, dropout=dropout)
        self.is_multitask = isinstance(self.head, MultiTaskHead)

    def forward(self, input_features: torch.Tensor):
        hidden = self.backbone(input_features).hidden_states
        return self.head(hidden)

    @torch.no_grad()
    def endpoint_logit(self, input_features: torch.Tensor) -> torch.Tensor:
        out = self(input_features)
        return out["endpoint"] if isinstance(out, dict) else out

    def param_summary(self) -> dict:
        return {
            "head": self.head_name,
            "context_seconds": self.context_seconds,
            "encoder_positions": self.backbone.n_positions,
            "mel_frames": self.backbone.n_frames,
            "params_backbone": count_parameters(self.backbone),
            "params_head": count_parameters(self.head),
            "params_total": count_parameters(self),
        }


class ExportWrapper(nn.Module):
    """Sigmoid-probability output with a stable (B, 1) shape, matching the reference export."""

    def __init__(self, model: TurnDetector):
        super().__init__()
        self.model = model

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        out = self.model(input_features)
        logits = out["endpoint"] if isinstance(out, dict) else out
        return torch.sigmoid(logits).reshape(logits.shape[0], 1)
