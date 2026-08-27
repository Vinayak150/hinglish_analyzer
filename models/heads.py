"""
Classification heads for turn detection.

`ReferenceHead` is a faithful re-implementation of the Smart Turn v3.2 head
(attention pooling + 3-layer MLP), so that A1 in the experiment ladder is a true
reproduction rather than an approximation. Note that the reference README and
model card describe this as "a linear classifier layer" / "shallow linear
classifier"; the code in train.py is what is implemented here.

The temporal heads are the A2 candidates. They are deliberately compared under a
matched parameter budget -- otherwise "the temporal model is better" would just
mean "the bigger model is better".
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.functional import softmax


class AttentionPool(nn.Module):
    """Reference pooling: softmax over time of a learned scalar score."""

    def __init__(self, d_model: int, hidden: int = 256):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(d_model, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        w = softmax(self.score(hidden_states), dim=1)
        return torch.sum(hidden_states * w, dim=1)

    def weights(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Exposed for interpretability: which frames the model attended to."""
        return softmax(self.score(hidden_states), dim=1).squeeze(-1)


class MLPClassifier(nn.Module):
    """Reference classifier stack."""

    def __init__(self, d_model: int, n_out: int = 1, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, n_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReferenceHead(nn.Module):
    """A1: attention pooling -> MLP -> single logit."""

    name = "reference"

    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.pool = AttentionPool(d_model)
        self.classifier = MLPClassifier(d_model, 1, dropout)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(hidden_states))


class DepthwiseTemporalHead(nn.Module):
    """
    A2 candidate: depthwise-separable temporal convolution before pooling.

    Hypothesis: endpoint evidence is local in time (the last ~500 ms carries the
    prosodic cue), and a depthwise conv over the encoder's output gives a cheap
    receptive field over that window without the parameter cost of a dense conv.
    """

    name = "dw_temporal"

    def __init__(self, d_model: int, kernel_size: int = 5, dropout: float = 0.1):
        super().__init__()
        self.depthwise = nn.Conv1d(
            d_model, d_model, kernel_size, padding=kernel_size // 2, groups=d_model
        )
        self.pointwise = nn.Conv1d(d_model, d_model, 1)
        self.norm = nn.LayerNorm(d_model)
        self.act = nn.GELU()
        self.pool = AttentionPool(d_model)
        self.classifier = MLPClassifier(d_model, 1, dropout)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x = hidden_states.transpose(1, 2)
        x = self.pointwise(self.depthwise(x)).transpose(1, 2)
        x = self.act(self.norm(x)) + hidden_states  # residual: never lose the raw encoder signal
        return self.classifier(self.pool(x))


class GRUHead(nn.Module):
    """A2 candidate: single-layer GRU, last hidden state concatenated with pooled."""

    name = "gru"

    def __init__(self, d_model: int, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.gru = nn.GRU(d_model, hidden, batch_first=True, bidirectional=False)
        self.proj = nn.Linear(hidden, d_model)
        self.pool = AttentionPool(d_model)
        self.classifier = MLPClassifier(d_model, 1, dropout)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(hidden_states)
        x = self.proj(out) + hidden_states
        return self.classifier(self.pool(x))


class TailWeightedHead(nn.Module):
    """
    A2 candidate: explicit tail bias.

    Every sample ends with ~200 ms of silence by dataset construction, and the
    discriminative cue is immediately before it. This head concatenates a global
    attention-pooled vector with a mean over the final `tail_positions` encoder
    frames. It is the cheapest possible way to test "is the ending all that
    matters?" -- and if it matches the GRU, the GRU is not worth its latency.
    """

    name = "tail_weighted"

    def __init__(self, d_model: int, tail_positions: int = 50, dropout: float = 0.1):
        super().__init__()
        self.tail_positions = tail_positions
        self.pool = AttentionPool(d_model)
        self.fuse = nn.Linear(d_model * 2, d_model)
        self.classifier = MLPClassifier(d_model, 1, dropout)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        pooled = self.pool(hidden_states)
        tail = hidden_states[:, -self.tail_positions :, :].mean(dim=1)
        return self.classifier(self.fuse(torch.cat([pooled, tail], dim=-1)))


class MultiTaskHead(nn.Module):
    """
    A3: endpoint + midfiller + endfiller.

    Warning carried from the Stage 1 audit: midfiller and endfiller are NaN on
    exactly the same ~21% of rows in both splits, i.e. filler annotation is a
    property of the *source corpus*, not of the sample. The auxiliary heads can
    therefore learn "which corpus is this" instead of "is there a filler".
    The masked loss in training/losses.py handles the NaNs; the source-held-out
    split is what actually tests the confound.
    """

    name = "multitask"

    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.pool = AttentionPool(d_model)
        self.trunk = nn.Sequential(
            nn.Linear(d_model, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout)
        )
        self.endpoint = nn.Sequential(nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1))
        self.midfiller = nn.Linear(256, 1)
        self.endfiller = nn.Linear(256, 1)

    def forward(self, hidden_states: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.trunk(self.pool(hidden_states))
        return {
            "endpoint": self.endpoint(z),
            "midfiller": self.midfiller(z),
            "endfiller": self.endfiller(z),
        }


HEADS = {
    ReferenceHead.name: ReferenceHead,
    DepthwiseTemporalHead.name: DepthwiseTemporalHead,
    GRUHead.name: GRUHead,
    TailWeightedHead.name: TailWeightedHead,
    MultiTaskHead.name: MultiTaskHead,
}
